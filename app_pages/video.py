"""Check a video: follow every road user over time and warn when the time to collision gets short."""
import tempfile

import altair as alt
import pandas as pd
import streamlit as st

from src import ui
from src.drawing import annotate
from src.geometry import Camera
from src.pipeline import analyze_clip
from src.risk import CAUTION, COLORS, DANGER, LEVEL_ORDER, SAFE
from src.tracking import ttc_from_distances
from src.video import from_jpeg, sample_frames, to_jpeg, video_info, write_mp4
from src.yolo.postprocess import iou

st.title("Check a video")
st.markdown("On video, the app no longer needs your speed: it **tracks** each road user from frame to frame and "
            "measures how fast its image grows. A box that doubles in size in one second means the gap halved: "
            "that gives the **time to collision (TTC)** without knowing the camera or the car's real size.")

demo = ui.load_clip()
sources = (["Demo: KITTI drive"] if demo else []) + ["Upload a dashcam video"]
source = st.segmented_control("Video", sources, default=sources[0], key="video_source",
                              label_visibility="collapsed")

clip = None
if source == "Demo: KITTI drive":
    clip = demo
    st.caption(f"{demo['meta']['source']}. Karlsruhe, Germany: we follow a red car as it slows down, wait behind "
               "it, then it pulls away. Parked cars line the right side. Distances were measured by LiDAR.")
else:
    upload = st.file_uploader("A short dashcam clip (MP4, MOV, AVI)", type=["mp4", "mov", "avi", "mkv"])
    c1, c2 = st.columns(2)
    rate = c1.slider("Frames analysed per second", 2, 10, 5,
                     help="More frames give smoother time-to-collision estimates but take longer.")
    max_s = c2.slider("Analyse the first ... seconds", 5, 60, 20)
    if upload is not None:
        clip_id = f"{ui.image_key(upload.getvalue())}-{rate}-{max_s}-{st.session_state['tiled']}"
        if st.session_state.get("upload_clip", {}).get("id") != clip_id:
            with tempfile.NamedTemporaryFile(suffix="." + upload.name.rsplit(".", 1)[-1]) as tmp:
                tmp.write(upload.getvalue())
                tmp.flush()
                fps, duration, _ = video_info(tmp.name)
                n_total = int(min(duration or max_s, max_s) * rate) + 1
                passes = 3 if st.session_state["tiled"] else 1
                st.caption(f"{duration:.0f} s video at {fps:.0f} fps: analysing about {n_total} frames "
                           f"({passes} network pass{'es' if passes > 1 else ''} each).")
                if st.button("Analyse video", type="primary"):
                    yolo = ui.load_detector()
                    bar = st.progress(0.0, text="Analysing...")
                    frames, times, cands, batch = [], [], [], []

                    def flush():
                        cands.extend(yolo.candidates([img for _, img in batch], tiled=st.session_state["tiled"]))
                        frames.extend(to_jpeg(img) for _, img in batch)
                        times.extend(t for t, _ in batch)
                        batch.clear()
                        bar.progress(min(len(frames) / n_total, 1.0), text=f"Analysed {len(frames)} frames")

                    for t, img in sample_frames(tmp.name, target_fps=rate, max_seconds=max_s):
                        batch.append((t, img))
                        if len(batch) == 4:
                            flush()
                    if batch:
                        flush()
                    bar.empty()
                    st.session_state["upload_clip"] = {"frames": frames, "cands": cands, "times": times,
                                                       "meta": None, "id": clip_id}
        clip = st.session_state.get("upload_clip") if st.session_state.get("upload_clip", {}).get("id") == clip_id else None

if not clip or not clip["frames"]:
    if source != "Demo: KITTI drive":
        st.info("Upload a clip filmed from behind the windscreen, then press *Analyse video*. Set your camera's "
                "field of view in the sidebar.")
    st.stop()

# ---------------------------------------------------------------- run the pipeline (cached per settings)
first = from_jpeg(clip["frames"][0])
meta = clip["meta"]
if meta:
    camera = Camera(first.width, first.height, meta["focal_px"], horizon=meta["horizon"])
    settings = ui.risk_settings(camera_height_m=meta["camera_height_m"])
else:
    camera = ui.user_camera(first.width, first.height)
    settings = ui.risk_settings()
th = ui.thresholds()
key = (clip["id"], th.score, th.iou, th.max_boxes, camera.focal_px, settings.lane_half_width_m,
       settings.ttc_danger_s, settings.ttc_caution_s)
if st.session_state.get("clip_key") != key:
    with st.spinner("Tracking objects through the clip..."):
        st.session_state["clip_results"] = analyze_clip(clip["cands"], clip["times"], camera, settings, th)
        st.session_state["clip_key"] = key
results = st.session_state["clip_results"]

# ---------------------------------------------------------------- summary
rows = []
for k, r in enumerate(results):
    lead = r.lead
    row = {"frame": k, "t": round(r.t, 2), "level": r.level,
           "distance": lead.distance_m if lead else None,
           "ttc": lead.ttc_s if lead and lead.ttc_s is not None and lead.ttc_s < 15 else None}
    if meta:
        truth = [o for o in meta["truth"][k] if o["kind"] in ("Car", "Van", "Truck")]
        if lead is not None:
            y1, x1, y2, x2 = lead.det.box
            best = max(truth, key=lambda o: iou((x1, y1, x2, y2), o["box"]), default=None)
            if best and iou((x1, y1, x2, y2), best["box"]) >= 0.5:
                row["truth"] = best["distance_m"]
    rows.append(row)
df = pd.DataFrame(rows)
if meta:   # reference TTC from LiDAR: nearest car in the lane, distance / closing speed
    lidar = []
    for k in range(len(results)):
        ahead = [o["distance_m"] for o in meta["truth"][k] if o["kind"] in ("Car", "Van", "Truck")
                 and abs(o["lateral_m"]) < settings.lane_half_width_m]
        lidar.append(min(ahead) if ahead else None)
    truth_ttc = []
    for k in range(len(results)):
        pts = [(clip["times"][j], lidar[j]) for j in range(k + 1) if lidar[j] is not None]
        ttc = ttc_from_distances(*zip(*pts)) if len(pts) >= 5 else None
        truth_ttc.append(ttc if ttc is not None and ttc < 15 else None)
    df["truth_ttc"] = truth_ttc

# warning events: consecutive frames at caution or danger
events, current = [], None
for r in results:
    if r.level != SAFE:
        if current is None:
            current = {"start": r.t, "end": r.t, "level": r.level, "min_ttc": None, "min_dist": None}
        current["end"] = r.t
        if LEVEL_ORDER[r.level] > LEVEL_ORDER[current["level"]]:
            current["level"] = r.level
        if r.lead is not None:
            if r.lead.ttc_s is not None:
                current["min_ttc"] = min(filter(None, [current["min_ttc"], r.lead.ttc_s]))
            current["min_dist"] = min(filter(None, [current["min_dist"], r.lead.distance_m]))
    elif current is not None:
        events.append(current)
        current = None
if current is not None:
    events.append(current)

worst = max((r.level for r in results), key=lambda lv: LEVEL_ORDER[lv])
c1, c2, c3, c4 = st.columns(4)
ui.kpi(c1, "Clip", f"{results[-1].t:.1f} s", f"{len(results)} frames analysed")
ui.kpi(c2, "Warnings", len(events), f"worst: {worst}")
ttcs = df["ttc"].dropna()
ui.kpi(c3, "Shortest TTC", f"{ttcs.min():.1f} s" if len(ttcs) else "none", "to the vehicle ahead")
dists = df["distance"].dropna()
ui.kpi(c4, "Closest in lane", f"{dists.min():.0f} m" if len(dists) else "none", "estimated")

# ---------------------------------------------------------------- frame scrubber + timeline
st.write("")
k = st.slider("Frame", 0, len(results) - 1, key=f"scrub_{clip['id']}",
              format="%d", help="Drag to move through the clip.")
r = results[k]
left, right = st.columns([2.1, 1], gap="large")
with left:
    frame = from_jpeg(clip["frames"][k])
    st.image(annotate(frame, r.objects, camera, settings, level=r.level,
                      corridor=st.session_state["corridor"], others=r.others),
             caption=f"t = {r.t:.1f} s", width="stretch")
with right:
    if r.lead is None:
        detail = "No road user in your lane."
    else:
        detail = f"Nearest in your lane: <b>{r.lead.name}</b> at <b>{r.lead.distance_m:.0f} m</b>"
        if "truth" in df.columns and pd.notna(df.loc[k].get("truth")):
            detail += f" (LiDAR: {df.loc[k, 'truth']:.0f} m)"
        detail += f". {r.lead.reason.capitalize()}."
    ui.status_card(r.level, detail)
    st.markdown(f"Warnings: **danger** when the time to collision drops under {settings.ttc_danger_s:.1f} s "
                f"(when collision-warning systems typically alert), **caution** under {settings.ttc_caution_s:.1f} s.")

time_scale = alt.Scale(domain=[0, max(df["t"].max(), 0.1)])
bands = []
for e in events:
    bands.append({"start": e["start"], "end": e["end"] + 1e-3, "level": e["level"]})
bands_df = pd.DataFrame(bands or [{"start": 0, "end": 0, "level": SAFE}])
band_layer = alt.Chart(bands_df).mark_rect(opacity=0.18).encode(   # fill, not color: keeps the line colours free
    x=alt.X("start:Q", scale=time_scale), x2="end:Q",
    fill=alt.Fill("level:N", scale=alt.Scale(domain=[CAUTION, DANGER, SAFE],
                                             range=[COLORS[CAUTION], COLORS[DANGER], "#FFFFFF"]), legend=None))
rule = alt.Chart(pd.DataFrame({"t": [r.t]})).mark_rule(color=ui.INK, strokeDash=[4, 3]).encode(x="t:Q")
CAMERA, LIDAR = "Camera estimate", "LiDAR (measured)"
series_color = alt.Color("series:N", scale=alt.Scale(domain=[CAMERA, LIDAR], range=[ui.GREEN, "#6B6B6B"]),
                         legend=alt.Legend(title=None, orient="top"))
series_dash = alt.StrokeDash("series:N", scale=alt.Scale(domain=[CAMERA, LIDAR], range=[[1, 0], [5, 4]]),
                             legend=None)


def long_form(columns):
    out = df.melt(id_vars="t", value_vars=[c for c in columns if c in df.columns], var_name="series",
                  value_name="v").dropna()
    out["series"] = out["series"].map(lambda c: CAMERA if c in ("distance", "ttc") else LIDAR)
    return out


dist_chart = alt.Chart(long_form(["distance", "truth"])).mark_line(strokeWidth=2.5).encode(
    x=alt.X("t:Q", title=None, scale=time_scale),
    y=alt.Y("v:Q", title="Distance to vehicle ahead (m)"),
    color=series_color, strokeDash=series_dash,
    tooltip=["t", "series", alt.Tooltip("v:Q", title="metres", format=".1f")])
ttc_chart = alt.Chart(long_form(["ttc", "truth_ttc"])).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=14)
                                                                 ).encode(
    x=alt.X("t:Q", title="Time (s)", scale=time_scale),
    y=alt.Y("v:Q", title="Time to collision (s)", scale=alt.Scale(domain=[0, 15], clamp=True)),
    color=alt.Color("series:N", scale=alt.Scale(domain=[CAMERA, LIDAR], range=[ui.RED, "#6B6B6B"]), legend=None),
    strokeDash=series_dash,
    tooltip=["t", "series", alt.Tooltip("v:Q", title="seconds", format=".1f")])
ttc_lines = (alt.Chart(pd.DataFrame({"y": [settings.ttc_danger_s]})).mark_rule(color=COLORS[DANGER], strokeDash=[6, 4])
             .encode(y="y:Q")
             + alt.Chart(pd.DataFrame({"y": [settings.ttc_caution_s]})).mark_rule(color=COLORS[CAUTION],
                                                                                   strokeDash=[6, 4]).encode(y="y:Q"))
st.altair_chart((band_layer + dist_chart + rule).properties(height=220), width="stretch")
st.altair_chart((band_layer + ttc_chart + ttc_lines + rule).properties(height=180), width="stretch")
st.caption("Shaded: warning periods. Dashed lines on the lower chart: the danger and caution limits. A time to "
           "collision only exists while the vehicle ahead is getting closer.")

if events:
    st.subheader("Warnings")
    st.dataframe(pd.DataFrame([{
        "From (s)": round(e["start"], 1), "To (s)": round(e["end"], 1), "Level": e["level"],
        "Shortest TTC (s)": round(e["min_ttc"], 1) if e["min_ttc"] else None,
        "Closest (m)": round(e["min_dist"], 1) if e["min_dist"] else None} for e in events]),
        hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.1f") for c in ("From (s)", "To (s)", "Shortest TTC (s)",
                                                                      "Closest (m)")})

if meta and "truth" in df.columns:
    both = df.dropna(subset=["distance", "truth"])
    if len(both):
        err = ((both["distance"] - both["truth"]).abs() / both["truth"]).median()
        line = (f"**Camera vs LiDAR on this clip:** median distance error **{err:.0%}** over {len(both)} frames "
                "where the vehicle ahead was matched to its LiDAR measurement")
        pair = df.dropna(subset=["ttc", "truth_ttc"])
        if len(pair):
            ttc_err = ((pair["ttc"] - pair["truth_ttc"]).abs() / pair["truth_ttc"]).median()
            line += f"; median time-to-collision error **{ttc_err:.0%}** over {len(pair)} frames"
        st.markdown(line + ".")

# ---------------------------------------------------------------- export
with st.expander("Download the annotated video"):
    if st.button("Render annotated MP4"):
        fps = (len(results) - 1) / max(results[-1].t, 1e-6) if len(results) > 1 else 5
        bar = st.progress(0.0)
        frames = []
        for i, (data, res) in enumerate(zip(clip["frames"], results)):
            frames.append(annotate(from_jpeg(data), res.objects, camera, settings, level=res.level,
                                   corridor=st.session_state["corridor"], others=res.others))
            bar.progress((i + 1) / len(results))
        with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
            write_mp4(frames, fps, tmp.name)
            st.session_state["rendered"] = open(tmp.name, "rb").read()
        bar.empty()
    if st.session_state.get("rendered"):
        st.video(st.session_state["rendered"])
        st.download_button("Download MP4", st.session_state["rendered"], "collision_warning.mp4", "video/mp4")

"""Check a photo: detect road users, estimate their distance, flag what is dangerous."""
import pandas as pd
import streamlit as st

from src import ui
from src.drawing import annotate
from src.geometry import Camera
from src.kitti import KittiObject
from src.pipeline import analyze_frame
from src.risk import COLORS
from src.yolo.postprocess import iou

ui.hero("Dashcam Collision Warning",
        "One camera, one neural network: <span class='accent'>is the car ahead too close?</span> "
        "YOLOv2 finds the road users, a camera model measures how far away they are, and simple driving rules "
        "decide when to warn.")

samples = ui.load_sample_frames()
sources = (["KITTI test frames"] if samples else []) + ["Upload a photo", "Take a photo"]
source = st.segmented_control("Image", sources, default=sources[0], key="photo_source",
                              label_visibility="collapsed")

data, truth, camera_override, label = None, None, None, ""
if source == "KITTI test frames":
    st.caption("Frames from the KITTI benchmark (Karlsruhe, Germany), never used to train or tune the model. "
               "Each object's true distance was measured by LiDAR, so you can check every estimate.")
    st.session_state.setdefault("sample_idx", 0)
    cols = st.columns(len(samples))
    for k, (col, s) in enumerate(zip(cols, samples)):
        col.image(s["bytes"], width="stretch")
        selected = k == st.session_state["sample_idx"]
        if col.button("Selected" if selected else f"Frame {k + 1}", key=f"pick{k}", width="stretch",
                      type="primary" if selected else "secondary"):
            st.session_state["sample_idx"] = k
            st.rerun()
    s = samples[st.session_state["sample_idx"]]
    data, label = s["bytes"], f"KITTI frame {s['kitti_frame']}"
    truth = [KittiObject(o["kind"], o["truncated"], o["occluded"], tuple(o["box"]), 0.0,
                         (o["lateral_m"], 0.0, o["distance_m"])) for o in s["objects"]]
    camera_override = s["focal_px"]
    st.caption("KITTI frames use KITTI's own camera calibration; the sidebar camera setting applies to your photos.")
elif source == "Upload a photo":
    upload = st.file_uploader("A photo taken from a car, looking ahead", type=["jpg", "jpeg", "png", "webp"])
    if upload:
        data, label = upload.getvalue(), upload.name
else:
    shot = st.camera_input("Point your camera at the road ahead")
    if shot:
        data, label = shot.getvalue(), "camera photo"

if data is None:
    st.info("Upload a photo taken from behind the windscreen, or pick a KITTI frame. Set your camera's field of "
            "view in the sidebar so distances come out right.")
    st.stop()

image = ui.open_image(data)
if camera_override:
    camera = Camera(image.width, image.height, camera_override, horizon=0.46)
    settings = ui.risk_settings(camera_height_m=1.65)
else:
    camera = ui.user_camera(image.width, image.height)
    settings = ui.risk_settings()
st.session_state["current_image"] = {"bytes": data, "label": label}

with st.spinner("Running YOLOv2..."):
    cands = ui.get_candidates(data, st.session_state["tiled"])
result = analyze_frame(cands, camera, settings, ui.thresholds())

# match each estimate to the LiDAR truth (KITTI frames only)
if truth:
    for o in result.objects:
        y1, x1, y2, x2 = o.det.box
        best = max(truth, key=lambda g: iou((x1, y1, x2, y2), g.box), default=None)
        if best is not None and iou((x1, y1, x2, y2), best.box) >= 0.5:
            o.true_distance_m = best.location[2]

left, right = st.columns([2.1, 1], gap="large")
with left:
    shown = annotate(image, result.objects, camera, settings, level=result.level,
                     corridor=st.session_state["corridor"], others=result.others)
    st.image(shown, width="stretch")
    st.caption(f"Box colours: {ui.pill('danger', COLORS['danger'], 'white')}{ui.pill('caution', COLORS['caution'])}"
               f"{ui.pill('in path, safe', COLORS['safe'], 'white')}{ui.pill('outside your path', COLORS['outside'])}"
               " The shaded strip is your lane, assuming a flat road.", unsafe_allow_html=True)

with right:
    lead = result.lead
    if lead is None:
        detail = "No road user in your lane."
    else:
        dist = f"{'under ' if lead.cut_off else ''}{lead.distance_m:.0f} m"
        detail = f"Nearest in your lane: <b>{lead.name}</b> at <b>{dist}</b>. {lead.reason.capitalize()}."
    ui.status_card(result.level, detail)
    k1, k2 = st.columns(2)
    ui.kpi(k1, "Road users", len(result.objects), f"{sum(o.in_path for o in result.objects)} in your path")
    ui.kpi(k2, "Camera", f"{camera.hfov_deg:.0f}°", f"focal length {camera.focal_px:.0f} px")
    measured = [o for o in result.objects if o.true_distance_m]
    if measured:
        errs = [abs(o.distance_m - o.true_distance_m) / o.true_distance_m for o in measured]
        st.write("")
        k3, k4 = st.columns(2)
        ui.kpi(k3, "Distance error", f"{sorted(errs)[len(errs) // 2]:.0%}", "median vs LiDAR")
        ui.kpi(k4, "Checked", f"{len(measured)}/{len(result.objects)}", "objects with LiDAR truth")
    st.write("")
    st.markdown(f"At **{settings.speed_kmh:.0f} km/h** you cover **{settings.speed_kmh / 3.6:.0f} m every second**. "
                f"Warnings: danger under {settings.headway_danger_s:.1f} s of headway, caution under "
                f"{settings.headway_caution_s:.1f} s (the 'two-second rule').")

if result.objects:
    rows = []
    for o in sorted(result.objects, key=lambda o: o.distance_m):
        row = {"Object": o.name, "Confidence": o.det.score,
               "Distance (m)": f"{'<' if o.cut_off else ''}{o.distance_m:.1f}",
               "Side (m)": round(o.lateral_m, 1), "In my path": "yes" if o.in_path else "no",
               "Warning": o.level, "Why": o.reason}
        if truth:
            row["LiDAR distance (m)"] = round(o.true_distance_m, 1) if o.true_distance_m else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        "Side (m)": st.column_config.NumberColumn(help="Negative = left of the camera, positive = right"),
    })
else:
    st.info("No road users found. Try a lower score threshold in the sidebar.")

with st.expander("How is the distance measured from a single photo?"):
    heights = ", ".join(f"{k} {v:.2f} m" for k, v in settings.heights.items())
    st.markdown(
        f"""
A camera projects the world onto its sensor: an object **H** metres tall at distance **Z** appears
**h = f × H / Z** pixels tall, where **f** is the focal length in pixels. Turned around: **Z = f × H / h**.

- **f** comes from the camera's field of view: f = (image width / 2) / tan(FOV / 2) = **{camera.focal_px:.0f} px** here.
- **H** is a typical height for each class: {heights}. The car and person values were fitted on KITTI
  (see *How reliable is it?*), the others are textbook values.
- Sideways position works the same way: X = (box centre − image centre) × Z / f.

It breaks down when the box is wrong: a car hidden behind another looks shorter, so it seems further away.
Boxes cut off by the image edge are marked "<": the real object is taller, so the distance is an upper bound.
"""
    )

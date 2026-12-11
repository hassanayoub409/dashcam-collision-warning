"""How reliable is it? Detection and distance accuracy measured on KITTI, with the trade-offs made visible."""
import altair as alt
import pandas as pd
import streamlit as st

from src import ui

st.title("How reliable is it?")
ev = ui.load_eval()
if ev is None:
    st.warning("The evaluation results are missing (`models/kitti_eval.json`).")
    st.markdown("Run `notebooks/evaluate_on_kitti.ipynb` on Google Colab (about 20 minutes on a free GPU), then "
                "copy `kitti_eval.json` into `models/`. The README has step-by-step instructions.")
    st.stop()
if ev.get("smoke_test"):
    st.warning(f"These numbers come from a quick test on only {ev['frames']} frames. Run the full evaluation "
               "(see the README) before trusting them.")

modes = ev["modes"]
tiled, full = modes["tiled"], modes["full"]
dist = ev["distance"]
car_ap = tiled["ap"]["Car@0.5"]["moderate"]["ap"]
ped_ap, ped_ap_full = tiled["ap"]["Pedestrian@0.5"]["moderate"]["ap"], full["ap"]["Pedestrian@0.5"]["moderate"]["ap"]
car_err = dist["Car"]["clean"]

st.markdown(
    f"Everything below was measured on **{ev['frames']:,} frames of the KITTI benchmark**: real streets around "
    "Karlsruhe, filmed from a car, with every car and pedestrian outlined by hand and its distance measured by "
    "LiDAR. YOLOv2 never saw these labels; the only things fitted on KITTI are the two object heights used for "
    f"distance (on {ev['split']['calibration']} frames), and they are tested on the other {ev['split']['test']}.")

c1, c2, c3, c4 = st.columns(4)
ui.kpi(c1, "Cars found", f"{car_ap:.0%}", "average precision, KITTI moderate")
ui.kpi(c2, "Pedestrians found", f"{ped_ap:.0%}", f"average precision (was {ped_ap_full:.0%} without tiles)")
ui.kpi(c3, "Car distance error", f"{car_err['median']:.0%}" if car_err else "n/a",
       "median, clearly visible cars")
ui.kpi(c4, "Within 20%", f"{car_err['within_20']:.0%}" if car_err else "n/a", "of clearly visible car distances")

tab_find, tab_dist, tab_meaning = st.tabs(["Finding objects", "Measuring distance", "What it means"])

# ---------------------------------------------------------------- detection
with tab_find:
    st.subheader("Average precision: assignment pipeline vs tiled")
    st.markdown("**Average precision** (AP) sums up the whole precision/recall trade-off in one number: "
                "100% means every object found at every threshold with no false alarms. KITTI's difficulty levels "
                "add smaller, more hidden objects: *easy* ≥ 40 px tall and fully visible, *moderate* ≥ 25 px and "
                "partly hidden, *hard* ≥ 25 px and largely hidden.")
    rows = []
    labels = {"Car@0.7": "Car (IoU 0.7, official)", "Car@0.5": "Car (IoU 0.5)", "Pedestrian@0.5": "Pedestrian"}
    for mode, name in (("full", "Whole frame (assignment)"), ("tiled", "Whole frame + 2 halves")):
        for key, levels in modes[mode]["ap"].items():
            for level, v in levels.items():
                rows.append({"Category": labels[key], "Difficulty": level, "Pipeline": name, "AP": v["ap"],
                             "Objects": v["objects"]})
    ap_df = pd.DataFrame(rows)
    chart = alt.Chart(ap_df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Pipeline:N", title=None, axis=None),
        y=alt.Y("AP:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Average precision"),
        color=alt.Color("Pipeline:N", scale=alt.Scale(range=[ui.AMBER, ui.GREEN]),
                        legend=alt.Legend(title=None, orient="top")),
        column=alt.Column("Difficulty:N", sort=["easy", "moderate", "hard"], title=None),
        row=alt.Row("Category:N", title=None, sort=list(labels.values())),
        tooltip=["Category", "Difficulty", "Pipeline", alt.Tooltip("AP:Q", format=".1%"), "Objects"],
    ).properties(width=150, height=120)
    st.altair_chart(chart)
    gain = ped_ap - ped_ap_full
    st.markdown(
        f"Squeezing a 1242×375 frame into 608×608 halves its width. Running the network on two overlapping halves "
        f"as well changes pedestrian AP from **{ped_ap_full:.0%} to {ped_ap:.0%}** "
        f"({'+' if gain >= 0 else ''}{gain * 100:.0f} points) at three times the computing cost. "
        "IoU 0.7 is KITTI's official bar for cars and is hard for YOLOv2: its boxes are often right but not tight.")

    st.subheader("Choosing the score threshold")
    curve = pd.DataFrame(tiled["curves"]["Car"]).assign(Category="Car")
    curve = pd.concat([curve, pd.DataFrame(tiled["curves"]["Pedestrian"]).assign(Category="Pedestrian")])
    current = float(st.session_state["score"])
    at = curve.iloc[(curve["threshold"] - current).abs().argsort()].groupby("Category").head(1)
    long = curve.melt(id_vars=["threshold", "Category"], value_vars=["precision", "recall"], var_name="metric")
    marker = alt.Chart(pd.DataFrame({"t": [current]})).mark_rule(color=ui.INK, strokeDash=[4, 3]).encode(x="t:Q")
    for col, category in zip(st.columns(2), ("Car", "Pedestrian")):
        lines = alt.Chart(long[long["Category"] == category], title=f"{category}s").mark_line(strokeWidth=2.5).encode(
            x=alt.X("threshold:Q", title="Score threshold"),
            y=alt.Y("value:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("metric:N", scale=alt.Scale(domain=["precision", "recall"], range=[ui.GREEN, ui.RED]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["threshold", "metric", alt.Tooltip("value:Q", format=".1%")])
        col.altair_chart((lines + marker).properties(height=240), width="stretch")
    for _, r in at.iterrows():
        st.markdown(f"- **{r['Category']}s at your threshold ({current:.2f}):** of every 100 boxes drawn, "
                    f"**{r['precision'] * 100:.0f} are real**, and it finds **{r['recall'] * 100:.0f} of every 100** "
                    f"{r['Category'].lower()}s (KITTI moderate, IoU 0.5).")
    best = ev["recommended_score_threshold"]
    st.caption(f"The app's default ({round(best * 20) / 20:.2f}) is the slider step closest to {best:.3f}, the "
               "threshold that balances the two best for cars (best F1). "
               "Change it in the sidebar and watch the dashed line move.")

    st.subheader("How far can it see?")
    rec = tiled["recall_by_distance"]
    options = sorted(float(t) for t in rec["Car"])
    t_near = min(options, key=lambda t: abs(t - current))
    rows = [{**r, "Category": cat} for cat in ("Car", "Pedestrian") for r in rec[cat][str(t_near)] if r["objects"] >= 5]
    if rows:
        rdf = pd.DataFrame(rows)
        st.altair_chart(alt.Chart(rdf).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("bin:N", sort=None, title="True distance (LiDAR)"),
            xOffset="Category:N",
            y=alt.Y("recall:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Found"),
            color=alt.Color("Category:N", scale=alt.Scale(range=[ui.GREEN, ui.RED]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["Category", "bin", alt.Tooltip("recall:Q", format=".0%"), "objects"],
        ).properties(height=260), width="stretch")
        st.caption(f"Share of visible cars and pedestrians found at a score threshold of {t_near}, by true distance "
                   "(bins with at least 5 objects).")

# ---------------------------------------------------------------- distance
with tab_dist:
    st.subheader("Camera estimate vs LiDAR")
    scatter = pd.DataFrame(ev["distance"]["scatter"])
    if len(scatter):
        scatter["visibility"] = scatter["clean"].map({True: "clearly visible", False: "partly hidden or cut off"})
        top = float(max(scatter["true_m"].max(), 10))
        diag = pd.DataFrame({"x": [0, top], "y": [0, top]})
        band = pd.DataFrame({"x": [0, top], "lo": [0, 0.8 * top], "hi": [0, 1.2 * top]})
        base = alt.Chart(scatter).mark_circle(size=34, opacity=0.65).encode(
            x=alt.X("true_m:Q", title="True distance, LiDAR (m)", scale=alt.Scale(domain=[0, top])),
            y=alt.Y("estimated_m:Q", title="Estimated from the camera (m)", scale=alt.Scale(domain=[0, top * 1.3],
                                                                                             clamp=True)),
            color=alt.Color("visibility:N", scale=alt.Scale(domain=["clearly visible", "partly hidden or cut off"],
                                                            range=[ui.GREEN, ui.AMBER]),
                            legend=alt.Legend(title=None, orient="top")),
            shape=alt.Shape("kind:N", legend=alt.Legend(title=None, orient="top")),
            tooltip=["kind", "true_m", "estimated_m", "visibility"])
        st.altair_chart(
            (alt.Chart(band).mark_area(color=ui.YELLOW, opacity=0.25).encode(x="x:Q", y="lo:Q", y2="hi:Q")
             + alt.Chart(diag).mark_line(color=ui.INK, strokeDash=[4, 3]).encode(x="x:Q", y="y:Q") + base
             ).properties(height=420), width="stretch")
        st.caption("Dashed: perfect estimate. Yellow band: within ±20%. Test frames only.")

    rows = []
    for kind in ("Car", "Pedestrian"):
        d = dist[kind]
        for label, key in (("clearly visible, fitted height", "clean"), ("clearly visible, textbook height",
                                                                          "clean_with_prior"),
                           ("partly hidden or cut off", "occluded_or_cut"), ("all", "all")):
            if d[key]:
                rows.append({"Class": kind, "Objects": label, "Median error": d[key]["median"],
                             "90% of errors below": d[key]["p90"], "Within 10%": d[key]["within_10"],
                             "Within 20%": d[key]["within_20"], "Count": d[key]["n"]})
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Median error": pct, "90% of errors below": pct, "Within 10%": pct, "Within 20%": pct})

    c1, c2 = st.columns(2)
    for col, kind in zip((c1, c2), ("Car", "Pedestrian")):
        d = dist[kind]
        col.markdown(f"**{kind}:** fitted height **{d['fitted_height_m']:.2f} m** "
                     f"(textbook {d['prior_height_m']:.2f} m, from {d['calibration_objects']} calibration objects).")
    st.markdown(
        "The 'height' is not the true height of a car: it is the height that makes *YOLOv2's boxes* give the right "
        "distance, so it absorbs the detector's habits (boxes slightly taller than the car, for instance). "
        "That is why it is fitted on one half of the frames and tested on the other.")

    by = pd.DataFrame([{**r, "Class": k} for k in ("Car", "Pedestrian") for r in dist[k]["by_distance"]
                       if r.get("n", 0) >= 5])
    if len(by):
        st.altair_chart(alt.Chart(by).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("bin:N", sort=None, title="True distance (LiDAR)"), xOffset="Class:N",
            y=alt.Y("median:Q", axis=alt.Axis(format="%"), title="Median error"),
            color=alt.Color("Class:N", scale=alt.Scale(range=[ui.GREEN, ui.RED]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["Class", "bin", alt.Tooltip("median:Q", format=".0%"), "n"]).properties(height=240),
            width="stretch")
        st.caption("Median distance error of clearly visible objects, by distance (bins with at least 5 objects).")

# ---------------------------------------------------------------- meaning
with tab_meaning:
    st.subheader("What this means for a collision warning")
    lines = []
    if car_err:
        speed = float(st.session_state["speed"])
        gap = speed / 3.6 * 2
        lines.append(f"At {speed:.0f} km/h a two-second gap is {gap:.0f} m. A {car_err['median']:.0%} median error "
                     f"means the estimate is typically off by about {gap * car_err['median']:.0f} m at that range, "
                     f"and within 20% for {car_err['within_20']:.0%} of clearly visible cars.")
    occl = dist["Car"]["occluded_or_cut"]
    if occl and car_err:
        lines.append(f"Partly hidden or cut-off cars are much worse ({occl['median']:.0%} median error): a hidden car "
                     "looks shorter, so it seems further away. The car straight ahead is usually fully visible, "
                     "which is the case that matters most.")
    recs = {r["bin"]: r["recall"] for r in tiled["recall_by_distance"]["Car"][str(t_near)]}
    if recs:
        near = [v for b, v in recs.items() if b in ("0-10 m", "10-20 m", "20-30 m")]
        far = [v for b, v in recs.items() if b in ("50-70 m", "70+ m")]
        if near:
            lines.append(f"Within 30 m it finds {min(near):.0%} to {max(near):.0%} of visible cars"
                         + (f"; beyond 50 m, {min(far):.0%} to {max(far):.0%}" if far else "") +
                         ". Far cars are small: fine for a warning system, whose job starts within a few seconds "
                         "of travel.")
    lines.append("On video, time to collision comes from how fast a box grows, which needs neither the focal length "
                 "nor the real size of the car. Distance errors that stay constant over time cancel out.")
    lines.append(f"Speed: {ev['environment']['seconds_per_image']['tiled'] * 1000:.0f} ms per frame with tiles "
                 f"({ev['environment']['seconds_per_image']['full'] * 1000:.0f} ms without) on "
                 f"{'a GPU' if ev['environment']['gpu'] else 'a CPU'}. Real systems run 10 to 30 frames per second "
                 "on dedicated chips with much smaller networks.")
    for line in lines:
        st.markdown(f"- {line}")
    st.subheader("Limits")
    st.markdown(
        "- **One city, good weather.** KITTI is daytime, mostly dry, in and around Karlsruhe. Night, rain and glare "
        "were not tested.\n"
        "- **Flat road, straight path.** 'In my path' means within half a lane of the camera's line of sight, so on "
        "a bend, cars in the next lane can be flagged and the car ahead missed.\n"
        "- **Camera calibration matters for distance.** On your own videos, a wrong field of view scales every "
        "distance by the same factor (time to collision is not affected).\n"
        "- **YOLOv2 is from 2016.** Modern detectors are far more accurate; this project shows the full pipeline "
        "around a detector and measures it honestly, it is not a safety system.")

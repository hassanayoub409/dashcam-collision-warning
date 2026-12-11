"""Inside YOLO: the course assignment's pipeline, step by step, on the current image."""
import inspect

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src import ui
from src.classes import COCO_CLASSES
from src.detector import finalize, tile_spans
from src.yolo import postprocess
from src.yolo.postprocess import iou

CLASS_COLORS = {"car": ui.GREEN, "person": ui.RED, "truck": ui.AMBER, "bus": ui.AMBER,
                "bicycle": ui.YELLOW, "motorcycle": ui.YELLOW}
OTHER = "#9A9A9A"
SIZE = 608


def rgb(hex_color, alpha=None):
    c = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return c if alpha is None else c + (alpha,)


def class_color(cls):
    return CLASS_COLORS.get(COCO_CLASSES[cls], OTHER)


def squashed(image):
    return image.resize((SIZE, SIZE), Image.Resampling.BICUBIC)


def draw_boxes(base, boxes, classes, image_size, width=2, alpha=255):
    """Draw pixel boxes (y1, x1, y2, x2) of the original image onto the 608x608 view."""
    sx, sy = SIZE / image_size[0], SIZE / image_size[1]
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (y1, x1, y2, x2), c in zip(boxes, classes):
        d.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=rgb(class_color(int(c)), alpha), width=width)
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


st.title("Inside YOLO")
st.markdown("What happens between the photo and the boxes. These are the steps of the YOLO assignment of the "
            "Deep Learning Specialization, running live on the image you are looking at.")

current = st.session_state.get("current_image")
samples = ui.load_sample_frames()
if current is None and samples:
    current = {"bytes": samples[0]["bytes"], "label": f"KITTI frame {samples[0]['kitti_frame']}"}
if current is None:
    st.info("Open *Check a photo* and choose or upload an image first.")
    st.stop()
st.caption(f"Image: {current['label']} (change it on the *Check a photo* page).")

image = ui.open_image(current["bytes"])
raw, cands = ui.get_raw(current["bytes"])
view = squashed(image)
n_h, n_w, n_anchors = raw.box_confidence.shape[:3]
total = n_h * n_w * n_anchors

# ---------------------------------------------------------------- 1. one look, many guesses
st.header("1 · One look, 1,805 guesses")
c1, c2 = st.columns([1, 1.2], gap="large")
with c1:
    grid = view.copy()
    d = ImageDraw.Draw(grid)
    for k in range(1, n_w):
        d.line([(k * SIZE / n_w, 0), (k * SIZE / n_w, SIZE)], fill=(255, 255, 255), width=1)
        d.line([(0, k * SIZE / n_h), (SIZE, k * SIZE / n_h)], fill=(255, 255, 255), width=1)
    st.image(grid, caption=f"What the network sees: the image squeezed to {SIZE}×{SIZE}, cut into a "
                           f"{n_h}×{n_w} grid", width="stretch")
with c2:
    st.markdown(
        f"""
The photo is resized to **{SIZE}×{SIZE} pixels** and passes **once** through a 23-layer convolutional network
(Darknet-19 plus detection layers, 50 million weights). Out comes a **{n_h}×{n_w}×425** block of numbers: for
every grid cell, **{n_anchors} anchor boxes** × **85 numbers**:

- **p<sub>c</sub>**: the probability that an object's centre lies in this cell (1 number),
- **b<sub>x</sub>, b<sub>y</sub>, b<sub>w</sub>, b<sub>h</sub>**: where the box is (4 numbers),
- **c<sub>1</sub> ... c<sub>80</sub>**: which of the 80 COCO classes it is (80 numbers).

That is {n_h} × {n_w} × {n_anchors} = **{total:,} candidate boxes** from a single forward pass:
"you only look once". The 5 anchors are shapes learned from the training data (tall and thin for people,
wide for cars), and each prediction is a correction of its anchor.
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- 2. what each cell thinks
st.header("2 · What each cell thinks it sees")
scores = raw.box_confidence * raw.box_class_probs              # (19, 19, 5, 80): score = p_c × c_i
best_per_anchor = scores.max(axis=-1)                           # (19, 19, 5)
best_anchor = best_per_anchor.argmax(axis=-1)                   # (19, 19)
cell_score = best_per_anchor.max(axis=-1)
cell_class = np.take_along_axis(scores.argmax(axis=-1), best_anchor[..., None], axis=-1)[..., 0]

c1, c2 = st.columns([1, 1.2], gap="large")
with c1:
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(n_h):
        for j in range(n_w):
            a = int(210 * min(1.0, cell_score[i, j] / 0.5))
            d.rectangle([j * SIZE / n_w, i * SIZE / n_h, (j + 1) * SIZE / n_w, (i + 1) * SIZE / n_h],
                        fill=rgb(class_color(int(cell_class[i, j])), a))
    st.image(Image.alpha_composite(view.convert("RGBA"), layer), width="stretch",
             caption="Each cell coloured by its most likely class; stronger colour = higher score")
with c2:
    present = sorted({COCO_CLASSES[int(c)] for c in cell_class[cell_score > 0.1].ravel()})
    legend = "".join(ui.pill(n, CLASS_COLORS.get(n, OTHER), "white" if CLASS_COLORS.get(n) in (ui.GREEN, ui.RED)
                             else ui.INK) for n in present)
    st.markdown(
        "For every box the class score is **p<sub>c</sub> × c<sub>i</sub>**: how sure the network is that "
        "there is *an* object, times how sure it is *which* object. Each cell shows its best score over its 5 "
        "anchors and 80 classes.", unsafe_allow_html=True)
    if legend:
        st.markdown("Classes in this image: " + legend, unsafe_allow_html=True)
    st.markdown("**Inspect a cell.** Pick a grid cell to see its 5 anchor boxes.")
    best_cell = np.unravel_index(cell_score.argmax(), cell_score.shape)
    r1, r2 = st.columns(2)
    row = r1.number_input("Row (0 = top)", 0, n_h - 1, int(best_cell[0]))
    col = r2.number_input("Column (0 = left)", 0, n_w - 1, int(best_cell[1]))
    cell = []
    for a in range(n_anchors):
        cls = int(scores[row, col, a].argmax())
        w, h = raw.box_wh[row, col, a] * np.array(image.size)
        cell.append({"Anchor": a + 1, "p_c": float(raw.box_confidence[row, col, a, 0]),
                     "Best class": COCO_CLASSES[cls], "c_i": float(raw.box_class_probs[row, col, a, cls]),
                     "Score p_c × c_i": float(scores[row, col, a, cls]), "Box (px)": f"{w:.0f} × {h:.0f}"})
    st.dataframe(pd.DataFrame(cell), hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in ("p_c", "c_i", "Score p_c × c_i")})

# ---------------------------------------------------------------- 3. thresholding and 4. NMS
st.header("3 · Throw away the unsure boxes, 4 · merge the duplicates")
s1, s2 = st.columns(2)
thr = s1.slider("Score threshold", 0.05, 0.9, float(st.session_state["score"]), 0.05, key="iy_thr")
nms = s2.slider("Non-max suppression IoU", 0.1, 0.9, float(st.session_state["iou"]), 0.05, key="iy_iou")
keep = cands.scores >= thr
kept = finalize(cands, thr, nms, 100)
c1, c2 = st.columns(2, gap="large")
c1.image(draw_boxes(view, cands.boxes[keep], cands.classes[keep], image.size, width=1, alpha=200),
         caption=f"After the score threshold: {int(keep.sum())} boxes", width="stretch")
c2.image(draw_boxes(view, [k.box for k in kept], [k.cls for k in kept], image.size, width=3),
         caption=f"After non-max suppression: {len(kept)} objects", width="stretch")

funnel = pd.DataFrame({"step": ["Network output", f"Score ≥ {thr:.2f}", "After NMS"],
                       "boxes": [total, int(keep.sum()), len(kept)]})
st.altair_chart(alt.Chart(funnel).mark_bar(color=ui.GREEN, cornerRadiusEnd=4).encode(
    x=alt.X("boxes:Q", title="Boxes", scale=alt.Scale(type="symlog")),
    y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
    tooltip=["step", "boxes"]).properties(height=alt.Step(34))
    + alt.Chart(funnel).mark_text(align="left", dx=4, color=ui.INK).encode(
        x="boxes:Q", y=alt.Y("step:N", sort=None), text="boxes:Q"), width="stretch")

st.markdown(
    f"**Non-max suppression**, one class at a time: take the highest-scoring box, delete every other box of "
    f"the same class that overlaps it by more than **IoU {nms:.2f}**, repeat. *Intersection over union* is the "
    "overlap area divided by the combined area: 1 for identical boxes, 0 for separate ones.")
if kept:
    names = [f"{k.name} {k.score:.2f} (#{i + 1})" for i, k in enumerate(kept)]
    pick = st.selectbox("Which duplicates did an object absorb?", range(len(kept)), format_func=lambda i: names[i])
    winner = kept[pick]
    rows = []
    for s, b, c in zip(cands.scores[keep], cands.boxes[keep], cands.classes[keep]):
        if int(c) == winner.cls and tuple(float(v) for v in b) != winner.box:
            o = iou(winner.box, tuple(b))   # boxes are (y1, x1, y2, x2): IoU is the same either way
            if o > 0:
                rows.append({"Score": float(s), "IoU with the kept box": o,
                             "Fate": "suppressed (duplicate)" if o > nms else "kept as a separate object"})
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("IoU with the kept box", ascending=False), hide_index=True,
                     width="stretch", column_config={
                         "Score": st.column_config.NumberColumn(format="%.3f"),
                         "IoU with the kept box": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                  format="%.2f")})
    else:
        st.caption("No other box of this class overlapped it.")

# ---------------------------------------------------------------- 5. the squeeze problem
st.header("5 · Beyond the assignment: the squeeze problem")
spans = tile_spans(image.size)
if spans:
    st.markdown(
        f"This image is {image.width}×{image.height}. Squeezed into a square it keeps only "
        f"**{SIZE / image.width:.0%} of its width**, so a pedestrian 20 pixels wide becomes "
        f"{20 * SIZE / image.width:.0f} pixels wide. *Sharper detection* also runs the network on two overlapping "
        "halves, each squeezed much less, and merges all candidates before non-max suppression. On KITTI this "
        "roughly triples the pedestrians found (see *How reliable is it?*).")
    cols = st.columns(3)
    cols[0].image(view.resize((304, 304)), caption="Whole frame, as in the assignment", width="stretch")
    for col, (x0, x1, _), side in zip(cols[1:], spans, ("Left half", "Right half")):
        col.image(squashed(image.crop((x0, 0, x1, image.height))).resize((304, 304)),
                  caption=f"{side}: keeps {SIZE / (x1 - x0):.0%} of its width", width="stretch")
else:
    st.markdown("This image is close to square, so squeezing it to 608×608 costs little and it is analysed in one "
                "pass. Wide images (like KITTI's 1242×375 frames) are also analysed as two overlapping halves.")

with st.expander("Show the code (the four functions of the assignment)"):
    for fn in (postprocess.yolo_filter_boxes, postprocess.iou, postprocess.yolo_non_max_suppression,
               postprocess.yolo_eval):
        st.code(inspect.getsource(fn), language="python")

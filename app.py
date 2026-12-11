"""Dashcam Collision Warning: forward-collision warning from a single camera with YOLOv2.

Run with:  streamlit run app.py
"""
import streamlit as st

from src import ui

st.set_page_config(page_title="Dashcam Collision Warning", page_icon="🚗", layout="wide")
ui.inject_css()
ui.init_state()

pages = [
    st.Page("app_pages/photo.py", title="Check a photo", icon=":material/photo_camera:", default=True),
    st.Page("app_pages/video.py", title="Check a video", icon=":material/videocam:"),
    st.Page("app_pages/inside_yolo.py", title="Inside YOLO", icon=":material/grid_on:"),
    st.Page("app_pages/reliability.py", title="How reliable is it?", icon=":material/fact_check:"),
    st.Page("app_pages/about.py", title="About", icon=":material/info:"),
]
page = st.navigation(pages, position="top")

# Settings shared by every page. Widgets in the entry script keep their values when the page changes.
with st.sidebar:
    st.header("Settings")
    st.caption("Changes apply instantly: the network's output is cached, only the steps after it re-run.")

    st.subheader("Your car")
    st.slider("Your speed (km/h)", 10, 130, step=5, key="speed",
              help="Used for the headway on single photos: distance ÷ speed. Videos measure closing speed instead.")
    st.slider("Lane width (m)", 2.5, 4.5, step=0.25, key="lane_width",
              help="Objects whose nearest edge is within half a lane of the camera's line of sight are "
                   "'in your path'. Pedestrians and cyclists get an extra metre.")

    st.subheader("Camera")
    presets = ui.camera_presets()
    choice = st.selectbox("Your camera", list(presets) + ["Custom"], key="camera",
                          help="Needed to turn box size into distance. KITTI demo frames always use KITTI's "
                               "own calibration.")
    if choice != "Custom":
        st.session_state["fov"] = presets[choice]
    st.slider("Horizontal field of view (°)", 40.0, 150.0, step=1.0, key="fov", disabled=choice != "Custom")
    st.slider("Horizon height (% from top)", 30, 70, key="horizon",
              help="Only used to draw the lane corridor on your photos.")
    st.toggle("Draw my lane corridor", key="corridor")

    st.subheader("Detection")
    st.slider("Score threshold", 0.05, 0.9, step=0.05, key="score",
              help="Keep boxes whose p_c × class probability reaches this value. Lower finds more objects and "
                   "more false alarms ('How reliable is it?' shows the trade-off measured on KITTI).")
    st.slider("Non-max suppression IoU", 0.1, 0.9, step=0.05, key="iou",
              help="Two boxes of the same class overlapping more than this are treated as one object.")
    st.slider("Max boxes per image", 5, 100, step=5, key="max_boxes")
    st.toggle("Sharper detection (3 passes)", key="tiled",
              help="Also look at the left and right halves of wide images. Triples the run time; on KITTI it "
                   "roughly triples pedestrian detection (see 'How reliable is it?').")

    with st.expander("Warning rules"):
        st.slider("Headway: danger below (s)", 0.3, 2.0, step=0.1, key="hw_danger")
        st.slider("Headway: caution below (s)", 1.0, 4.0, step=0.1, key="hw_caution")
        st.slider("Time to collision: danger below (s)", 0.5, 4.0, step=0.1, key="ttc_danger")
        st.slider("Time to collision: caution below (s)", 1.0, 8.0, step=0.5, key="ttc_caution")

page.run()

st.divider()
st.caption("Built on the YOLO assignment of the Deep Learning Specialization (DeepLearning.AI, Coursera). "
           "Model: official YOLOv2 weights by J. Redmon. Demo data: KITTI (CC BY-NC-SA 3.0). "
           "A portfolio project, not a safety system.")

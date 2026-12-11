"""About: the problem, the pipeline, and credits."""
import streamlit as st


st.title("About this project")
st.markdown(
    """
**The problem.** Rear-end crashes are among the most common road accidents, and most come down to following
too closely or noticing too late that the car ahead has braked. Forward-collision warning (FCW) systems watch the
road and alert the driver in time; many new cars have one, built around a camera behind the windscreen.
This project builds the core of such a system from a single camera and checks how well each part works.
"""
)

st.graphviz_chart(f"""
digraph {{
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#4F7D32", fillcolor="#FFFFFF",
        penwidth=1.4];
  edge [color="#6B6B6B", arrowsize=0.7];
  img   [label="Dashcam frame"];
  yolo  [label="YOLOv2\\n19×19×5 = 1,805 boxes", fillcolor="#FFD16A"];
  filt  [label="Score threshold\\n+ non-max suppression", fillcolor="#FFD16A"];
  geo   [label="Pinhole camera model\\ndistance + side offset"];
  path  [label="In my lane?"];
  track [label="IoU tracker\\n(video)"];
  ttc   [label="Time to collision\\nfrom box growth"];
  hw    [label="Headway\\n(photo + your speed)"];
  warn  [label="CLEAR / CAUTION / BRAKE", fillcolor="#D9361E", fontcolor="white", color="#D9361E"];
  img -> yolo -> filt -> geo -> path;
  path -> hw -> warn;
  filt -> track -> ttc -> warn;
  path -> ttc [style=dashed];
}}
""")
st.caption("Yellow: the steps of the course assignment. Everything else is built around it for this project.")

st.markdown(
    """
**What is new compared with the assignment.**
- The **official YOLOv2 weights** are loaded straight from darknet's file into a Keras rebuild of the network,
  including darknet's exact `reorg` layer: no pre-converted model files.
- **Tiled detection** for wide frames, which roughly triples the pedestrians found on KITTI.
- **Distance** from a pinhole camera model, with object heights **fitted and tested on KITTI's LiDAR** distances.
- **Tracking and time to collision** on video, from the growth rate of each box.
- **A KITTI-style evaluation** (difficulty levels, IoU 0.7 / 0.5, 40-point AP) that reports what was measured,
  including what does not work well.

**What it is not.** A safety system. YOLOv2 (2016) is outdated, the evaluation covers daytime streets in one
German city, and real FCW systems combine radar, calibrated cameras and years of validation.
"""
)

st.subheader("Credits")
st.markdown(
    """
- **Course.** The YOLO concepts and the four post-processing functions (`yolo_filter_boxes`, `iou`,
  `yolo_non_max_suppression`, `yolo_eval`) come from the *Car detection with YOLO* assignment of the
  [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by DeepLearning.AI on
  Coursera (Convolutional Neural Networks, week 3). All rights to the course materials remain with DeepLearning.AI
  and Coursera. No course datasets, images or model files are used in this project.
- **YOLOv2.** J. Redmon, A. Farhadi (2017), *YOLO9000: Better, Faster, Stronger*, CVPR. Official weights and
  configuration from [pjreddie.com/darknet/yolo](https://pjreddie.com/darknet/yolo/).
- **YAD2K.** Allan Zelener, [YAD2K](https://github.com/allanzelener/YAD2K) (MIT License): the box decoding
  (`yolo_head`) used in the course and ported here.
- **KITTI.** A. Geiger, P. Lenz, R. Urtasun (2012), *Are we ready for Autonomous Driving? The KITTI Vision
  Benchmark Suite*, CVPR. [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/), licensed
  CC BY-NC-SA 3.0. The demo frames and clip in this app are KITTI data under that licence.
"""
)

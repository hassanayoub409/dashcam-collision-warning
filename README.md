# Dashcam Collision Warning

**Is the car ahead too close?** This project builds a forward-collision warning from a single dashcam:
YOLOv2 finds the road users, a pinhole camera model turns each box into a distance, and on video every object is
tracked so that the growth rate of its box gives the **time to collision**. Then it checks every part against
**LiDAR-measured distances from the KITTI benchmark**, because a warning system you haven't measured shouldn't be trusted.

![Check a photo](assets/screenshots/photo.jpg)

## Why this problem

Rear-end crashes are among the most common road accidents. Most come from following too closely or noticing too
late that the car ahead has braked. Forward-collision warning (FCW) systems watch the road and alert the driver;
in many new cars it is a camera behind the windscreen. The core questions are the ones this app answers:
*what is in front of me, how far away is it, is it in my lane, and how soon would I hit it?*

## What's in the app

| Page | What it does |
|---|---|
| **Check a photo** | Pick a KITTI test frame (with LiDAR truth for every object) or upload / take a photo. Every road user gets a distance, a side offset and an in-my-lane test; the nearest one in your lane is rated with the *two-second rule* at your speed. |
| **Check a video** | A KITTI drive (or your own dashcam clip). Objects are tracked frame to frame; time to collision comes from box growth. Timeline of distance and TTC (camera vs LiDAR), a frame scrubber, a list of warnings, and an annotated MP4 to download. |
| **Inside YOLO** | The course assignment, live on the current image: the 19×19 grid and 1,805 candidate boxes, what each cell "thinks", a cell inspector, the score threshold and non-max suppression with sliders, and which duplicates each object absorbed. |
| **How reliable is it?** | The KITTI evaluation: average precision (assignment pipeline vs tiled), precision/recall at your threshold, how far it can see, and how accurate the distances are. All the commentary is generated from the measured numbers. |

![Check a video](assets/screenshots/video.jpg)

## How it works

```
frame ─► YOLOv2 (19×19×5 = 1,805 boxes) ─► score threshold + NMS ─► pinhole model: distance, side offset ─► in my lane?
                                                    │                                                        │
                                                    └─► IoU tracker ─► time to collision from box growth ───┴─► CLEAR / CAUTION / BRAKE
```

- **Detection.** The official YOLOv2 (COCO, 608×608) weights are read straight from darknet's `.weights` file into a
  Keras rebuild of the network (`src/yolo/darknet.py`), with batch norm folded into the convolutions and darknet's
  exact `reorg` layer. A unit test checks it against a line-by-line port of darknet's C code. No converted model
  files are needed. The post-processing is the assignment's four functions (`src/yolo/postprocess.py`), whose unit
  tests from the course still pass.
- **Tiled detection (beyond the assignment).** YOLOv2 squeezes every image into a square, so a 1242×375 KITTI frame
  keeps only 49% of its width and pedestrians become slivers. The detector can also look at two overlapping halves
  and merge all candidates before NMS. On 1,500 KITTI frames this took pedestrian AP from 31% to 57% and the official
  car AP from 40% to 59%, at about 2.7× the computing time.
- **Distance.** `Z = f × H / h`: focal length f (from the camera's field of view), real height H, box height h.
  The car and person heights are *fitted* on half of the KITTI frames and *tested* on the other half.
- **In my lane.** Side offset `X = (u − cₓ) × Z / f`; an object is in the path if its nearest edge is within half a
  lane (pedestrians and cyclists: one metre more).
- **Warnings.** Photo: time headway = distance ÷ your speed (danger < 1 s, caution < 2 s). Video: **time to collision**
  from the slope of 1/h over the last 1.5 s (a Theil–Sen fit, so one bad box cannot fake an approach). It needs no
  calibration at all. Danger < 2 s (roughly where FCW systems alert), caution < 4 s.

## Results on KITTI

Measured on 1,500 random frames of the KITTI object benchmark (labelled cars and pedestrians, distances from
LiDAR). YOLOv2 never saw these labels. Two object heights for the distance estimate were fitted on 750 frames and
everything below about distance comes from the other 750.

**Finding objects** (average precision, KITTI *moderate* difficulty):

| | Whole frame (assignment) | Whole frame + 2 halves |
|---|---|---|
| Car, IoU 0.7 (KITTI's official bar) | 39.8% | **58.6%** |
| Car, IoU 0.5 | 76.0% | **89.5%** |
| Pedestrian, IoU 0.5 | 31.2% | **57.4%** |

At the default score threshold (0.6), 89 of every 100 car boxes are real and it finds 83 of every 100 cars. Visible
cars are found 97% of the time within 20 m, 75% at 30 to 40 m and 21% at 50 to 70 m. Pedestrians: 95% within 10 m,
58% at 10 to 20 m and only 18% at 20 to 30 m.

**Measuring distance** (camera estimate vs LiDAR, test frames):

| | Median error | Within 20% |
|---|---|---|
| Clearly visible cars (1,116) | **7.2%** | 90% |
| Partly hidden or cut-off cars (1,352) | 9.9% | 76% |
| Clearly visible pedestrians (167) | **6.5%** | 93% |

Fitting the car height (1.59 m instead of the textbook 1.50 m) cut the car error from 8.9% to 7.2%. The fitted
pedestrian height (1.71 m) is the textbook value, so fitting changed nothing there.

**Time to collision** on the demo drive (KITTI tracking sequence 0011, 14.5 s): the camera's TTC follows the
LiDAR-derived TTC with a median error of 20%, and there are no false "danger" warnings. True TTC never falls below
4.8 s, and the app's lowest estimate is 2.7 s (caution). The median distance error on this clip is 14%.

Speed on a Colab T4 GPU: 59 ms per frame for one pass, 158 ms tiled. On a laptop CPU, about 0.4 s and 1.2 s.

![Inside YOLO](assets/screenshots/inside.jpg)

## Get it running

```bash
git clone https://github.com/hassanayoub409/dashcam-collision-warning.git
cd dashcam-collision-warning
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On first start the app downloads the official YOLOv2 weights (204 MB, checksum-verified) into `models/`.
Requires Python 3.9 to 3.12 (TensorFlow 2.16.2 has no 3.13 build; 2.16.2 is pinned because it is the last release with
Intel-Mac wheels). `starlette` and `uvicorn` are pinned too: newer versions break Streamlit 1.60's image serving.

**The demo frames, the demo clip and the evaluation results** are produced by one Colab notebook (no training is
needed, it only measures):

1. Open `notebooks/evaluate_on_kitti.ipynb` in Google Colab with a T4 GPU and run all cells (about 20 to 30 minutes).
   KITTI frames are read directly out of the official zips with HTTP range requests: about 1.5 GB is downloaded
   instead of 27 GB.
2. Unzip the downloaded `kitti_results.zip` into the project folder (`unzip kitti_results.zip` from the project
   root). It contains `models/kitti_eval.json` and `assets/samples/` at the right paths. If you use Finder, *merge*
   the folders rather than replacing `models/` and `assets/`: they hold other files (`yolov2.cfg`, the README
   screenshots). The app re-downloads a missing `yolov2.cfg` on its own.

Without these files the app still works on your own photos and videos; the KITTI demos and the reliability page
explain what is missing.

**Deploy on Streamlit Community Cloud:** commit `models/kitti_eval.json` and `assets/samples/` (about 6 MB), choose
Python 3.12. The weights are fetched on the first start (set `YOLO_WEIGHTS_URL` to use your own mirror).

**Tests:** `pytest` (about 10 s, no weights or internet needed).

## Project structure

```
app.py                          # Streamlit entry point: navigation + shared settings sidebar
app_pages/                      # photo.py, video.py, inside_yolo.py, reliability.py, about.py
src/yolo/darknet.py             # darknet cfg -> Keras model, official weights loader, exact reorg layer
src/yolo/decode.py              # yolo_head, box corners, scaling (from YAD2K, as used in the course)
src/yolo/postprocess.py         # the assignment: yolo_filter_boxes, iou, yolo_non_max_suppression, yolo_eval
src/detector.py                 # YOLOv2 wrapper, cached candidates, tiled detection
src/geometry.py                 # pinhole camera: distance and side offset
src/risk.py                     # in-my-lane test, headway and TTC warning levels
src/tracking.py                 # IoU tracker, time to collision from box growth
src/pipeline.py                 # one frame / a whole clip, end to end
src/evaluation.py, src/kitti.py # KITTI-style AP, remote zip reader, label parsing
src/drawing.py, src/video.py    # annotated frames, H.264 video in/out
src/weights.py                  # downloads + verifies the official weights
scripts/evaluate_kitti.py       # the evaluation (run by the notebook)
scripts/make_sample_clip.py     # the demo clip with LiDAR ground truth
notebooks/evaluate_on_kitti.ipynb
models/                         # yolov2.cfg (committed), yolov2.weights (downloaded), kitti_eval.json
assets/samples/                 # KITTI demo frames and clip (created by the notebook)
tests/                          # pytest
```

## Limitations

- **Daytime streets in one German city.** KITTI does not cover night, rain or glare.
- **Flat road, straight path.** On a bend, cars in the next lane can count as "in my lane" and the car ahead can be
  missed. Real systems use lane detection.
- **Distance depends on calibration.** For your own videos, a wrong field of view scales every distance by the same
  factor (time to collision is unaffected). Partly hidden cars look shorter, so they seem further away.
- **YOLOv2 is from 2016** and runs at about half a second per frame on a laptop CPU. Modern detectors are far more
  accurate and faster. This is a portfolio project, not a safety system.

## Data and acknowledgments

- **Course.** The YOLO concepts and the post-processing functions come from the *Car detection with YOLO* assignment
  of the [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by DeepLearning.AI on
  Coursera (Course 4: Convolutional Neural Networks, week 3). All rights to the course materials belong to
  DeepLearning.AI and Coursera. This repository contains none of the course's datasets, images or model files, and is
  not affiliated with or endorsed by DeepLearning.AI or Coursera.
- **YOLOv2:** J. Redmon, A. Farhadi (2017), *YOLO9000: Better, Faster, Stronger*. Weights and `yolov2.cfg` from
  [pjreddie.com/darknet/yolo](https://pjreddie.com/darknet/yolo/).
- **YAD2K:** Allan Zelener, [YAD2K](https://github.com/allanzelener/YAD2K) (MIT): the box decoding used in the course.
- **KITTI:** A. Geiger, P. Lenz, R. Urtasun (2012), *Are we ready for Autonomous Driving? The KITTI Vision Benchmark
  Suite*. [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/), CC BY-NC-SA 3.0. The demo frames and
  clip in `assets/samples/` are KITTI data under that license (non-commercial, share-alike).

## License

Code: MIT, see [LICENSE](LICENSE). The KITTI samples keep their CC BY-NC-SA 3.0 license.

**This project was vibe-coded with Claude. Any conceptual creativity remains that of author.**

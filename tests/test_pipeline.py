"""Detector post-processing, geometry, warnings, tracking and evaluation (no weights needed)."""
import numpy as np
import tensorflow as tf

from src.detector import Candidates, Detection, Raw, candidates, finalize, tile_spans
from src.evaluation import average_precision, match_image, threshold_curve
from src.geometry import Camera
from src.kitti import KittiObject, focal_length_from_calib, parse_labels, parse_tracking_labels
from src.risk import CAUTION, DANGER, SAFE, Settings, assess_frame, lead_object, locate
from src.tracking import IouTracker, ttc_from_distances, ttc_from_heights
from src.yolo.decode import yolo_head
from src.yolo.postprocess import as_numpy, yolo_eval


def random_raw(seed=0):
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(1, 19, 19, 425)).astype("float32")
    anchors = np.array([[0.57, 0.68], [1.87, 2.06], [3.34, 5.47], [7.88, 3.53], [9.77, 9.17]], "float32")
    outs = [o.numpy() for o in yolo_head(feats, anchors, 80)]
    return Raw(*(o[0] for o in outs), image_size=(1242, 375)), outs


def test_yolo_head_shapes_and_ranges():
    raw, _ = random_raw()
    assert raw.box_xy.shape == (19, 19, 5, 2) and raw.box_class_probs.shape == (19, 19, 5, 80)
    assert np.allclose(raw.box_class_probs.sum(-1), 1, atol=1e-5)
    # box centres are offset by their grid cell: x grows along the columns, y along the rows
    assert raw.box_xy[0, 18, 0, 0] > 18 / 19 and raw.box_xy[18, 0, 0, 1] > 18 / 19


def test_finalize_equals_yolo_eval():
    raw, outs = random_raw(3)
    for thr in (0.1, 0.3):
        expected = as_numpy(*yolo_eval(tuple(outs), (375, 1242), 20, thr, 0.5))
        dets = finalize(candidates(raw, floor=0.05), thr, 0.5, 20)
        assert np.allclose(sorted(d.score for d in dets), sorted(expected[0]))


def test_tile_spans():
    assert tile_spans((1000, 1000)) == []
    (a0, a1, _), (b0, b1, _) = tile_spans((1242, 375))
    assert a0 == 0 and b1 == 1242 and a1 > b0          # the halves overlap


def test_distance_and_lateral():
    cam = Camera.from_fov(1000, 500, 90.0)              # f = 500 px
    assert np.isclose(cam.focal_px, 500)
    assert np.isclose(cam.distance(50, 1.5), 15.0)      # 1.5 m car, 50 px tall -> 15 m
    assert np.isclose(cam.lateral(600, 10.0), 2.0)      # 100 px right of centre at 10 m -> 2 m


def car(y1, x1, y2, x2, score=0.9):
    return Detection(2, score, (y1, x1, y2, x2))


def test_path_and_headway_levels():
    cam = Camera.from_fov(1000, 500, 90.0)
    settings = Settings(speed_kmh=72)                    # 20 m/s
    near = car(225, 480, 275, 520)                       # 50 px tall -> 15 m, centred: 0.75 s headway
    mid = car(240, 490, 270, 510)                        # 30 px -> 25 m: 1.25 s
    side = car(225, 900, 275, 990)                       # far right: another lane
    objs = assess_frame(locate([near, mid, side], cam, settings), settings)
    assert [o.level for o in objs] == [DANGER, CAUTION, SAFE]
    assert not objs[2].in_path and lead_object(objs).det is near


def test_ttc_from_heights_constant_approach():
    t = np.arange(0, 2.0, 0.1)
    z = 20 - 5 * t                                      # closing at 5 m/s
    h = 500 * 1.5 / z
    assert np.isclose(ttc_from_heights(t, h), z[-1] / 5, rtol=0.02)
    assert ttc_from_heights(t, h[::-1]) is None          # moving away
    assert ttc_from_heights(t, np.full_like(t, 40.0)) is None


def test_ttc_ignores_one_bad_frame():
    t = np.arange(0, 2.0, 0.1)
    h = 500 * 1.5 / (30 - 2 * t)                        # true TTC at the end: 26.2 / 2 = 13 s
    h[-3] *= 1.6                                         # one wildly wrong box
    assert ttc_from_heights(t, h) > 6


def test_ttc_from_distances():
    t = np.arange(0, 2.0, 0.1)
    assert np.isclose(ttc_from_distances(t, 20 - 4 * t), (20 - 4 * t[-1]) / 4, rtol=1e-3)


def test_tracker_keeps_identity_and_measures_ttc():
    cam, settings, tracker = Camera.from_fov(1000, 500, 90.0), Settings(), IouTracker()
    ids, last = set(), None
    for k in range(15):
        t = k * 0.1
        h = 500 * 1.5 / (20 - 5 * t)
        objs = locate([car(250 - h / 2, 500 - h, 250 + h / 2, 500 + h)], cam, settings)
        tracker.update(t, objs)
        ids.add(objs[0].track_id)
        last = objs[0]
    assert ids == {1} and last.ttc_s is not None and np.isclose(last.ttc_s, (20 - 5 * 1.4) / 5, rtol=0.05)


def kobj(kind, box, occ=0, trunc=0.0):
    return KittiObject(kind, trunc, occ, box, 1.5, (0.0, 1.6, 10.0))


def test_match_image_rules():
    gts = [kobj("Car", (100, 100, 200, 180)), kobj("Van", (400, 100, 500, 180)),
           kobj("DontCare", (700, 100, 800, 180))]
    dets = [(0.9, "car", (100, 100, 180, 200)),          # (y1, x1, y2, x2) on the car: TP
            (0.8, "car", (100, 400, 180, 500)),          # on the van: ignored
            (0.7, "car", (100, 700, 180, 800)),          # in DontCare: ignored
            (0.6, "car", (300, 300, 380, 400)),          # nothing there: FP
            (0.5, "person", (100, 100, 180, 200))]       # other category: not counted
    pairs, n = match_image(dets, gts, "Car", "moderate", 0.7)
    assert n == 1 and pairs == [(0.9, 1), (0.6, 0)]


def test_average_precision():
    assert average_precision([0.9, 0.8], [1, 1], 2) == 1.0
    assert average_precision([0.9], [1], 2) == 0.5
    assert average_precision([], [], 3) == 0.0
    row = threshold_curve([0.9, 0.5], [1, 0], 2, [0.6])[0]
    assert row["precision"] == 1.0 and row["recall"] == 0.5


def test_kitti_parsers():
    line = "Car 0.00 1 -1.5 100.0 150.0 300.0 250.0 1.52 1.70 4.10 1.20 1.65 12.50 -1.6"
    obj = parse_labels(line)[0]
    assert obj.kind == "Car" and obj.occluded == 1 and obj.box_height == 100 and obj.location[2] == 12.5
    frames = parse_tracking_labels("3 7 " + line)
    assert frames[3][0].track_id == 7
    assert focal_length_from_calib("P0: 1 0 0\nP2: 721.5 0 609.5 44.8\n") == 721.5

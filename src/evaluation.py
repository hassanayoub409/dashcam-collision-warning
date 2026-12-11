"""KITTI-style evaluation: average precision, precision/recall per threshold, recall by distance, distance error.

Follows the KITTI object benchmark protocol in its essentials: easy / moderate / hard difficulty levels,
IoU 0.7 for cars and 0.5 for pedestrians, ignored neighbour classes (a detection on a van is neither right nor
wrong for "Car"), DontCare regions, and 40-point interpolated AP. YOLOv2 has COCO classes, so a COCO "car" or
"truck" counts as a KITTI Car and a COCO "person" as a KITTI Pedestrian.
"""
import numpy as np

from .kitti import DIFFICULTY, meets_difficulty
from .yolo.postprocess import iou

CATEGORIES = {
    "Car": {"gt": {"Car"}, "neighbours": {"Van", "Truck"}, "pred": {"car", "truck"}},
    "Pedestrian": {"gt": {"Pedestrian"}, "neighbours": {"Person_sitting", "Cyclist"}, "pred": {"person"}},
}
DISTANCE_BINS = [0, 10, 20, 30, 40, 50, 70]


def _xyxy(box_yxyx):
    y1, x1, y2, x2 = box_yxyx
    return (x1, y1, x2, y2)


def match_image(dets, gts, category, level, iou_threshold):
    """Label one image's detections of a category as true (1) or false (0) positives.

    dets: list of (score, class name, (y1, x1, y2, x2)); gts: list of KittiObject.
    Returns (list of (score, label) for non-ignored detections, number of ground-truth objects that count).
    """
    cfg = CATEGORIES[category]
    min_h = DIFFICULTY[level][0]
    valid = [g for g in gts if g.kind in cfg["gt"] and meets_difficulty(g, level)]
    ignored = [g for g in gts if g.kind in cfg["neighbours"] or (g.kind in cfg["gt"] and not meets_difficulty(g, level))]
    dontcare = [g for g in gts if g.kind == "DontCare"]
    matched = [False] * len(valid)
    out = []
    for score, name, box in sorted((d for d in dets if d[1] in cfg["pred"]), key=lambda d: -d[0]):
        b = _xyxy(box)
        overlaps = [iou(b, g.box) if not matched[i] else -1 for i, g in enumerate(valid)]
        best = int(np.argmax(overlaps)) if overlaps else -1
        if best >= 0 and overlaps[best] >= iou_threshold:
            matched[best] = True
            out.append((score, 1))
            continue
        if any(iou(b, g.box) >= iou_threshold for g in ignored):
            continue
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        if any(_intersection(b, g.box) / area >= 0.5 for g in dontcare):
            continue
        if b[3] - b[1] < min_h:
            continue
        out.append((score, 0))
    return out, len(valid)


def _intersection(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def average_precision(scores, labels, n_gt, points=40):
    """KITTI's 40-point interpolated average precision."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    labels = np.asarray(labels)[order]
    tp, fp = np.cumsum(labels), np.cumsum(1 - labels)
    recall, precision = tp / n_gt, tp / np.maximum(tp + fp, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = 0.0
    for r in np.linspace(1 / points, 1, points):
        hit = np.nonzero(recall >= r)[0]
        ap += envelope[hit[0]] if hit.size else 0.0
    return float(ap / points)


def threshold_curve(scores, labels, n_gt, thresholds):
    """Precision, recall and F1 when keeping detections with score >= t, for every t."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    rows = []
    for t in thresholds:
        keep = scores >= t
        tp = int(labels[keep].sum())
        fp = int(keep.sum() - tp)
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / n_gt if n_gt else 0.0
        rows.append({"threshold": round(float(t), 3), "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if p + r else 0.0, "false_positives": fp})
    return rows


def best_box(gt, dets, names, min_score):
    """The detection (of the given class names) that overlaps a ground-truth object most, and its IoU."""
    best, best_iou = None, 0.0
    for score, name, box in dets:
        if name in names and score >= min_score:
            o = iou(_xyxy(box), gt.box)
            if o > best_iou:
                best, best_iou = (score, name, box), o
    return best, best_iou


def distance_bin(z):
    for lo, hi in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:]):
        if lo <= z < hi:
            return f"{lo}-{hi} m"
    return f"{DISTANCE_BINS[-1]}+ m"


def bin_labels():
    return [f"{lo}-{hi} m" for lo, hi in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:])] + [f"{DISTANCE_BINS[-1]}+ m"]


def summarize_errors(rel_errors):
    e = np.abs(np.asarray(rel_errors, dtype=float))
    if e.size == 0:
        return None
    return {"n": int(e.size), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "within_10": float(np.mean(e <= 0.10)), "within_20": float(np.mean(e <= 0.20))}

"""YOLOv2 detector: network -> yolo_head -> score filtering -> non-max suppression.

The expensive part (the network) runs once per image. Its output is reduced to `Candidates`: every box whose
best class score reaches a low floor. Any higher score threshold and any NMS setting can then be applied
instantly, which is what lets the app's sliders respond without re-running the network.
"""
from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from .classes import COCO_CLASSES
from .yolo.darknet import load_yolo
from .yolo.decode import preprocess_image, scale_boxes, yolo_boxes_to_corners, yolo_head
from .yolo.postprocess import as_numpy, yolo_filter_boxes, yolo_non_max_suppression

CANDIDATE_FLOOR = 0.05   # lowest score threshold the app offers


@dataclass
class Raw:
    """yolo_head output for one image (no batch axis), plus the original image size."""
    box_xy: np.ndarray            # (19, 19, 5, 2)
    box_wh: np.ndarray            # (19, 19, 5, 2)
    box_confidence: np.ndarray    # (19, 19, 5, 1)
    box_class_probs: np.ndarray   # (19, 19, 5, 80)
    image_size: tuple             # (width, height)

    def outputs(self):
        return self.box_xy, self.box_wh, self.box_confidence, self.box_class_probs


@dataclass
class Candidates:
    """Boxes that passed the score floor, in pixels: boxes are (y1, x1, y2, x2)."""
    scores: np.ndarray
    boxes: np.ndarray
    classes: np.ndarray
    image_size: tuple

    def to_dict(self):
        return {"scores": self.scores, "boxes": self.boxes, "classes": self.classes,
                "image_size": np.array(self.image_size)}


@dataclass
class Detection:
    cls: int
    score: float
    box: tuple   # (y1, x1, y2, x2) pixels

    @property
    def name(self):
        return COCO_CLASSES[self.cls]

    @property
    def height(self):
        return self.box[2] - self.box[0]

    @property
    def center_x(self):
        return (self.box[1] + self.box[3]) / 2


class YoloV2:
    def __init__(self, cfg_path, weights_path):
        self.model, region = load_yolo(cfg_path, weights_path)
        self.anchors, self.num_classes = region["anchors"], region["num_classes"]
        self.input_size = region["input_size"]
        self._forward = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)

    def raw(self, images):
        """List of PIL images -> list of Raw (one batched forward pass)."""
        batch = np.concatenate([preprocess_image(im, self.input_size) for im in images])
        outs = yolo_head(self._forward(tf.constant(batch)), self.anchors, self.num_classes)
        outs = [o.numpy() for o in outs]
        return [Raw(*(o[i] for o in outs), image_size=im.size) for i, im in enumerate(images)]

    def candidates(self, images, floor=CANDIDATE_FLOOR, tiled=False, batch=8):
        """Candidate boxes for each image.

        tiled: also run the network on two overlapping halves of every wide image and merge all boxes.
        YOLOv2 squeezes every image into a 608x608 square; a 1242x375 KITTI frame loses half its width, and
        pedestrians become a few pixels wide. Each half is squeezed far less. Costs three passes instead of one.
        """
        jobs = []   # (image index, crop, x offset, (inner-edge x range) or None)
        for k, im in enumerate(images):
            jobs.append((k, im, 0, None))
            if tiled:
                for x0, x1, cut in tile_spans(im.size):
                    jobs.append((k, im.crop((x0, 0, x1, im.height)), x0, cut))
        raws = []
        for start in range(0, len(jobs), batch):
            raws += self.raw([j[1] for j in jobs[start:start + batch]])
        parts = [[] for _ in images]
        for (k, _, x0, cut), raw in zip(jobs, raws):
            c = candidates(raw, floor)
            if cut is not None:
                # boxes touching the tile's cut edge are objects sliced in two: the other passes see them whole
                keep = (c.boxes[:, 3] < cut[1]) if cut[0] == "right" else (c.boxes[:, 1] > cut[1])
                c = Candidates(c.scores[keep], c.boxes[keep] + np.array([0, x0, 0, x0], "float32"),
                               c.classes[keep], c.image_size)
            parts[k].append(c)
        return [merge(p, im.size) for p, im in zip(parts, images)]


def tile_spans(image_size, overlap=0.1, min_aspect=1.4):
    """Two overlapping halves of a wide image: [(x0, x1, (which edge is cut, cut x in tile coords))]."""
    width, height = image_size
    if width / height < min_aspect:
        return []
    tile = int(width * (0.5 + overlap / 2))
    return [(0, tile, ("right", tile - 2)), (width - tile, width, ("left", 2))]


def merge(parts, image_size):
    return Candidates(np.concatenate([p.scores for p in parts]), np.concatenate([p.boxes for p in parts]),
                      np.concatenate([p.classes for p in parts]), tuple(image_size))


def candidates(raw, floor=CANDIDATE_FLOOR):
    """First half of the assignment's yolo_eval: corners, score filter, scale to pixels."""
    boxes = yolo_boxes_to_corners(raw.box_xy, raw.box_wh)
    scores, boxes, classes = yolo_filter_boxes(boxes, raw.box_confidence, raw.box_class_probs, threshold=floor)
    width, height = raw.image_size
    boxes = scale_boxes(boxes, (height, width))
    return Candidates(*as_numpy(scores, boxes, classes), image_size=tuple(raw.image_size))


def finalize(cands, score_threshold=0.3, iou_threshold=0.5, max_boxes=30, keep=None):
    """Second half of yolo_eval: a (higher) score threshold, then per-class non-max suppression.

    Filtering at a floor and then again at `score_threshold` keeps exactly the boxes yolo_eval would keep, so
    finalize(candidates(raw, floor), t, ...) equals yolo_eval(raw, ..., score_threshold=t) for any t >= floor.
    `keep` optionally restricts the result to some class names.
    """
    mask = cands.scores >= score_threshold
    if keep is not None:
        mask &= np.isin(cands.classes, [COCO_CLASSES.index(n) for n in keep])
    if not mask.any():
        return []
    scores, boxes, classes = as_numpy(*yolo_non_max_suppression(
        cands.scores[mask], cands.boxes[mask], cands.classes[mask], max_boxes, iou_threshold))
    return [Detection(int(c), float(s), tuple(float(v) for v in b)) for s, b, c in zip(scores, boxes, classes)]


def clip_box(box, image_size):
    """Clip a (y1, x1, y2, x2) box to the image."""
    width, height = image_size
    y1, x1, y2, x2 = box
    return (max(0.0, y1), max(0.0, x1), min(float(height), y2), min(float(width), x2))

"""The assignment's own unit tests, run on src/yolo/postprocess.py.  Run from the repo root:  python -m pytest -q"""
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.ops import EagerTensor

from src.yolo.postprocess import iou, yolo_eval, yolo_filter_boxes, yolo_non_max_suppression


def test_yolo_filter_boxes():
    tf.random.set_seed(10)
    box_confidence = tf.random.normal([19, 19, 5, 1], mean=1, stddev=4, seed=1)
    boxes = tf.random.normal([19, 19, 5, 4], mean=1, stddev=4, seed=1)
    box_class_probs = tf.random.normal([19, 19, 5, 80], mean=1, stddev=4, seed=1)
    scores, boxes, classes = yolo_filter_boxes(boxes, box_confidence, box_class_probs, threshold=0.5)
    assert all(type(t) == EagerTensor for t in (scores, boxes, classes))
    assert scores.shape == (1789,) and boxes.shape == (1789, 4) and classes.shape == (1789,)
    assert np.isclose(scores[2].numpy(), 9.270486)
    assert np.allclose(boxes[2].numpy(), [4.6399336, 3.2303846, 4.431282, -2.202031])
    assert classes[2].numpy() == 8


def test_iou():
    assert np.isclose(iou((2, 1, 4, 3), (1, 2, 3, 4)), 0.14285714)
    assert iou((1, 2, 3, 4), (5, 6, 7, 8)) == 0          # no overlap
    assert iou((1, 1, 2, 2), (2, 2, 3, 3)) == 0          # touch at a vertex
    assert iou((1, 1, 3, 3), (2, 3, 3, 4)) == 0          # touch along an edge
    assert iou((1, 1, 1, 1), (1, 1, 1, 1)) == 0          # zero-area boxes do not divide by zero


def test_yolo_non_max_suppression_slides_example():
    scores = np.array([0.855, 0.828])
    boxes = np.array([[0.45, 0.2, 1.01, 2.6], [0.42, 0.15, 1.7, 1.01]])
    for thr in (0.9, 0.1):     # different classes are never suppressed
        s, b, c = yolo_non_max_suppression(scores, boxes, np.array([0, 1]), iou_threshold=thr)
        assert np.allclose(s.numpy(), [0.855, 0.828]) and np.array_equal(c.numpy(), [0, 1])
    s, b, c = yolo_non_max_suppression(scores, boxes, np.array([0, 0]), iou_threshold=0.15)
    assert np.allclose(s.numpy(), [0.855]) and np.allclose(b.numpy(), [[0.45, 0.2, 1.01, 2.6]])
    s, b, c = yolo_non_max_suppression(scores, boxes, [0, 0], iou_threshold=0.9)
    assert np.allclose(s.numpy(), [0.855, 0.828])


def test_yolo_non_max_suppression_generic():
    """Port of the assignment's unit_tests.test_yolo_non_max_suppression."""
    tf.random.set_seed(10)
    scores = tf.random.uniform([54], minval=0.5, maxval=1, seed=1)
    boxes = tf.random.uniform([54, 4], minval=0, maxval=1, seed=1)
    classes = tf.random.uniform([54], minval=0, maxval=3, seed=1, dtype=tf.dtypes.int32)
    scores, boxes, classes = yolo_non_max_suppression(scores, boxes, classes, max_boxes=54, iou_threshold=0.2)
    assert type(scores) == EagerTensor and scores.shape == (33,) and boxes.shape == (33, 4)

    scores = tf.random.uniform([54], minval=0, maxval=1, seed=1)
    boxes = tf.random.uniform([54, 4], minval=0, maxval=1, seed=1)
    classes = tf.random.uniform([54], minval=0, maxval=3, seed=1, dtype=tf.dtypes.int32)
    scores, boxes, classes = yolo_non_max_suppression(scores, boxes, classes, max_boxes=100, iou_threshold=0.6)
    assert scores.shape == (54,)
    assert np.isclose(scores[2].numpy(), 0.955631)
    assert np.allclose(boxes[2].numpy(), [0.7465193, 0.18206751, 0.61741614, 0.05437398])
    assert np.isclose(classes[2].numpy(), 1)


def test_yolo_non_max_suppression_with_no_boxes():
    s, b, c = yolo_non_max_suppression(np.zeros(0), np.zeros((0, 4)), np.zeros(0, "int64"))
    assert s.shape == (0,) and b.shape == (0, 4) and c.shape == (0,)


def test_yolo_eval():
    tf.random.set_seed(10)
    yolo_outputs = (tf.random.normal([19, 19, 5, 2], mean=1, stddev=4, seed=1),
                    tf.random.normal([19, 19, 5, 2], mean=1, stddev=4, seed=1),
                    tf.random.normal([19, 19, 5, 1], mean=1, stddev=4, seed=1),
                    tf.random.normal([19, 19, 5, 80], mean=1, stddev=4, seed=1))
    scores, boxes, classes = yolo_eval(yolo_outputs)
    assert scores.shape == (10,) and boxes.shape == (10, 4) and classes.shape == (10,)
    assert np.isclose(scores[2].numpy(), 171.60194)
    assert np.allclose(boxes[2].numpy(), [-1240.3483, -3212.5881, -645.78, 2024.3052])
    assert np.isclose(classes[2].numpy(), 16)

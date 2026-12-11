"""Turn the raw (19, 19, 425) network output into boxes, confidences and class probabilities.

`yolo_head`, `yolo_boxes_to_corners` and `scale_boxes` follow YAD2K by Allan Zelener (MIT License), as used in
the course assignment, ported from the removed Keras 2 backend functions to plain TensorFlow ops.
"""
import numpy as np
import tensorflow as tf
from PIL import Image


def yolo_head(feats, anchors, num_classes):
    """Convert final layer features to bounding box parameters.

    Arguments:
    feats -- network output, shape (m, n_H, n_W, num_anchors * (5 + num_classes))
    anchors -- array (num_anchors, 2) of anchor widths and heights, in grid cells
    num_classes -- number of classes

    Returns (all relative to the image, in [0, 1] for box positions):
    box_xy -- (m, n_H, n_W, num_anchors, 2) box centres (x, y)
    box_wh -- (m, n_H, n_W, num_anchors, 2) box widths and heights
    box_confidence -- (m, n_H, n_W, num_anchors, 1) probability that the box contains an object, p_c
    box_class_probs -- (m, n_H, n_W, num_anchors, num_classes) class probabilities c_1 ... c_80
    """
    feats = tf.convert_to_tensor(feats, tf.float32)
    num_anchors = len(anchors)
    anchors_tensor = tf.reshape(tf.constant(anchors, tf.float32), [1, 1, 1, num_anchors, 2])

    conv_dims = tf.shape(feats)[1:3]                           # (n_H, n_W)
    grid_y, grid_x = tf.meshgrid(tf.range(conv_dims[0]), tf.range(conv_dims[1]), indexing="ij")
    conv_index = tf.cast(tf.stack([grid_x, grid_y], axis=-1), tf.float32)[None, :, :, None, :]   # (x, y)

    feats = tf.reshape(feats, [-1, conv_dims[0], conv_dims[1], num_anchors, num_classes + 5])
    conv_dims_xy = tf.cast(tf.reshape(conv_dims[::-1], [1, 1, 1, 1, 2]), tf.float32)              # (W, H)

    box_xy = tf.sigmoid(feats[..., :2])
    box_wh = tf.exp(feats[..., 2:4])
    box_confidence = tf.sigmoid(feats[..., 4:5])
    box_class_probs = tf.nn.softmax(feats[..., 5:])

    # Adjust predictions to each spatial grid point and anchor size.
    box_xy = (box_xy + conv_index) / conv_dims_xy
    box_wh = box_wh * anchors_tensor / conv_dims_xy
    return box_xy, box_wh, box_confidence, box_class_probs


def yolo_boxes_to_corners(box_xy, box_wh):
    """Convert YOLO box predictions (centre, size) to corners (y_min, x_min, y_max, x_max)."""
    box_mins = box_xy - (box_wh / 2.)
    box_maxes = box_xy + (box_wh / 2.)
    return tf.concat([
        box_mins[..., 1:2],   # y_min
        box_mins[..., 0:1],   # x_min
        box_maxes[..., 1:2],  # y_max
        box_maxes[..., 0:1],  # x_max
    ], axis=-1)


def scale_boxes(boxes, image_shape):
    """Scale relative corner boxes to pixels of an image of shape (height, width)."""
    height, width = float(image_shape[0]), float(image_shape[1])
    image_dims = tf.reshape(tf.constant([height, width, height, width], tf.float32), [1, 4])
    return boxes * image_dims


def preprocess_image(image, model_image_size=(608, 608)):
    """PIL image -> (1, H, W, 3) float array in [0, 1], resized (not letterboxed) as in the assignment."""
    resized = image.convert("RGB").resize(tuple(reversed(model_image_size)), Image.Resampling.BICUBIC)
    return (np.asarray(resized, dtype="float32") / 255.0)[None]

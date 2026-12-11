"""From 1,805 candidate boxes to a handful of detections: score thresholding and non-max suppression.

These are the four functions of the Deep Learning Specialization's YOLO assignment (Convolutional Neural
Networks, week 3), with the same signatures, so the assignment's unit tests run on them unchanged
(see tests/test_postprocess.py). Two changes from the assignment versions are marked "Change:".
"""
import numpy as np
import tensorflow as tf

from .decode import scale_boxes, yolo_boxes_to_corners


def yolo_filter_boxes(boxes, box_confidence, box_class_probs, threshold=.6):
    """Filters YOLO boxes by thresholding on object and class confidence.

    Arguments:
        boxes -- tensor of shape (19, 19, 5, 4)
        box_confidence -- tensor of shape (19, 19, 5, 1)
        box_class_probs -- tensor of shape (19, 19, 5, 80)
        threshold -- real value, if [ highest class probability score < threshold],
                     then get rid of the corresponding box

    Returns:
        scores -- tensor of shape (None,), containing the class probability score for selected boxes
        boxes -- tensor of shape (None, 4), containing (b_x, b_y, b_h, b_w) coordinates of selected boxes
        classes -- tensor of shape (None,), containing the index of the class detected by the selected boxes
    """
    # Step 1: box score = p_c * c_i for every class
    box_scores = box_confidence * box_class_probs

    # Step 2: the best class of every box, and its score
    box_classes = tf.math.argmax(box_scores, axis=-1)
    box_class_scores = tf.math.reduce_max(box_scores, axis=-1)

    # Step 3: keep the boxes whose best score reaches the threshold
    filtering_mask = box_class_scores >= threshold

    # Step 4: apply the mask
    scores = tf.boolean_mask(box_class_scores, filtering_mask)
    boxes = tf.boolean_mask(boxes, filtering_mask)
    classes = tf.boolean_mask(box_classes, filtering_mask)
    return scores, boxes, classes


def iou(box1, box2):
    """Intersection over union (IoU) between box1 and box2.

    Arguments:
    box1 -- first box, list object with coordinates (box1_x1, box1_y1, box1_x2, box_1_y2)
    box2 -- second box, list object with coordinates (box2_x1, box2_y1, box2_x2, box2_y2)
    """
    (box1_x1, box1_y1, box1_x2, box1_y2) = box1
    (box2_x1, box2_y1, box2_x2, box2_y2) = box2

    # Intersection: the top-left corner furthest right/down, the bottom-right corner furthest left/up
    xi1 = max(box1_x1, box2_x1)
    yi1 = max(box1_y1, box2_y1)
    xi2 = min(box1_x2, box2_x2)
    yi2 = min(box1_y2, box2_y2)
    inter_width = max(xi2 - xi1, 0)
    inter_height = max(yi2 - yi1, 0)
    inter_area = inter_width * inter_height

    # Union(A, B) = A + B - Inter(A, B)
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
    union_area = box1_area + box2_area - inter_area

    # Change: guard against two zero-area boxes, which the assignment version divides by zero on
    iou = inter_area / union_area if union_area > 0 else 0.0
    return iou


def yolo_non_max_suppression(scores, boxes, classes, max_boxes=10, iou_threshold=0.5):
    """Applies non-max suppression (NMS) to a set of boxes, separately for each class.

    Arguments:
    scores -- tensor of shape (None,), output of yolo_filter_boxes()
    boxes -- tensor of shape (None, 4), output of yolo_filter_boxes() that have been scaled to the image size
    classes -- tensor of shape (None,), output of yolo_filter_boxes()
    max_boxes -- integer, maximum number of predicted boxes you'd like
    iou_threshold -- real value, "intersection over union" threshold used for NMS filtering

    Returns:
    scores -- tensor of shape (None, ), predicted score for each box
    boxes -- tensor of shape (None, 4), predicted box coordinates
    classes -- tensor of shape (None, ), predicted class for each box
    """
    boxes = tf.cast(boxes, dtype=tf.float32)
    scores = tf.cast(scores, dtype=tf.float32)
    classes = tf.convert_to_tensor(classes)

    nms_indices = []
    classes_labels = tf.unique(classes)[0]  # Get unique classes

    for label in classes_labels:
        filtering_mask = classes == label

        # Boxes and scores of this class
        boxes_label = tf.boolean_mask(boxes, filtering_mask)
        scores_label = tf.boolean_mask(scores, filtering_mask)

        if tf.shape(scores_label)[0] > 0:  # Check if there are any boxes to process
            # Indices (within this class) of the boxes to keep
            nms_indices_label = tf.image.non_max_suppression(
                boxes_label,
                scores_label,
                max_boxes,
                iou_threshold=iou_threshold)

            # Original indices of the selected boxes
            selected_indices = tf.squeeze(tf.where(filtering_mask), axis=1)
            nms_indices.append(tf.gather(selected_indices, nms_indices_label))

    # Change: no box survived the score threshold (an empty road). The assignment version crashes in tf.concat.
    if not nms_indices:
        return scores[:0], boxes[:0], classes[:0]

    # Flatten the list of indices and select the kept boxes
    nms_indices = tf.concat(nms_indices, axis=0)
    scores = tf.gather(scores, nms_indices)
    boxes = tf.gather(boxes, nms_indices)
    classes = tf.gather(classes, nms_indices)

    # Sort by scores and return the top max_boxes
    sort_order = tf.argsort(scores, direction='DESCENDING').numpy()
    scores = tf.gather(scores, sort_order[0:max_boxes])
    boxes = tf.gather(boxes, sort_order[0:max_boxes])
    classes = tf.gather(classes, sort_order[0:max_boxes])
    return scores, boxes, classes


def yolo_eval(yolo_outputs, image_shape=(720, 1280), max_boxes=10, score_threshold=.6, iou_threshold=.5):
    """Converts the output of the YOLO encoding (a lot of boxes) to predicted boxes, scores and classes.

    Arguments:
    yolo_outputs -- output of yolo_head: (box_xy, box_wh, box_confidence, box_class_probs)
    image_shape -- (height, width) of the original image, to scale the boxes to pixels
    max_boxes -- integer, maximum number of predicted boxes you'd like
    score_threshold -- real value, if [ highest class probability score < threshold], then get rid of the box
    iou_threshold -- real value, "intersection over union" threshold used for NMS filtering

    Returns:
    scores -- tensor of shape (None, ), predicted score for each box
    boxes -- tensor of shape (None, 4), predicted box corners (y_min, x_min, y_max, x_max) in pixels
    classes -- tensor of shape (None,), predicted class for each box
    """
    box_xy, box_wh, box_confidence, box_class_probs = yolo_outputs

    # Convert boxes to corner coordinates, ready for filtering
    boxes = yolo_boxes_to_corners(box_xy, box_wh)

    # Score filtering
    scores, boxes, classes = yolo_filter_boxes(boxes, box_confidence, box_class_probs, threshold=score_threshold)

    # Scale boxes back to the original image shape
    boxes = scale_boxes(boxes, image_shape)

    # Non-max suppression
    scores, boxes, classes = yolo_non_max_suppression(scores, boxes, classes, max_boxes, iou_threshold=iou_threshold)
    return scores, boxes, classes


def as_numpy(scores, boxes, classes):
    """Detections as plain numpy arrays: scores (n,), boxes (n, 4), classes (n,) int."""
    return (np.asarray(scores, dtype="float32").reshape(-1), np.asarray(boxes, dtype="float32").reshape(-1, 4),
            np.asarray(classes).astype("int64").reshape(-1))

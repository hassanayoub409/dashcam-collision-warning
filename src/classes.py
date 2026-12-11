"""The 80 COCO classes YOLOv2 knows (in the network's output order) and what we know about road users."""

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# Typical real-world height (metres) of what the box covers, used to turn box height into distance.
# These are textbook priors; `kitti_eval.json` replaces car and person with values fitted on KITTI.
ROAD_USERS = {
    "car": 1.50,
    "truck": 3.00,
    "bus": 3.20,
    "motorcycle": 1.30,
    "bicycle": 1.05,
    "person": 1.70,
}
VEHICLES = {"car", "truck", "bus", "motorcycle"}
VULNERABLE = {"person", "bicycle"}


def track_group(name):
    """Classes that can flip into each other between video frames (a van seen as car, then truck)."""
    return "vehicle" if name in VEHICLES else name

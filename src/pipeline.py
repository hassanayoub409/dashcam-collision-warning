"""The complete warning pipeline for one frame or a whole clip, starting from cached candidate boxes."""
from dataclasses import dataclass

from .detector import Detection, finalize
from .risk import RoadObject, assess_frame, lead_object, locate, overall_level
from .tracking import IouTracker


@dataclass
class Thresholds:
    score: float = 0.3
    iou: float = 0.5
    max_boxes: int = 30


@dataclass
class FrameResult:
    t: float
    objects: list[RoadObject]
    others: list[Detection]   # not road users: traffic lights, signs, ...
    level: str
    lead: RoadObject | None


def analyze_frame(cands, camera, settings, th, t=0.0, tracker=None, use_headway=True):
    detections = finalize(cands, th.score, th.iou, th.max_boxes)
    objects = locate(detections, camera, settings)
    road = {id(o.det) for o in objects}
    others = [d for d in detections if id(d) not in road]
    if tracker is not None:
        tracker.update(t, objects)
    assess_frame(objects, settings, use_headway=use_headway)
    return FrameResult(t, objects, others, overall_level(objects), lead_object(objects))


def analyze_clip(cands_list, times, camera, settings, th, use_headway=False):
    """Run the pipeline over consecutive frames with a tracker, so every object gets a time to collision."""
    tracker = IouTracker()
    return [analyze_frame(c, camera, settings, th, t, tracker, use_headway) for c, t in zip(cands_list, times)]

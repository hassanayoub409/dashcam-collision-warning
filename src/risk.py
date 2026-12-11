"""From detections to warnings: distance, path, headway and time-to-collision.

Two standard measures of how close a car is to a collision:
- Time headway = distance / own speed. Driving courses teach "keep two seconds"; under one second is tailgating.
- Time to collision (TTC) = distance / closing speed, from video. Forward-collision-warning systems typically
  alert at a TTC of about 2 to 2.5 seconds.
"""
from dataclasses import dataclass, field

from .classes import ROAD_USERS, VEHICLES, VULNERABLE
from .detector import Detection, clip_box

SAFE, CAUTION, DANGER = "safe", "caution", "danger"
LEVEL_ORDER = {SAFE: 0, CAUTION: 1, DANGER: 2}
COLORS = {DANGER: "#D9361E", CAUTION: "#F5B52E", SAFE: "#4F7D32", "outside": "#FFD16A"}


@dataclass
class Settings:
    speed_kmh: float = 50.0            # own speed, for headway on single images
    lane_half_width_m: float = 1.75    # half a 3.5 m lane: what counts as "in my path"
    vulnerable_margin_m: float = 1.0   # pedestrians and cyclists: a wider corridor, they can step in
    headway_danger_s: float = 1.0
    headway_caution_s: float = 2.0
    ttc_danger_s: float = 2.0
    ttc_caution_s: float = 4.0
    camera_height_m: float = 1.3       # only for drawing the corridor
    heights: dict = field(default_factory=lambda: dict(ROAD_USERS))


@dataclass
class RoadObject:
    det: Detection
    distance_m: float
    lateral_m: float
    in_path: bool
    cut_off: bool               # box touches the image border: real size unknown, distance is an upper bound
    level: str = SAFE
    reason: str = ""
    track_id: int = -1
    ttc_s: float | None = None             # video only
    true_distance_m: float | None = None   # KITTI samples only

    @property
    def name(self):
        return self.det.name


def headway_level(distance_m, settings):
    speed = settings.speed_kmh / 3.6
    if speed <= 0:
        return SAFE, None
    headway = distance_m / speed
    if headway < settings.headway_danger_s:
        return DANGER, headway
    if headway < settings.headway_caution_s:
        return CAUTION, headway
    return SAFE, headway


def ttc_level(ttc_s, settings):
    if ttc_s is None:
        return SAFE
    if ttc_s < settings.ttc_danger_s:
        return DANGER
    if ttc_s < settings.ttc_caution_s:
        return CAUTION
    return SAFE


def locate(detections, camera, settings):
    """Distance, lateral offset and path test for every road user among the detections."""
    objects = []
    for det in detections:
        if det.name not in settings.heights:
            continue
        y1, x1, y2, x2 = clip_box(det.box, (camera.width, camera.height))
        cut_off = y1 <= 1 or y2 >= camera.height - 1 or x1 <= 1 or x2 >= camera.width - 1
        distance = camera.distance(y2 - y1, settings.heights[det.name])
        lateral = camera.lateral((x1 + x2) / 2, distance)
        half = settings.lane_half_width_m + (settings.vulnerable_margin_m if det.name in VULNERABLE else 0)
        # A wide object (a bus side-on) is in the path if any part of it is: use its nearest edge.
        half_width_m = (x2 - x1) / 2 * distance / camera.focal_px
        objects.append(RoadObject(det, distance, lateral, abs(lateral) - half_width_m < half, cut_off))
    return objects


def assess_frame(objects, settings, use_headway=True):
    """Give every object a warning level. Only objects in our path can be a hazard."""
    for o in objects:
        if not o.in_path:
            o.level, o.reason = SAFE, "outside your path"
            continue
        level, reason = SAFE, ""
        if use_headway and settings.speed_kmh > 0:
            level, headway = headway_level(o.distance_m, settings)
            reason = f"{headway:.1f} s headway at {settings.speed_kmh:.0f} km/h"
        t_level = ttc_level(o.ttc_s, settings)
        if LEVEL_ORDER[t_level] >= LEVEL_ORDER[level] and o.ttc_s is not None:
            level, reason = t_level, f"time to collision {o.ttc_s:.1f} s"
        o.level, o.reason = level, reason or "in your path, not closing in"
    return objects


def lead_object(objects):
    """The nearest object in our path (the one a collision warning is about)."""
    in_path = [o for o in objects if o.in_path]
    return min(in_path, key=lambda o: o.distance_m) if in_path else None


def overall_level(objects):
    return max((o.level for o in objects), key=lambda level: LEVEL_ORDER[level], default=SAFE)


def is_vehicle(name):
    return name in VEHICLES

"""Monocular geometry: how far away is a detected object, and is it in front of us?

Pinhole camera: an object of real height H metres at distance Z metres appears h = f * H / Z pixels tall,
where f is the focal length in pixels. So Z = f * H / h. Its sideways offset from the camera axis is
X = (u - c_x) * Z / f, with u its horizontal centre in the image.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal_px: float
    horizon: float = 0.5   # image row of the horizon, as a fraction of the height (only used for drawing)

    @classmethod
    def from_fov(cls, width, height, hfov_deg, horizon=0.5):
        """Camera from its horizontal field of view (what dashcam spec sheets give)."""
        return cls(width, height, (width / 2) / math.tan(math.radians(hfov_deg) / 2), horizon)

    @property
    def hfov_deg(self):
        return math.degrees(2 * math.atan((self.width / 2) / self.focal_px))

    def distance(self, box_height_px, real_height_m):
        return self.focal_px * real_height_m / max(box_height_px, 1.0)

    def lateral(self, u_px, distance_m):
        return (u_px - self.width / 2) * distance_m / self.focal_px

    def ground_point(self, lateral_m, distance_m, camera_height_m):
        """Image (x, y) of a point on a flat road, for drawing the lane corridor."""
        x = self.width / 2 + self.focal_px * lateral_m / distance_m
        y = self.horizon * self.height + self.focal_px * camera_height_m / distance_m
        return x, y


CAMERA_PRESETS = {   # horizontal field of view in degrees
    "Typical dashcam (≈ 110°)": 110.0,
    "Wide dashcam (≈ 130°)": 130.0,
    "Phone, main camera (≈ 70°)": 70.0,
    "KITTI research car (81°)": 81.4,
}

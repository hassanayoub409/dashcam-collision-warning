"""KITTI: read single files out of the official zips over HTTP, parse labels and calibration.

KITTI's image archives are 12-15 GB, but the server supports HTTP range requests, so `RemoteZip` reads the zip
directory and then only the frames we ask for. Dataset: Geiger, Lenz, Urtasun (2012), CC BY-NC-SA 3.0.
"""
import io
import zipfile
from dataclasses import dataclass

import requests

KITTI_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
OBJECT_IMAGES = KITTI_URL + "data_object_image_2.zip"        # 12 GB, read remotely
OBJECT_LABELS = KITTI_URL + "data_object_label_2.zip"        # 5 MB
OBJECT_CALIB = KITTI_URL + "data_object_calib.zip"           # 26 MB
TRACKING_IMAGES = KITTI_URL + "data_tracking_image_2.zip"    # 15 GB, read remotely
TRACKING_LABELS = KITTI_URL + "data_tracking_label_2.zip"    # 9 MB
TRACKING_CALIB = KITTI_URL + "data_tracking_calib.zip"


class HttpFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests (enough for `zipfile`)."""

    def __init__(self, url, session=None):
        self.url, self.pos = url, 0
        self.session = session or requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=30)
        head.raise_for_status()
        if head.headers.get("Accept-Ranges") != "bytes":
            raise IOError(f"{url} does not support range requests")
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        for attempt in range(4):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
        n = len(r.content)
        buffer[:n] = r.content
        self.pos += n
        return n


class RemoteZip:
    """`zipfile.ZipFile` over HTTP: only the zip directory and the requested members are downloaded."""

    def __init__(self, url):
        self.zip = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 20))

    def names(self):
        return self.zip.namelist()

    def read(self, name):
        return self.zip.read(name)


def download_zip(url):
    """Download a small zip completely into memory."""
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(r.content))


# ---------------------------------------------------------------- labels and calibration
@dataclass
class KittiObject:
    kind: str            # Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc, DontCare
    truncated: float     # 0 (fully visible) ... 1 (leaving the image)
    occluded: int        # 0 visible, 1 partly, 2 largely occluded, 3 unknown
    box: tuple           # (left, top, right, bottom) in pixels
    height_m: float      # 3D object height in metres
    location: tuple      # (x, y, z) in camera coordinates, metres; z = distance along the camera axis
    track_id: int = -1   # tracking dataset only

    @property
    def box_height(self):
        return self.box[3] - self.box[1]


def parse_object_line(line, tracking=False):
    v = line.split()
    frame, track = (int(v[0]), int(v[1])) if tracking else (None, -1)
    if tracking:
        v = v[2:]
    obj = KittiObject(v[0], float(v[1]), int(float(v[2])), tuple(float(t) for t in v[4:8]),
                      float(v[8]), tuple(float(t) for t in v[11:14]), track)
    return frame, obj


def parse_labels(text):
    """Object-detection label file -> list of KittiObject."""
    return [parse_object_line(line)[1] for line in text.splitlines() if line.strip()]


def parse_tracking_labels(text):
    """Tracking label file -> {frame: [KittiObject, ...]}."""
    frames = {}
    for line in text.splitlines():
        if line.strip():
            frame, obj = parse_object_line(line, tracking=True)
            frames.setdefault(frame, []).append(obj)
    return frames


def focal_length_from_calib(text):
    """Horizontal focal length (pixels) of the left colour camera (P2) from a KITTI calibration file."""
    for line in text.splitlines():
        key, _, values = line.partition(":") if ":" in line else line.partition(" ")
        if key.strip() == "P2":
            return float(values.split()[0])
    raise ValueError("No P2 matrix in calibration file")


# ---------------------------------------------------------------- KITTI difficulty levels
DIFFICULTY = {   # min box height (px), max occlusion level, max truncation
    "easy": (40, 0, 0.15),
    "moderate": (25, 1, 0.30),
    "hard": (25, 2, 0.50),
}


def meets_difficulty(obj, level):
    min_h, max_occ, max_trunc = DIFFICULTY[level]
    return obj.box_height >= min_h and obj.occluded <= max_occ and obj.truncated <= max_trunc

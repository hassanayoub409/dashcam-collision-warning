"""Fetch the official YOLOv2 (COCO, 608x608) weights by Joseph Redmon on first use (204 MB, not in the repo)."""
import hashlib
import os

import requests

from .paths import WEIGHTS_PATH

WEIGHTS_SHA256 = "d9945162ed6f54ce1a901e3ec537bdba4d572ecae7873087bd730e5a7942df3f"
WEIGHTS_URLS = [
    "https://data.pjreddie.com/files/yolov2.weights",
    "https://pjreddie.com/media/files/yolov2.weights",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_weights(path=WEIGHTS_PATH, progress=None):
    """Download the weights if missing and check their checksum. progress(fraction) is called while downloading.

    Set the environment variable YOLO_WEIGHTS_URL to use your own mirror first.
    """
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urls = ([os.environ["YOLO_WEIGHTS_URL"]] if os.environ.get("YOLO_WEIGHTS_URL") else []) + WEIGHTS_URLS
    part = path.with_suffix(".part")
    errors = []
    for url in urls:
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total, done = int(r.headers.get("Content-Length", 0)), 0
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if progress and total:
                            progress(done / total)
            if sha256(part) != WEIGHTS_SHA256:
                raise IOError("checksum mismatch")
            part.replace(path)
            return path
        except (requests.RequestException, IOError) as e:
            errors.append(f"{url}: {e}")
            part.unlink(missing_ok=True)
    raise RuntimeError("Could not download the YOLOv2 weights.\n" + "\n".join(errors))


if __name__ == "__main__":
    print(ensure_weights(progress=lambda f: print(f"\r{f:.0%}", end="")))

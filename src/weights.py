"""Fetch the official YOLOv2 (COCO, 608x608) weights by Joseph Redmon on first use (204 MB, not in the repo)."""
import hashlib
import os

import requests

from .paths import CFG_PATH, WEIGHTS_PATH

WEIGHTS_SHA256 = "d9945162ed6f54ce1a901e3ec537bdba4d572ecae7873087bd730e5a7942df3f"
CFG_SHA256 = "9bb5bd2620624613483c8447bc713fe99e0a4af5f8e8d923b81520a162993574"
CFG_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov2.cfg"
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


def ensure_cfg(path=CFG_PATH):
    """The network description is committed to the repo; fetch it again if it went missing."""
    if not path.exists():
        r = requests.get(CFG_URL, timeout=60)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != CFG_SHA256:
            raise RuntimeError(f"Unexpected contents at {CFG_URL}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return path


def ensure_weights(path=WEIGHTS_PATH, progress=None):
    """Download the weights (and the cfg) if missing and check their checksums. progress(fraction) is called
    while downloading.

    Set the environment variable YOLO_WEIGHTS_URL to use your own mirror first.
    """
    ensure_cfg()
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

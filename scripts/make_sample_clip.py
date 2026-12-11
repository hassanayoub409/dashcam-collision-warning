"""Build the app's demo clip from the KITTI tracking benchmark, with LiDAR ground truth for every frame.

Default: sequence 0011, frames 120-265 (14.5 s at 10 fps). We follow a red car that slows down in front of us
(30 m -> 8 m), wait behind it, then it pulls away; parked cars line the right side. The script saves:
  assets/samples/clip/clip.mp4             the frames as a browser-playable video
  assets/samples/clip/clip_candidates.npz  YOLOv2 candidate boxes per frame (tiled), so the demo needs no model run
  assets/samples/clip/clip.json            fps, focal length and the ground truth (distance of every car per frame)

Run from the repo root (a GPU helps; see notebooks/evaluate_on_kitti.ipynb):
    python scripts/make_sample_clip.py
"""
import argparse
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import YoloV2                                                          # noqa: E402
from src.kitti import (TRACKING_CALIB, TRACKING_IMAGES, TRACKING_LABELS, RemoteZip,      # noqa: E402
                       download_zip, focal_length_from_calib, parse_tracking_labels)
from src.paths import CFG_PATH, CLIP_DIR                                                 # noqa: E402
from src.video import even_size, write_mp4                                               # noqa: E402
from src.weights import ensure_weights                                                   # noqa: E402

FPS = 10.0   # KITTI records at 10 Hz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequence", default="0011")
    p.add_argument("--start", type=int, default=120)
    p.add_argument("--end", type=int, default=265)
    p.add_argument("--out", type=Path, default=CLIP_DIR)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    seq, frames = args.sequence, list(range(args.start, args.end + 1))

    print("Downloading labels and calibration...", flush=True)
    labels = parse_tracking_labels(download_zip(TRACKING_LABELS).read(f"training/label_02/{seq}.txt").decode())
    focal = focal_length_from_calib(download_zip(TRACKING_CALIB).read(f"training/calib/{seq}.txt").decode())

    print(f"Reading {len(frames)} frames of sequence {seq}...", flush=True)
    local = threading.local()

    def read(f):
        if not hasattr(local, "zip"):
            local.zip = RemoteZip(TRACKING_IMAGES)
        data = local.zip.read(f"training/image_02/{seq}/{f:06d}.png")
        return even_size(Image.open(io.BytesIO(data)).convert("RGB"))

    with ThreadPoolExecutor(args.workers) as pool:
        images = list(pool.map(read, frames))

    print("Running YOLOv2 (tiled)...", flush=True)
    yolo = YoloV2(CFG_PATH, ensure_weights())
    cands = []
    for b in range(0, len(images), 8):
        cands += yolo.candidates(images[b:b + 8], tiled=True)
        print(f"  {min(b + 8, len(images))}/{len(images)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_mp4(images, FPS, args.out / "clip.mp4", quality=5)
    np.savez_compressed(
        args.out / "clip_candidates.npz",
        counts=np.array([len(c.scores) for c in cands]),
        scores=np.concatenate([c.scores for c in cands]),
        boxes=np.concatenate([c.boxes for c in cands]),
        classes=np.concatenate([c.classes for c in cands]),
    )
    truth = [[{"track": o.track_id, "kind": o.kind, "distance_m": round(o.location[2], 2),
               "lateral_m": round(o.location[0], 2), "box": [round(v, 1) for v in o.box]}
              for o in labels.get(f, []) if o.kind in ("Car", "Van", "Truck", "Pedestrian", "Cyclist")]
             for f in frames]
    meta = {"source": f"KITTI tracking benchmark, training sequence {seq}, frames {frames[0]}-{frames[-1]}",
            "fps": FPS, "focal_px": focal, "size": list(images[0].size), "horizon": 0.46, "camera_height_m": 1.65,
            "frames": frames, "truth": truth}
    (args.out / "clip.json").write_text(json.dumps(meta))
    print(f"Saved the clip to {args.out}")


if __name__ == "__main__":
    main()

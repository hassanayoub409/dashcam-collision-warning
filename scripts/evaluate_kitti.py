"""How well does it work on real roads? Evaluate detection and distance estimation on KITTI.

KITTI's object benchmark has 7,481 labelled frames from a car-mounted camera, with every car and pedestrian's
true distance measured by LiDAR. This script:
  1. reads a random subset of frames straight out of KITTI's 12 GB zip (HTTP range requests, no full download),
  2. runs YOLOv2 on them, once on the whole frame (as in the assignment) and once tiled (see detector.py),
  3. measures detection quality (KITTI-style AP, precision/recall per score threshold, recall by distance),
  4. fits the real-world height used for distance estimation on one half of the frames ("calibration") and
     measures the distance error on the other half ("test"),
  5. saves a few test frames with their ground truth for the app.

Run from the repo root (a GPU makes it ~10x faster; see notebooks/evaluate_on_kitti.ipynb):
    python scripts/evaluate_kitti.py --images 1500
Quick check:  python scripts/evaluate_kitti.py --images 24 --out /tmp/smoke.json --samples-dir /tmp/frames
"""
import argparse
import io
import json
import platform
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import evaluation as ev                                                        # noqa: E402
from src.classes import ROAD_USERS                                                      # noqa: E402
from src.detector import YoloV2, clip_box, finalize                                     # noqa: E402
from src.kitti import (OBJECT_CALIB, OBJECT_IMAGES, OBJECT_LABELS, RemoteZip,           # noqa: E402
                       download_zip, focal_length_from_calib, parse_labels)
from src.paths import CFG_PATH, EVAL_PATH, FRAMES_DIR                                   # noqa: E402
from src.weights import ensure_weights                                                  # noqa: E402

N_TRAINING_FRAMES = 7481
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.025), 3)
RECALL_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]
FIT_CLASSES = {"Car": "car", "Pedestrian": "person"}   # KITTI class -> COCO class used for distance


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=int, default=1500, help="number of KITTI frames to evaluate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=12, help="parallel downloads")
    p.add_argument("--out", type=Path, default=EVAL_PATH)
    p.add_argument("--samples-dir", type=Path, default=FRAMES_DIR)
    p.add_argument("--samples", type=int, default=8, help="test frames to save for the app (0 = none)")
    return p.parse_args()


class FrameFetcher:
    """Parallel reads from the remote zip; every thread keeps its own connection and zip index."""

    def __init__(self, workers):
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(workers)

    def _read(self, frame_id):
        if not hasattr(self.local, "zip"):
            self.local.zip = RemoteZip(OBJECT_IMAGES)
        return frame_id, self.local.zip.read(f"training/image_2/{frame_id}.png")

    def fetch(self, ids):
        return dict(self.pool.map(self._read, ids))


def detect_all(ids, args, keep_images=()):
    """Run YOLOv2 on every frame, as the assignment does (one pass on the whole frame) and tiled.

    Returns ({"full": {id: dets}, "tiled": {id: dets}}, PNG bytes of `keep_images`, seconds per frame per mode)
    where dets lists every road-user detection with score >= 0.05 as (score, class, box).
    """
    yolo = YoloV2(CFG_PATH, ensure_weights())
    fetcher = FrameFetcher(args.workers)
    results, kept = {"full": {}, "tiled": {}}, {}
    seconds, t0 = {"full": 0.0, "tiled": 0.0}, time.time()
    chunk = max(args.batch, 48)
    for start in range(0, len(ids), chunk):
        part = ids[start:start + chunk]
        pngs = fetcher.fetch(part)
        kept.update({i: pngs[i] for i in part if i in keep_images})
        for b in range(0, len(part), args.batch):
            batch_ids = part[b:b + args.batch]
            images = [Image.open(io.BytesIO(pngs[i])).convert("RGB") for i in batch_ids]
            for mode in ("full", "tiled"):
                t = time.time()
                cands = yolo.candidates(images, tiled=mode == "tiled")
                seconds[mode] += time.time() - t
                for i, c in zip(batch_ids, cands):
                    dets = finalize(c, score_threshold=0.05, iou_threshold=0.5, max_boxes=100, keep=ROAD_USERS)
                    results[mode][i] = [(d.score, d.name, clip_box(d.box, c.image_size)) for d in dets]
        print(f"  {min(start + chunk, len(ids))}/{len(ids)} frames  ({time.time() - t0:.0f} s)", flush=True)
    return results, kept, {m: s / len(ids) for m, s in seconds.items()}


def detection_metrics(ids, dets, labels):
    out = {"ap": {}, "curves": {}, "recall_by_distance": {}}
    for category, iou_thr in (("Car", 0.7), ("Car", 0.5), ("Pedestrian", 0.5)):
        key = f"{category}@{iou_thr}"
        out["ap"][key] = {}
        for level in ("easy", "moderate", "hard"):
            pairs, n_gt = [], 0
            for i in ids:
                p, n = ev.match_image(dets[i], labels[i], category, level, iou_thr)
                pairs += p
                n_gt += n
            scores, flags = [s for s, _ in pairs], [f for _, f in pairs]
            out["ap"][key][level] = {"ap": ev.average_precision(scores, flags, n_gt), "objects": n_gt}
            if level == "moderate" and iou_thr == 0.5:
                out["curves"][category] = ev.threshold_curve(scores, flags, n_gt, THRESHOLDS)

    # Recall by true distance, for every reasonably visible object (any size: far objects are the point)
    for category in ("Car", "Pedestrian"):
        cfg = ev.CATEGORIES[category]
        rows = {t: {} for t in RECALL_THRESHOLDS}
        for i in ids:
            for g in labels[i]:
                if g.kind in cfg["gt"] and g.occluded <= 1 and g.truncated <= 0.3:
                    b = ev.distance_bin(g.location[2])
                    for t in RECALL_THRESHOLDS:
                        _, overlap = ev.best_box(g, dets[i], cfg["pred"], t)
                        hit, total = rows[t].get(b, (0, 0))
                        rows[t][b] = (hit + (overlap >= 0.5), total + 1)
        out["recall_by_distance"][category] = {
            str(t): [{"bin": b, "recall": rows[t][b][0] / rows[t][b][1], "objects": rows[t][b][1]}
                     for b in ev.bin_labels() if b in rows[t]] for t in RECALL_THRESHOLDS}
    return out


def distance_metrics(ids, dets, labels, focal, split):
    """Fit the effective real-world height per class on the calibration half, test on the other half."""
    pairs = []   # one row per ground-truth object matched by a detection
    for i in ids:
        for g in labels[i]:
            if g.kind not in FIT_CLASSES or g.location[2] <= 0:
                continue
            best, overlap = ev.best_box(g, dets[i], {FIT_CLASSES[g.kind]}, 0.2)
            if best is None or overlap < 0.5:
                continue
            y1, _, y2, _ = best[2]
            pairs.append({"kind": g.kind, "z": g.location[2], "h": y2 - y1, "f": focal[i], "split": split[i],
                          "clean": g.occluded == 0 and g.truncated <= 0.15, "frame": i})
    fitted, report = {}, {}
    for kind, coco in FIT_CLASSES.items():
        calib = [p for p in pairs if p["kind"] == kind and p["split"] == "calibration" and p["clean"]]
        fitted[coco] = float(np.median([p["h"] * p["z"] / p["f"] for p in calib])) if calib else ROAD_USERS[coco]
        test = [p for p in pairs if p["kind"] == kind and p["split"] == "test"]
        for p in test:
            p["est"] = p["f"] * fitted[coco] / p["h"]
            p["est_prior"] = p["f"] * ROAD_USERS[coco] / p["h"]
        rel = lambda rows, key="est": [(r[key] - r["z"]) / r["z"] for r in rows]
        clean = [p for p in test if p["clean"]]
        report[kind] = {
            "fitted_height_m": fitted[coco], "prior_height_m": ROAD_USERS[coco], "calibration_objects": len(calib),
            "all": ev.summarize_errors(rel(test)), "clean": ev.summarize_errors(rel(clean)),
            "occluded_or_cut": ev.summarize_errors(rel([p for p in test if not p["clean"]])),
            "clean_with_prior": ev.summarize_errors(rel(clean, "est_prior")),
            "signed_median_clean": float(np.median(rel(clean))) if clean else None,
            "by_distance": [{"bin": b, **(ev.summarize_errors(rel([p for p in clean if ev.distance_bin(p["z"]) == b]))
                                          or {"n": 0})} for b in ev.bin_labels()],
        }
    rng = random.Random(0)
    test_rows = [p for p in pairs if p["split"] == "test"]
    scatter = rng.sample(test_rows, min(700, len(test_rows)))
    report["scatter"] = [{"kind": p["kind"], "true_m": round(p["z"], 2), "estimated_m": round(p["est"], 2),
                          "clean": p["clean"]} for p in scatter]
    return report, fitted


def pick_samples(test_ids, labels, n, seed):
    """A varied handful of test frames: a car close ahead, pedestrians, a busy street, open road."""
    rng = random.Random(seed)
    ahead = lambda g, lo, hi: g.kind == "Car" and abs(g.location[0]) < 1.75 and lo <= g.location[2] < hi and g.occluded <= 1
    kinds = [
        lambda gs: any(ahead(g, 4, 15) for g in gs),
        lambda gs: sum(g.kind == "Pedestrian" and g.occluded <= 1 and g.location[2] < 25 for g in gs) >= 2,
        lambda gs: sum(g.kind == "Car" for g in gs) >= 7,
        lambda gs: any(ahead(g, 15, 40) for g in gs),
    ]
    chosen, pool = [], list(test_ids)
    rng.shuffle(pool)
    for round_ in range(n):
        test = kinds[round_ % len(kinds)]
        for i in pool:
            if i not in chosen and test(labels[i]):
                chosen.append(i)
                break
    return chosen


def save_samples(chosen, pngs, labels, focal, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in chosen:
        Image.open(io.BytesIO(pngs[i])).convert("RGB").save(out_dir / f"kitti_{i}.jpg", quality=90)
        meta.append({"file": f"kitti_{i}.jpg", "kitti_frame": i, "focal_px": focal[i], "objects": [
            {"kind": g.kind, "box": [round(v, 1) for v in g.box], "distance_m": round(g.location[2], 2),
             "lateral_m": round(g.location[0], 2), "occluded": g.occluded, "truncated": g.truncated}
            for g in labels[i] if g.kind != "DontCare"]})
    (out_dir / "frames.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved {len(chosen)} sample frames to {out_dir}")


def main():
    args = parse_args()
    import tensorflow as tf

    print("Downloading KITTI labels and calibration...", flush=True)
    label_zip, calib_zip = download_zip(OBJECT_LABELS), download_zip(OBJECT_CALIB)
    rng = random.Random(args.seed)
    ids = sorted(f"{k:06d}" for k in rng.sample(range(N_TRAINING_FRAMES), args.images))
    labels = {i: parse_labels(label_zip.read(f"training/label_2/{i}.txt").decode()) for i in ids}
    focal = {i: focal_length_from_calib(calib_zip.read(f"training/calib/{i}.txt").decode()) for i in ids}
    order = ids[:]
    rng.shuffle(order)
    split = {i: ("calibration" if k < len(order) // 2 else "test") for k, i in enumerate(order)}

    test_ids = [i for i in ids if split[i] == "test"]
    samples = pick_samples(test_ids, labels, args.samples, args.seed) if args.samples else []

    print(f"Running YOLOv2 on {len(ids)} KITTI frames (whole frame, then tiled)...", flush=True)
    dets, pngs, sec_per_image = detect_all(ids, args, keep_images=set(samples))

    print("Scoring...", flush=True)
    modes = {mode: detection_metrics(ids, dets[mode], labels) for mode in ("full", "tiled")}
    distance, fitted = distance_metrics(ids, dets["tiled"], labels, focal, split)
    best = max(modes["tiled"]["curves"]["Car"], key=lambda r: r["f1"])
    results = {
        "dataset": "KITTI object detection benchmark, training split (labels not used for training YOLOv2)",
        "frames": len(ids), "smoke_test": len(ids) < 200, "seed": args.seed,
        "split": {"calibration": sum(v == "calibration" for v in split.values()),
                  "test": len(test_ids)},
        "default_mode": "tiled",
        "recommended_score_threshold": best["threshold"],
        "fitted_heights_m": fitted,
        "modes": modes,
        "distance": distance,
        "environment": {"tensorflow": tf.__version__, "python": platform.python_version(),
                        "gpu": bool(tf.config.list_physical_devices("GPU")),
                        "seconds_per_image": sec_per_image},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"Saved {args.out}")
    for mode, metrics in modes.items():
        for key, levels in metrics["ap"].items():
            print(f"  [{mode:5s}] AP {key:16s} " + "  ".join(f"{lv} {v['ap']:.1%}" for lv, v in levels.items()))
    for kind in FIT_CLASSES:
        d = distance[kind]
        if d["clean"]:
            print(f"  {kind}: fitted height {d['fitted_height_m']:.2f} m, median distance error "
                  f"{d['clean']['median']:.1%} (clearly visible), {d['all']['median']:.1%} (all)")
    print(f"  Recommended score threshold (best F1 for cars): {best['threshold']}")
    if samples:
        save_samples(samples, pngs, labels, focal, args.samples_dir)

if __name__ == "__main__":
    main()

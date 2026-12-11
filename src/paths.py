from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"
FRAMES_DIR = SAMPLES_DIR / "frames"
CLIP_DIR = SAMPLES_DIR / "clip"
CFG_PATH = MODELS_DIR / "yolov2.cfg"
WEIGHTS_PATH = MODELS_DIR / "yolov2.weights"
EVAL_PATH = MODELS_DIR / "kitti_eval.json"

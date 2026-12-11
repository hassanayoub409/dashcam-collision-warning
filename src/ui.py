"""Streamlit helpers shared by the app's pages: cached model and data loading, settings, small UI pieces."""
import hashlib
import io
import json

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from .detector import Candidates, YoloV2, candidates
from .geometry import CAMERA_PRESETS, Camera
from .paths import CFG_PATH, CLIP_DIR, EVAL_PATH, FRAMES_DIR, WEIGHTS_PATH
from .pipeline import Thresholds
from .risk import CAUTION, COLORS, DANGER, SAFE, Settings
from .weights import ensure_weights

GREEN, YELLOW, AMBER, RED = "#4F7D32", "#FFD16A", "#F5B52E", "#D9361E"
INK = "#1E1E1E"

CSS = f"""
<style>
.block-container {{padding-top: 3.2rem; max-width: 1280px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.status-card {{border-radius: 14px; padding: 18px 20px; margin-bottom: 12px;}}
.status-card .big {{font-size: 1.55rem; font-weight: 700; line-height: 1.2;}}
.status-card .small {{font-size: 0.95rem; margin-top: 6px; opacity: 0.95;}}
.kpi {{border: 1px solid #E8E2D0; border-radius: 12px; padding: 12px 14px; background: #FFFCF4;}}
.kpi .label {{font-size: 0.8rem; color: #6B6B6B; text-transform: uppercase; letter-spacing: 0.04em;}}
.kpi .value {{font-size: 1.5rem; font-weight: 700; color: {INK};}}
.kpi .note {{font-size: 0.8rem; color: #6B6B6B;}}
.pill {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
        margin-right: 6px;}}
.hero {{background: linear-gradient(90deg, {GREEN} 0%, #3E6427 100%); color: white; border-radius: 16px;
        padding: 22px 26px; margin-bottom: 18px;}}
.hero h1 {{color: white; margin: 0 0 6px 0; font-size: 2.0rem;}}
.hero p {{margin: 0; font-size: 1.05rem; opacity: 0.95;}}
.hero .accent {{color: {YELLOW}; font-weight: 700;}}
</style>
"""

LEVEL_TEXT = {DANGER: ("BRAKE", "Collision risk ahead"), CAUTION: ("CAUTION", "Closing in on the vehicle ahead"),
              SAFE: ("CLEAR", "Nothing dangerous in your path")}


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle_html):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle_html}</p></div>', unsafe_allow_html=True)


def status_card(level, detail):
    big, small = LEVEL_TEXT[level]
    fg = "white" if level == DANGER else INK
    st.markdown(f'<div class="status-card" style="background:{COLORS[level]}; color:{fg}">'
                f'<div class="big">{big}: {small}</div><div class="small">{detail}</div></div>',
                unsafe_allow_html=True)


def kpi(col, label, value, note=""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


def pill(text, color, fg=INK):
    return f'<span class="pill" style="background:{color}; color:{fg}">{text}</span>'


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_detector():
    if not (WEIGHTS_PATH.exists() and CFG_PATH.exists()):
        bar = st.progress(0.0, text="First start: downloading the official YOLOv2 weights (204 MB)...")
        ensure_weights(progress=lambda f: bar.progress(min(f, 1.0), text=f"Downloading YOLOv2 weights: {f:.0%}"))
        bar.empty()
    with st.spinner("Loading YOLOv2 (50 million parameters)..."):
        return YoloV2(CFG_PATH, WEIGHTS_PATH)


def image_key(data: bytes):
    return hashlib.sha1(data).hexdigest()


@st.cache_data(show_spinner=False, max_entries=64)
def get_candidates(data: bytes, tiled: bool) -> Candidates:
    return load_detector().candidates([open_image(data)], tiled=tiled)[0]


@st.cache_data(show_spinner=False, max_entries=16)
def get_raw(data: bytes):
    raw = load_detector().raw([open_image(data)])[0]
    return raw, candidates(raw)


def open_image(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- data files
@st.cache_data(show_spinner=False)
def load_eval():
    return json.loads(EVAL_PATH.read_text()) if EVAL_PATH.exists() else None


@st.cache_data(show_spinner=False)
def load_sample_frames():
    meta_path = FRAMES_DIR / "frames.json"
    if not meta_path.exists():
        return []
    frames = json.loads(meta_path.read_text())
    for f in frames:
        f["bytes"] = (FRAMES_DIR / f["file"]).read_bytes()
    return frames


@st.cache_data(show_spinner=False)
def load_clip():
    if not (CLIP_DIR / "clip.json").exists():
        return None
    from .video import sample_frames, to_jpeg
    meta = json.loads((CLIP_DIR / "clip.json").read_text())
    npz = np.load(CLIP_DIR / "clip_candidates.npz")
    bounds = np.concatenate([[0], np.cumsum(npz["counts"])])
    size = tuple(meta["size"])
    cands = [Candidates(npz["scores"][a:b], npz["boxes"][a:b], npz["classes"][a:b], size)
             for a, b in zip(bounds[:-1], bounds[1:])]
    frames = [to_jpeg(img) for _, img in sample_frames(str(CLIP_DIR / "clip.mp4"), target_fps=meta["fps"],
                                                        max_seconds=1e9, max_width=10_000)]
    n = min(len(frames), len(cands))
    times = [k / meta["fps"] for k in range(n)]
    return {"frames": frames[:n], "cands": cands[:n], "times": times, "meta": meta, "id": "kitti-demo"}


# ---------------------------------------------------------------- settings (widgets live in app.py)
DEFAULTS = {"score": 0.3, "iou": 0.5, "max_boxes": 30, "tiled": True, "speed": 50, "lane_width": 3.5,
            "camera": "Typical dashcam (≈ 110°)", "fov": 110.0, "horizon": 50, "corridor": True,
            "hw_danger": 1.0, "hw_caution": 2.0, "ttc_danger": 2.0, "ttc_caution": 4.0}


def init_state():
    ev = load_eval()
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    if ev and not st.session_state.get("_eval_defaults"):
        st.session_state["score"] = round(float(ev["recommended_score_threshold"]) * 20) / 20   # slider step 0.05
        st.session_state["_eval_defaults"] = True


def thresholds():
    s = st.session_state
    return Thresholds(s["score"], s["iou"], int(s["max_boxes"]))


def risk_settings(camera_height_m=1.3):
    s = st.session_state
    settings = Settings(speed_kmh=s["speed"], lane_half_width_m=s["lane_width"] / 2,
                        headway_danger_s=s["hw_danger"], headway_caution_s=s["hw_caution"],
                        ttc_danger_s=s["ttc_danger"], ttc_caution_s=s["ttc_caution"],
                        camera_height_m=camera_height_m)
    ev = load_eval()
    if ev and not ev.get("smoke_test"):
        settings.heights.update(ev["fitted_heights_m"])
    return settings


def user_camera(width, height):
    s = st.session_state
    return Camera.from_fov(width, height, s["fov"], horizon=s["horizon"] / 100)


def camera_presets():
    return CAMERA_PRESETS

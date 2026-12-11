"""Read dashcam videos frame by frame and write browser-playable MP4s (H.264) with imageio-ffmpeg."""
import io

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def video_info(path):
    reader = imageio.get_reader(path, format="ffmpeg")
    meta = reader.get_meta_data()
    reader.close()
    fps = float(meta.get("fps") or 30.0)
    duration = float(meta.get("duration") or 0.0)
    return fps, duration, tuple(meta.get("size", (0, 0)))


def sample_frames(path, target_fps=5.0, max_seconds=30.0, max_width=1280):
    """Yield (time in seconds, PIL frame) at about `target_fps`, for at most `max_seconds`."""
    fps, _, _ = video_info(path)
    step = max(1, round(fps / target_fps))
    reader = imageio.get_reader(path, format="ffmpeg")
    try:
        for i, frame in enumerate(reader):
            t = i / fps
            if t > max_seconds:
                break
            if i % step == 0:
                img = Image.fromarray(frame)
                if img.width > max_width:
                    img = img.resize((max_width, round(img.height * max_width / img.width)), Image.Resampling.BICUBIC)
                yield t, img
    finally:
        reader.close()


def even_size(image):
    """H.264 needs even width and height: crop one pixel row/column if needed."""
    w, h = image.size
    return image.crop((0, 0, w - w % 2, h - h % 2))


def write_mp4(frames, fps, path, quality=7):
    """Write PIL frames to an MP4 that plays in browsers (H.264, yuv420p). quality: 0 (worst) to 10."""
    writer = imageio.get_writer(path, format="ffmpeg", fps=fps, codec="libx264", quality=quality,
                                macro_block_size=1, pixelformat="yuv420p", ffmpeg_params=["-movflags", "+faststart"])
    try:
        for frame in frames:
            writer.append_data(np.asarray(even_size(frame.convert("RGB"))))
    finally:
        writer.close()


def to_jpeg(image, quality=85):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def from_jpeg(data):
    return Image.open(io.BytesIO(data)).convert("RGB")

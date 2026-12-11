"""Draw warnings on a frame: coloured boxes, distance labels, the lane corridor and a status banner."""
from PIL import Image, ImageDraw, ImageFont

from .risk import COLORS, DANGER, SAFE

BANNER = {DANGER: "BRAKE: collision risk ahead", "caution": "Caution: closing in", SAFE: "Clear"}


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1
        return ImageFont.load_default()


def _rgb(hex_color, alpha=None):
    rgb = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return rgb if alpha is None else rgb + (alpha,)


def label_for(obj, show_ttc=True):
    near = "<" if obj.cut_off else ""
    text = f"{obj.name} {near}{obj.distance_m:.0f} m"
    if show_ttc and obj.ttc_s is not None and obj.ttc_s < 10:
        text += f" | TTC {obj.ttc_s:.1f} s"
    return text


def draw_corridor(image, camera, settings, near=4.0, far=60.0):
    """Shade the strip of road in front of us that counts as 'in my path' (flat road assumed)."""
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    half = settings.lane_half_width_m
    pts = [camera.ground_point(-half, near, settings.camera_height_m),
           camera.ground_point(-half, far, settings.camera_height_m),
           camera.ground_point(half, far, settings.camera_height_m),
           camera.ground_point(half, near, settings.camera_height_m)]
    ImageDraw.Draw(overlay).polygon(pts, fill=_rgb(COLORS[SAFE], 55), outline=_rgb(COLORS[SAFE], 160))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def annotate(image, objects, camera=None, settings=None, level=None, corridor=True, others=()):
    """Return a copy of `image` with every road object drawn in its warning colour.

    others: detections that are not road users (traffic lights, signs...), drawn thin and unlabeled by risk.
    """
    image = image.convert("RGB")
    if corridor and camera is not None and settings is not None:
        image = draw_corridor(image, camera, settings)
    draw = ImageDraw.Draw(image)
    scale = image.width / 1000   # the app shows images about 600-800 px wide: size text for that
    font = _font(max(13, int(22 * scale)))
    thick = max(2, int(3 * scale))

    for det in others:
        y1, x1, y2, x2 = det.box
        draw.rectangle([x1, y1, x2, y2], outline=_rgb("#FFFFFF"), width=max(1, thick - 1))
        draw.text((x1 + 3, y1 + 2), f"{det.name} {det.score:.2f}", fill=_rgb("#FFFFFF"), font=font)

    # far objects first, so the nearest (most important) labels end up on top
    for obj in sorted(objects, key=lambda o: -o.distance_m):
        color = COLORS[obj.level] if obj.in_path else COLORS["outside"]
        y1, x1, y2, x2 = obj.det.box
        width = thick + (2 if obj.in_path and obj.level != SAFE else 0)
        draw.rectangle([x1, y1, x2, y2], outline=_rgb(color), width=width)
        text = label_for(obj)
        tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), text, font=font)
        tw, th = tx1 - tx0, ty1 - ty0
        top = y1 - th - 6 if y1 - th - 6 >= 0 else y1
        draw.rectangle([x1, top, x1 + tw + 8, top + th + 6], fill=_rgb(color))
        draw.text((x1 + 4, top + 3 - ty0), text, fill=_rgb("#1E1E1E"), font=font)

    if level is not None:
        text = BANNER[level]
        big = _font(max(15, int(26 * scale)))
        bx0, by0, bx1, by1 = draw.textbbox((0, 0), text, font=big)
        pad = int(10 * scale) + 4
        draw.rectangle([0, 0, bx1 - bx0 + 2 * pad, by1 - by0 + 2 * pad], fill=_rgb(COLORS[level]))
        draw.text((pad, pad - by0), text, fill=_rgb("#FFFFFF" if level == DANGER else "#1E1E1E"), font=big)
    return image

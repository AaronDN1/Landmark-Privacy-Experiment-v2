"""Draw landmark overlays on face images."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from landmark_privacy.muct.landmark_names import landmark_name


def render_landmarks(
    image_path: str,
    landmarks_xy,
    indices: list[int],
    *,
    size: tuple[int, int] = (480, 360),
) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((640, 480))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()

    for idx in indices:
        x, y = landmarks_xy[idx]
        if x == 0 and y == 0:
            continue
        r = 3
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 64, 64), outline=(255, 255, 255))
        label = str(idx)
        draw.text((x + 4, y - 4), label, fill=(255, 220, 0), font=font)

    img.thumbnail(size)
    return img
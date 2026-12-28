"""Programmatic cinematic horror scene generator (Pillow + NumPy, 100% original).

Renders 1.2x oversampled vertical PNGs (1296x2304) so FFmpeg zoompan stays razor-sharp.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_SERIF_BOLD = "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"
FONT_SERIF = "/System/Library/Fonts/Supplemental/Georgia.ttf"
FONT_MONO = "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"
FONT_SANS = "/System/Library/Fonts/HelveticaNeue.ttc"


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


def _base_gradient(w: int, h: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(top[c] * (1.0 - y) + bottom[c] * y, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").convert("RGBA")


def _add_radial_glow(
    img: Image.Image, cx: float, cy: float, radius: float, color: tuple[int, int, int], strength: float = 0.45
) -> Image.Image:
    w, h = img.size
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = np.clip(1.0 - dist / radius, 0.0, 1.0) ** 2.2
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    overlay[:, :, 0] = color[0]
    overlay[:, :, 1] = color[1]
    overlay[:, :, 2] = color[2]
    overlay[:, :, 3] = np.clip(mask * strength * 255.0, 0, 255).astype(np.uint8)
    return Image.alpha_composite(img, Image.fromarray(overlay, mode="RGBA"))


def _add_vignette_and_grain(img: Image.Image, seed: int = 1, grain_amount: float = 5.5, vignette: float = 0.72) -> Image.Image:
    w, h = img.size
    rng = np.random.default_rng(seed)
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)

    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w * 0.5) / (w * 0.55)
    ny = (yy - h * 0.5) / (h * 0.55)
    rad = np.sqrt(nx * nx + ny * ny)
    vig = np.clip(1.0 - vignette * (rad ** 1.9), 0.14, 1.0)[:, :, None]
    grain = rng.normal(0.0, grain_amount, size=(h, w, 1)).astype(np.float32)
    out = np.clip(rgb * vig + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB").convert("RGBA")


def _draw_silhouette(
    layer: Image.Image,
    cx: float,
    top_y: float,
    scale: float,
    fill: tuple[int, int, int, int],
    head_tilt_px: float = 0.0,
    glow_eyes: tuple[int, int, int, int] | None = None,
) -> None:
    d = ImageDraw.Draw(layer)
    hr = 76 * scale
    # Head
    hx = cx + head_tilt_px
    hy = top_y + hr
    d.ellipse([hx - hr * 0.86, hy - hr, hx + hr * 0.86, hy + hr * 0.96], fill=fill)
    # Neck
    d.rectangle([cx - 26 * scale, hy + hr * 0.75, cx + 26 * scale, hy + hr * 1.4], fill=fill)
    # Shoulders & torso
    sy = hy + hr * 1.25
    d.polygon(
        [
            (cx - 175 * scale, sy + 72 * scale),
            (cx - 115 * scale, sy + 8 * scale),
            (cx - 28 * scale, sy - 6 * scale),
            (cx + 28 * scale, sy - 6 * scale),
            (cx + 115 * scale, sy + 8 * scale),
            (cx + 175 * scale, sy + 72 * scale),
            (cx + 150 * scale, sy + 560 * scale),
            (cx - 150 * scale, sy + 560 * scale),
        ],
        fill=fill,
    )
    if glow_eyes is not None:
        ey = hy - hr * 0.08
        for side in (-1, 1):
            ex = hx + side * 26 * scale
            d.ellipse([ex - 8 * scale, ey - 5 * scale, ex + 8 * scale, ey + 5 * scale], fill=glow_eyes)


def _draw_ornate_mirror(
    img: Image.Image, box: tuple[int, int, int, int], tint: tuple[int, int, int] = (28, 42, 60)
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    x0, y0, x1, y1 = box
    frame_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(frame_layer)
    # Outer antique frame shadow
    d.rounded_rectangle([x0 - 28, y0 - 28, x1 + 28, y1 + 28], radius=48, fill=(5, 5, 8, 220))
    # Metallic muted bronze/slate frame bevels
    d.rounded_rectangle([x0 - 22, y0 - 22, x1 + 22, y1 + 22], radius=42, outline=(72, 66, 62, 255), width=22)
    d.rounded_rectangle([x0 - 12, y0 - 12, x1 + 12, y1 + 12], radius=34, outline=(112, 98, 82, 210), width=4)
    # Glass surface
    d.rounded_rectangle([x0, y0, x1, y1], radius=24, fill=(tint[0], tint[1], tint[2], 245))
    # Diagonal cold sheen
    sheen = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sd.polygon(
        [(x0 + 40, y0), (x0 + 210, y0), (x0 + 10, y0 + 700), (x0, y0 + 520)],
        fill=(180, 210, 240, 24),
    )
    sd.polygon(
        [(x1 - 120, y0 + 180), (x1 - 30, y0 + 180), (x0 + 220, y1), (x0 + 120, y1)],
        fill=(150, 185, 220, 14),
    )
    sheen = sheen.filter(ImageFilter.GaussianBlur(10))
    out = Image.alpha_composite(img, frame_layer)
    out = Image.alpha_composite(out, sheen)
    return out, (x0, y0, x1, y1)


def _draw_cracks(img: Image.Image, origin: tuple[int, int], clip_box: tuple[int, int, int, int], seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = clip_box
    ox, oy = origin
    for ray in range(9):
        angle = (ray / 9.0) * 2.0 * math.pi + float(rng.uniform(-0.2, 0.2))
        px, py = float(ox), float(oy)
        steps = int(rng.integers(5, 11))
        for s in range(steps):
            length = float(rng.uniform(45, 110))
            angle += float(rng.uniform(-0.32, 0.32))
            nx = max(x0 + 4, min(x1 - 4, px + math.cos(angle) * length))
            ny = max(y0 + 4, min(y1 - 4, py + math.sin(angle) * length))
            alpha = max(65, 235 - s * 18)
            width = 4 if s < 2 else (3 if s < 5 else 2)
            d.line([(px, py), (nx, ny)], fill=(225, 238, 250, alpha), width=width)
            if s in (2, 4) and rng.random() > 0.35:
                b_ang = angle + float(rng.choice([-0.65, 0.65]))
                bx = max(x0 + 4, min(x1 - 4, nx + math.cos(b_ang) * 85))
                by = max(y0 + 4, min(y1 - 4, ny + math.sin(b_ang) * 85))
                d.line([(nx, ny), (bx, by)], fill=(195, 215, 235, 145), width=2)
            px, py = nx, ny
    layer = layer.filter(ImageFilter.GaussianBlur(0.6))
    return Image.alpha_composite(img, layer)


def _add_label(img: Image.Image, text: str, y: int, size: int = 44, color=(215, 210, 200, 220), font_path: str = FONT_MONO) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = _load_font(font_path, size)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = (img.width - tw) // 2
    d.text((x + 3, y + 3), text, font=font, fill=(0, 0, 0, 180))
    d.text((x, y), text, font=font, fill=color)
    return Image.alpha_composite(img, layer)


def _add_fog_bands(img: Image.Image, color=(120, 145, 175), opacity: float = 0.14, seed: int = 99) -> Image.Image:
    rng = np.random.default_rng(seed)
    w, h = img.size
    fog = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fog)
    for _ in range(7):
        y = int(rng.integers(int(h * 0.48), int(h * 0.94)))
        rx = int(rng.integers(int(w * 0.35), int(w * 0.85)))
        ry = int(rng.integers(60, 160))
        cx = int(rng.integers(0, w))
        a = int(255 * opacity * float(rng.uniform(0.5, 1.0)))
        fd.ellipse([cx - rx, y - ry, cx + rx, y + ry], fill=(color[0], color[1], color[2], a))
    fog = fog.filter(ImageFilter.GaussianBlur(70))
    return Image.alpha_composite(img, fog)


def render_scene(scene_kind: str, out_path: Path, width: int = 1296, height: int = 2304) -> Path:
    """Render one atmospheric horror scene PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if scene_kind == "clock_314":
        img = _base_gradient(width, height, (7, 8, 14), (16, 10, 16))
        img = _add_radial_glow(img, width * 0.5, height * 0.43, width * 0.62, (195, 22, 32), strength=0.38)
        img = _add_radial_glow(img, width * 0.5, height * 0.43, width * 0.25, (255, 65, 55), strength=0.32)
        # Nightstand / dark room silhouette
        d = ImageDraw.Draw(img)
        d.rectangle([0, int(height * 0.54), width, height], fill=(10, 9, 13, 255))
        # Alarm clock body
        cw, ch = 760, 320
        cx0 = (width - cw) // 2
        cy0 = int(height * 0.36)
        d.rounded_rectangle([cx0 - 16, cy0 - 16, cx0 + cw + 16, cy0 + ch + 16], radius=34, fill=(14, 14, 18, 255), outline=(42, 36, 40, 255), width=6)
        d.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=22, fill=(18, 5, 8, 255))
        # Glowing 3:14 digits
        glow_txt = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_txt)
        font_big = _load_font(FONT_MONO, 210)
        text = "03:14"
        bb = gd.textbbox((0, 0), text, font=font_big)
        tx = (width - (bb[2] - bb[0])) // 2
        ty = cy0 + (ch - (bb[3] - bb[1])) // 2 - 22
        gd.text((tx, ty), text, font=font_big, fill=(255, 38, 48, 230))
        img = Image.alpha_composite(img, glow_txt.filter(ImageFilter.GaussianBlur(28)))
        img = Image.alpha_composite(img, glow_txt)
        img = _add_label(img, "RULE #1", int(height * 0.22), size=44, color=(205, 85, 90, 230))
        img = _add_label(img, "NEVER LOOK AT 3:14 AM", int(height * 0.275), size=56, color=(238, 232, 224, 240), font_path=FONT_SERIF_BOLD)
        img = _add_fog_bands(img, (90, 24, 34), opacity=0.14, seed=11)
        img = _add_vignette_and_grain(img, seed=11)

    elif scene_kind == "hallway_mirror":
        img = _base_gradient(width, height, (9, 13, 22), (18, 22, 32))
        img = _add_radial_glow(img, width * 0.5, height * 0.38, width * 0.65, (60, 100, 145), strength=0.35)
        # Perspective hallway lines
        d = ImageDraw.Draw(img)
        vx, vy = width // 2, int(height * 0.44)
        for edge in [(0, 0), (width, 0), (0, height), (width, height)]:
            d.line([(vx, vy), edge], fill=(38, 48, 66, 170), width=4)
        # Wall panel lines
        for frac in (0.14, 0.27):
            lx = int(width * frac)
            rx = int(width * (1.0 - frac))
            d.line([(lx, 0), (lx, height)], fill=(25, 33, 46, 160), width=3)
            d.line([(rx, 0), (rx, height)], fill=(25, 33, 46, 160), width=3)
        # Floor reflection band
        d.polygon([(0, height), (width, height), (vx + 220, int(height * 0.65)), (vx - 220, int(height * 0.65))], fill=(12, 16, 24, 225))
        # Ornate mirror at end of hall
        img, _ = _draw_ornate_mirror(img, (int(width * 0.23), int(height * 0.21), int(width * 0.77), int(height * 0.63)), tint=(24, 36, 52))
        # Faint silhouette inside mirror
        sil = Image.new("RGBA", img.size, (0, 0, 0, 0))
        _draw_silhouette(sil, width * 0.5, height * 0.31, scale=0.88, fill=(8, 12, 20, 215))
        img = Image.alpha_composite(img, sil.filter(ImageFilter.GaussianBlur(2.5)))
        img = _add_fog_bands(img, (85, 115, 150), opacity=0.16, seed=22)
        img = _add_vignette_and_grain(img, seed=22)

    elif scene_kind == "lagging_reflection":
        img = _base_gradient(width, height, (8, 14, 22), (10, 12, 18))
        img = _add_radial_glow(img, width * 0.52, height * 0.38, width * 0.58, (75, 130, 168), strength=0.38)
        img, mbox = _draw_ornate_mirror(img, (int(width * 0.14), int(height * 0.15), int(width * 0.86), int(height * 0.61)), tint=(20, 34, 48))
        # Foreground ghosted profile + lagging delayed reflection shifted & tilted!
        lag = Image.new("RGBA", img.size, (0, 0, 0, 0))
        _draw_silhouette(lag, width * 0.46, height * 0.25, scale=1.22, fill=(10, 14, 22, 235), head_tilt_px=-34)
        img = Image.alpha_composite(img, lag.filter(ImageFilter.GaussianBlur(1.5)))
        echo = Image.new("RGBA", img.size, (0, 0, 0, 0))
        _draw_silhouette(echo, width * 0.56, height * 0.25, scale=1.22, fill=(135, 185, 215, 62), head_tilt_px=28)
        img = Image.alpha_composite(img, echo.filter(ImageFilter.GaussianBlur(6)))
        # Subtle timing callout diagram well above subtitle safe zone
        img = _add_label(img, "DELAY DETECTED: +0.50s", int(height * 0.65), size=42, color=(155, 210, 235, 225))
        d = ImageDraw.Draw(img)
        bx0, bx1, by = int(width * 0.22), int(width * 0.78), int(height * 0.69)
        d.line([(bx0, by), (bx1, by)], fill=(120, 165, 195, 190), width=4)
        d.ellipse([bx0 + 60, by - 14, bx0 + 88, by + 14], fill=(220, 235, 245, 230))
        d.ellipse([bx1 - 120, by - 14, bx1 - 92, by + 14], fill=(235, 65, 70, 235))
        img = _add_fog_bands(img, (80, 130, 160), opacity=0.12, seed=33)
        img = _add_vignette_and_grain(img, seed=33)

    elif scene_kind == "breathing_glass":
        img = _base_gradient(width, height, (6, 10, 16), (12, 16, 24))
        img = _add_radial_glow(img, width * 0.5, height * 0.44, width * 0.52, (95, 145, 175), strength=0.30)
        img, mbox = _draw_ornate_mirror(img, (int(width * 0.12), int(height * 0.16), int(width * 0.88), int(height * 0.70)), tint=(18, 28, 38))
        # Condensation / breath fog circle centered on glass
        breath = Image.new("RGBA", img.size, (0, 0, 0, 0))
        bd = ImageDraw.Draw(breath)
        cx, cy = width // 2, int(height * 0.43)
        bd.ellipse([cx - 290, cy - 330, cx + 290, cy + 330], fill=(210, 228, 240, 88))
        bd.ellipse([cx - 190, cy - 220, cx + 190, cy + 220], fill=(230, 242, 250, 75))
        img = Image.alpha_composite(img, breath.filter(ImageFilter.GaussianBlur(58)))
        # Subtle shadow behind the mist
        sil = Image.new("RGBA", img.size, (0, 0, 0, 0))
        _draw_silhouette(sil, width * 0.5, height * 0.25, scale=1.42, fill=(4, 6, 10, 225), head_tilt_px=12)
        img = Image.alpha_composite(img, sil.filter(ImageFilter.GaussianBlur(9)))
        # Small handprint smudge silhouette / eerie crimson streak
        smudge = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(smudge)
        sd.ellipse([cx - 85, cy + 12, cx + 85, cy + 170], fill=(225, 240, 252, 42))
        for dx, dy in [(-78, -68), (-36, -108), (12, -112), (58, -96), (96, -18)]:
            sd.ellipse([cx + dx - 18, cy + dy - 42, cx + dx + 18, cy + dy + 42], fill=(225, 240, 252, 42))
        img = Image.alpha_composite(img, smudge.filter(ImageFilter.GaussianBlur(6)))
        img = _draw_cracks(img, (cx + 120, cy - 190), mbox, seed=44)
        img = _add_vignette_and_grain(img, seed=44, grain_amount=11.0)

    elif scene_kind == "eyes_open_twist":
        img = _base_gradient(width, height, (12, 4, 8), (4, 3, 6))
        img = _add_radial_glow(img, width * 0.5, height * 0.38, width * 0.58, (185, 16, 28), strength=0.48)
        img, mbox = _draw_ornate_mirror(img, (int(width * 0.11), int(height * 0.14), int(width * 0.89), int(height * 0.70)), tint=(16, 6, 10))
        # Tall eerie shadowed figure leaning right up against the cracked glass (subtle, creepy — no cartoon smile)
        sil = Image.new("RGBA", img.size, (0, 0, 0, 0))
        _draw_silhouette(sil, width * 0.5, height * 0.22, scale=1.68, fill=(5, 2, 4, 248), head_tilt_px=38)
        # Subtle pale hairline eye-slits & eerie crimson halo
        eyel = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ed = ImageDraw.Draw(eyel)
        hx = width * 0.5 + 38
        hy = height * 0.22 + 76 * 1.68 * 0.90
        for dx in (-42, 42):
            ed.ellipse([hx + dx - 19, hy - 6, hx + dx + 19, hy + 6], fill=(235, 45, 50, 235))
        img = Image.alpha_composite(img, eyel.filter(ImageFilter.GaussianBlur(18)))
        core_eyes = Image.new("RGBA", img.size, (0, 0, 0, 0))
        cd = ImageDraw.Draw(core_eyes)
        for dx in (-42, 42):
            cd.ellipse([hx + dx - 10, hy - 3, hx + dx + 10, hy + 3], fill=(252, 242, 235, 245))
        # Subtle hand pressing faintly against inside of glass
        hand = Image.new("RGBA", img.size, (0, 0, 0, 0))
        hd = ImageDraw.Draw(hand)
        px, py = width * 0.5 + 150, height * 0.50
        hd.ellipse([px - 58, py - 68, px + 58, py + 76], fill=(165, 130, 135, 34))
        for fx, fy in ((-58, -110), (-26, -138), (8, -142), (42, -126), (-86, -24)):
            hd.ellipse([px + fx - 14, py + fy - 42, px + fx + 14, py + fy + 42], fill=(165, 130, 135, 34))
        img = Image.alpha_composite(img, sil.filter(ImageFilter.GaussianBlur(3.5)))
        img = Image.alpha_composite(img, core_eyes)
        img = Image.alpha_composite(img, hand.filter(ImageFilter.GaussianBlur(8)))
        img = _draw_cracks(img, (int(width * 0.5 + 20), int(height * 0.35)), mbox, seed=55)
        img = _add_vignette_and_grain(img, seed=55, grain_amount=6.5, vignette=0.82)

    elif scene_kind == "final_dark":
        img = _base_gradient(width, height, (3, 3, 6), (14, 4, 8))
        img = _add_radial_glow(img, width * 0.5, height * 0.45, width * 0.58, (150, 14, 24), strength=0.34)
        img = _add_label(img, "03:14 AM", int(height * 0.29), size=112, color=(235, 36, 48, 235), font_path=FONT_MONO)
        img = _add_label(img, "CHECK YOUR MIRROR.", int(height * 0.40), size=62, color=(240, 236, 228, 245), font_path=FONT_SERIF_BOLD)
        # Faint glowing pair of eyes in bottom shadow
        eyes = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ed = ImageDraw.Draw(eyes)
        for dx in (-58, 58):
            ed.ellipse([width // 2 + dx - 16, int(height * 0.56) - 8, width // 2 + dx + 16, int(height * 0.56) + 8], fill=(248, 232, 225, 220))
        img = Image.alpha_composite(img, eyes.filter(ImageFilter.GaussianBlur(10)))
        img = Image.alpha_composite(img, eyes)
        img = _add_vignette_and_grain(img, seed=66, grain_amount=12.0, vignette=0.82)

    else:
        raise ValueError(f"Unknown scene_kind: {scene_kind}")

    img.convert("RGB").save(str(out_path), format="PNG", optimize=True)
    return out_path

"""Crisp vector neon 'Sleep Pawn' kiosk composited over MLX alley backgrounds.

100% typo-free signage, animated neon glow, cash dispenser, skull warning, and 3-2-1 countdown.
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"


def _font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size, index=index)
    except Exception:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            return ImageFont.load_default()


def _draw_crescent_moon(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, color: tuple[int, int, int, int], bg: tuple[int, int, int, int]) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    ox = int(r * 0.42)
    oy = int(-r * 0.14)
    ir = int(r * 0.86)
    draw.ellipse((cx - ir + ox, cy - ir + oy, cx + ir + ox, cy + ir + oy), fill=bg)


def _draw_skull(draw: ImageDraw.ImageDraw, cx: int, cy: int, s: int, color: tuple[int, int, int, int], dark: tuple[int, int, int, int]) -> None:
    # Crossbones behind skull
    bw = max(6, int(s * 0.14))
    dx = int(s * 0.92)
    dy = int(s * 0.65)
    draw.line((cx - dx, cy - dy + 22, cx + dx, cy + dy + 22), fill=color, width=bw)
    draw.line((cx - dx, cy + dy + 22, cx + dx, cy - dy + 22), fill=color, width=bw)
    for ex, ey in [(-dx, -dy + 22), (dx, dy + 22), (-dx, dy + 22), (dx, -dy + 22)]:
        draw.ellipse((cx + ex - bw, cy + ey - bw, cx + ex + bw, cy + ey + bw), fill=color)
    # Cranium + jaw
    draw.ellipse((cx - int(s * 0.62), cy - int(s * 0.66), cx + int(s * 0.62), cy + int(s * 0.44)), fill=color)
    draw.rounded_rectangle((cx - int(s * 0.36), cy + int(s * 0.14), cx + int(s * 0.36), cy + int(s * 0.64)), radius=14, fill=color)
    # Eye sockets + nose
    er = int(s * 0.19)
    draw.ellipse((cx - int(s * 0.25) - er, cy - int(s * 0.1) - er, cx - int(s * 0.25) + er, cy - int(s * 0.1) + er), fill=dark)
    draw.ellipse((cx + int(s * 0.25) - er, cy - int(s * 0.1) - er, cx + int(s * 0.25) + er, cy - int(s * 0.1) + er), fill=dark)
    draw.polygon([(cx, cy + int(s * 0.08)), (cx - int(s * 0.1), cy + int(s * 0.26)), (cx + int(s * 0.1), cy + int(s * 0.26))], fill=dark)
    # Teeth dividers
    for tx in (-12, 0, 12):
        draw.line((cx + tx, cy + int(s * 0.40), cx + tx, cy + int(s * 0.64)), fill=dark, width=4)


def draw_sleep_kiosk(
    base: Image.Image,
    *,
    mode: str = "idle",
    t: float = 0.0,
    dur: float = 3.0,
    accent: tuple[int, int, int] = (34, 211, 238),
    header_text: str = "1 NIGHT = $2,000",
    cash_eject: bool = False,
    scale: float = 1.0,
    anchor_x: int = 790,
    anchor_y: int = 1090,
    countdown_num: int = 3,
    sub_text: str = "",
) -> None:
    """Composite the glowing Sleep Pawn Kiosk onto RGBA base image."""
    kw = int(430 * scale)
    kh = int(850 * scale)
    pad = int(95 * scale)
    layer = Image.new("RGBA", (kw + pad * 2, kh + pad * 2), (0, 0, 0, 0))
    glow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    d = ImageDraw.Draw(layer)

    x0, y0 = pad, pad
    x1, y1 = pad + kw, pad + kh
    pulse = 0.80 + 0.20 * math.sin(t * 5.2)

    # Outer floor shadow & neon bleed
    gd.rounded_rectangle((x0 - 12, y0 - 12, x1 + 12, y1 + 12), radius=int(42 * scale), outline=(*accent, int(190 * pulse)), width=int(24 * scale))
    gd.ellipse((x0 - 80, y1 - 30, x1 + 80, y1 + 58), fill=(*accent, int(62 * pulse)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(26 * scale)))

    # 3D side bevel for depth
    bevel = int(28 * scale)
    d.polygon([(x1, y0 + 26), (x1 + bevel, y0 + 48), (x1 + bevel, y1 - 14), (x1, y1)], fill=(12, 16, 26, 255), outline=(5, 7, 12, 255))
    # Main body
    d.rounded_rectangle((x0, y0, x1, y1), radius=int(34 * scale), fill=(18, 22, 34, 255), outline=(7, 9, 15, 255), width=max(3, int(6 * scale)))
    # Neon tube trim
    d.rounded_rectangle((x0 + 8, y0 + 8, x1 - 8, y1 - 8), radius=int(28 * scale), outline=(*accent, int(245 * pulse)), width=max(4, int(10 * scale)))

    # Top glowing camera bar
    cam_y = y0 + int(42 * scale)
    d.rounded_rectangle((x0 + int(68 * scale), cam_y, x1 - int(68 * scale), cam_y + int(30 * scale)), radius=int(15 * scale), fill=(228, 240, 250, 255))
    cx = (x0 + x1) // 2
    d.ellipse((cx - int(11 * scale), cam_y + int(4 * scale), cx + int(11 * scale), cam_y + int(26 * scale)), fill=(16, 20, 30, 255))

    # Top LED price sign
    f_hdr = _font(FONT_MONO, max(16, int(30 * scale)), 1)
    hdr_y = y0 + int(106 * scale)
    d.text((cx, hdr_y), header_text, font=f_hdr, fill=(*accent, 255), anchor="mm")

    # Screen bezel
    sx0, sy0 = x0 + int(38 * scale), y0 + int(152 * scale)
    sx1, sy1 = x1 - int(38 * scale), y0 + int(532 * scale)
    scr_bg = (8, 16, 24, 255) if mode != "declined_skull" and mode != "countdown" else (28, 6, 10, 255)
    d.rounded_rectangle((sx0 - 6, sy0 - 6, sx1 + 6, sy1 + 6), radius=int(22 * scale), fill=(6, 8, 14, 255))
    d.rounded_rectangle((sx0, sy0, sx1, sy1), radius=int(18 * scale), fill=scr_bg, outline=(*accent, 195), width=max(2, int(4 * scale)))

    scx, scy = (sx0 + sx1) // 2, (sy0 + sy1) // 2
    # Subtle scanlines
    for ly in range(sy0 + 8, sy1 - 8, max(5, int(9 * scale))):
        d.line((sx0 + 6, ly, sx1 - 6, ly), fill=(255, 255, 255, 10), width=1)

    f_big = _font(FONT_SANS, max(24, int(50 * scale)), 1)
    f_med = _font(FONT_SANS, max(16, int(29 * scale)), 1)
    f_sm = _font(FONT_MONO, max(12, int(21 * scale)), 1)
    f_huge = _font(FONT_SANS, max(60, int(210 * scale)), 1)

    if mode == "idle":
        bob = int(math.sin(t * 2.8) * 6 * scale)
        _draw_crescent_moon(d, scx, scy - int(36 * scale) + bob, int(74 * scale), (*accent, 255), scr_bg)
        d.text((scx, sy0 + int(46 * scale)), "SLEEP PAWN", font=f_med, fill=(*accent, 255), anchor="mm")
        d.text((scx, sy1 - int(66 * scale)), "PRESS TO SELL", font=f_sm, fill=(215, 245, 255, 235), anchor="mm")
        bar_w = int((sx1 - sx0) * 0.68)
        bx0 = scx - bar_w // 2
        by0 = sy1 - int(40 * scale)
        d.rounded_rectangle((bx0, by0, bx0 + bar_w, by0 + int(16 * scale)), radius=8, outline=(*accent, 180), width=2)
        fill_w = int(bar_w * (0.72 + 0.16 * math.sin(t * 2.0)))
        d.rounded_rectangle((bx0 + 3, by0 + 3, bx0 + fill_w - 3, by0 + int(13 * scale)), radius=6, fill=(*accent, 235))

    elif mode == "complete":
        d.text((scx, sy0 + int(52 * scale)), "TRANSACTION", font=f_sm, fill=(170, 255, 215, 255), anchor="mm")
        d.text((scx, sy0 + int(90 * scale)), "COMPLETE", font=f_med, fill=(52, 211, 153, 255), anchor="mm")
        d.text((scx, scy - int(8 * scale)), "-30 NIGHTS", font=f_med, fill=(245, 255, 250, 255), anchor="mm")
        # Crisp green check badge
        br = int(42 * scale)
        d.rounded_rectangle((scx - br, scy + int(44 * scale), scx + br, scy + int(120 * scale)), radius=14, fill=(52, 211, 153, 255))
        d.line((scx - int(22 * scale), scy + int(82 * scale), scx - int(4 * scale), scy + int(100 * scale), scx + int(24 * scale), scy + int(62 * scale)), fill=(8, 22, 16, 255), width=max(4, int(9 * scale)), joint="curve")

    elif mode == "overdraw":
        d.text((scx, sy0 + int(56 * scale)), "AWAKE TIME", font=f_sm, fill=(245, 210, 120, 255), anchor="mm")
        hrs = int(960 + 480 * min(1.0, t / max(0.2, dur)))
        d.text((scx, scy - int(32 * scale)), f"{hrs:,} HRS", font=f_big, fill=(250, 204, 21, 255), anchor="mm")
        _draw_crescent_moon(d, scx, scy + int(52 * scale), int(40 * scale), (250, 204, 21, 255), scr_bg)
        d.text((scx, sy1 - int(40 * scale)), "SLEEP: 2% LEFT", font=f_sm, fill=(255, 165, 100, 255), anchor="mm")

    elif mode == "warning":
        flick = 1.0 if int(t * 9) % 2 == 0 else 0.45
        wc = (245, 158, 11, int(255 * flick))
        d.text((scx, sy0 + int(52 * scale)), "WARNING", font=f_med, fill=wc, anchor="mm")
        d.text((scx, scy - int(38 * scale)), "SLEEP DEBT", font=f_med, fill=(255, 230, 180, 255), anchor="mm")
        d.text((scx, scy + int(6 * scale)), "CRITICAL", font=f_big, fill=(239, 68, 68, 255), anchor="mm")
        # Low battery bar
        bar_w = int((sx1 - sx0) * 0.72)
        bx0 = scx - bar_w // 2
        by0 = sy1 - int(68 * scale)
        d.rounded_rectangle((bx0, by0, bx0 + bar_w, by0 + int(24 * scale)), radius=8, outline=(239, 68, 68, 230), width=3)
        d.rounded_rectangle((bx0 + 4, by0 + 4, bx0 + int(bar_w * 0.08), by0 + int(20 * scale)), radius=5, fill=(239, 68, 68, 255))

    elif mode == "declined_skull":
        flick = 1.0 if math.sin(t * 18.0) > -0.2 else 0.55
        rc = (255, 58, 58, int(255 * flick))
        d.text((scx, sy0 + int(42 * scale)), "DECLINED", font=f_med, fill=rc, anchor="mm")
        _draw_skull(d, scx, scy - int(6 * scale), int(84 * scale), rc, scr_bg)
        d.text((scx, sy1 - int(48 * scale)), sub_text or "NO SLEEP LEFT", font=f_sm, fill=(255, 195, 195, 255), anchor="mm")

    elif mode == "countdown":
        d.text((scx, sy0 + int(44 * scale)), "WAKE UP IN", font=f_sm, fill=(255, 150, 150, 230), anchor="mm")
        d.text((scx, scy + int(12 * scale)), str(countdown_num), font=f_huge, fill=(255, 52, 52, 255), anchor="mm")

    # Keypad shelf
    ky0 = sy1 + int(32 * scale)
    d.polygon(
        [(x0 + int(28 * scale), ky0), (x1 - int(28 * scale), ky0), (x1 - int(18 * scale), ky0 + int(105 * scale)), (x0 + int(18 * scale), ky0 + int(105 * scale))],
        fill=(28, 34, 48, 255), outline=(8, 10, 16, 255), width=2,
    )
    # 3x3 keypad buttons
    for r in range(3):
        for c in range(3):
            bx = x0 + int((72 + c * 48) * scale)
            by = ky0 + int((18 + r * 24) * scale)
            d.rounded_rectangle((bx, by, bx + int(36 * scale), by + int(16 * scale)), radius=4, fill=(65, 76, 98, 255))
    # Big glowing GO/SELL button
    d.rounded_rectangle((x1 - int(134 * scale), ky0 + int(22 * scale), x1 - int(58 * scale), ky0 + int(78 * scale)), radius=8, fill=(*accent, int(235 * pulse)), outline=(10, 12, 18, 255), width=2)

    # Cash dispenser slot
    slot_y = ky0 + int(146 * scale)
    d.rounded_rectangle((x0 + int(56 * scale), slot_y, x1 - int(56 * scale), slot_y + int(52 * scale)), radius=10, fill=(5, 7, 12, 255), outline=(55, 65, 86, 255), width=3)
    d.line((x0 + int(68 * scale), slot_y + int(10 * scale), x1 - int(68 * scale), slot_y + int(10 * scale)), fill=(*accent, 210), width=max(2, int(4 * scale)))

    # Animated cash stack ejecting from slot!
    if cash_eject:
        ext = min(1.0, t / 0.55)
        cw = int(168 * scale)
        ch = int(68 * scale * ext) + 18
        ccx = cx
        for idx in range(3):
            ox = (idx - 1) * int(10 * scale)
            oy = idx * int(14 * scale)
            d.rounded_rectangle((ccx - cw // 2 + ox, slot_y + 18 + oy, ccx + cw // 2 + ox, slot_y + 18 + ch + oy), radius=8, fill=(134, 198, 128, 255), outline=(22, 52, 28, 255), width=3)
            d.rectangle((ccx - int(18 * scale) + ox, slot_y + 18 + oy, ccx + int(18 * scale) + ox, slot_y + 18 + ch + oy), fill=(242, 232, 178, 255))

    # Composite glow + crisp kiosk body
    px = anchor_x - layer.width // 2
    py = anchor_y - layer.height // 2
    base.alpha_composite(glow, dest=(px, py))
    base.alpha_composite(layer, dest=(px, py))

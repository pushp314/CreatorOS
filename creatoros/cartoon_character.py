"""Original 2D thick-inked cartoon stick-figure character ('Mina') & VFX particle engine.

Features:
- Violet hoodie, messy dark-indigo ponytail, round glasses, teal sneakers
- 30 FPS audio-driven lip sync + natural blinking + neon rim lighting
- Progressive exhaustion/transformation stages (0=fresh -> 3=sleepless terror!)
- Dynamic cash stacks, falling banknotes, sleep orbs, blinking shadow eyes!
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

INK = (11, 10, 20, 255)
HOODIE = (124, 58, 237, 255)       # Vibrant violet
HOODIE_DARK = (91, 33, 182, 255)   # Deep fold shade
HOODIE_LIGHT = (167, 139, 250, 255)
HAIR = (27, 24, 51, 255)           # Dark indigo
SHOE = (242, 245, 250, 255)
SHOE_ACCENT = (20, 184, 166, 255)  # Teal sole stripe
BILL_GREEN = (120, 198, 122, 255)
BILL_DARK = (38, 92, 46, 255)
BILL_BAND = (244, 224, 152, 255)


def _draw_bill_stack(draw: ImageDraw.ImageDraw, cx: int, cy: int, w: int = 128, h: int = 38, angle_deg: float = 0.0) -> None:
    """Crisp flat vector cash bundle."""
    # Simple tilted stack via polygon
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def pt(lx: float, ly: float) -> tuple[int, int]:
        return (int(cx + lx * ca - ly * sa), int(cy + lx * sa + ly * ca))

    hw, hh = w / 2, h / 2
    draw.polygon([pt(-hw, -hh), pt(hw, -hh), pt(hw, hh), pt(-hw, hh)], fill=BILL_GREEN, outline=INK, width=4)
    # Top lighter face
    draw.polygon([pt(-hw, -hh), pt(hw, -hh), pt(hw - 6, -hh - 10), pt(-hw + 6, -hh - 10)], fill=(154, 222, 148, 255), outline=INK, width=3)
    # Cream band
    bw = w * 0.16
    draw.polygon([pt(-bw, -hh - 10), pt(bw, -hh - 10), pt(bw, hh), pt(-bw, hh)], fill=BILL_BAND, outline=INK, width=3)


def draw_cash_pile(base: Image.Image, cx: int, base_y: int, count: int = 8) -> None:
    """Growing mountain of crisp cash stacks at Mina's feet."""
    d = ImageDraw.Draw(base)
    layout = [
        (-95, 0, -4), (25, 4, 3), (125, -2, 8),
        (-55, -30, 5), (62, -28, -5), (-12, -56, 2),
        (-138, -22, -11), (105, -38, 12), (22, -62, -4),
    ]
    for i in range(min(count, len(layout))):
        ox, oy, ang = layout[i]
        _draw_bill_stack(d, cx + ox, base_y + oy, w=126, h=34, angle_deg=ang)


def draw_falling_cash(base: Image.Image, t: float, w: int, h: int, seed: int = 99, count: int = 24) -> None:
    """Swirling falling banknotes across the frame."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(40, w - 40, count)
    y0s = rng.uniform(-h * 0.3, h * 0.9, count)
    speeds = rng.uniform(220, 440, count)
    phases = rng.uniform(0, 6.28, count)
    sizes = rng.uniform(0.65, 1.25, count)
    d = ImageDraw.Draw(base)
    for i in range(count):
        y = (y0s[i] + t * speeds[i]) % (h + 220) - 110
        x = xs[i] + math.sin(t * 2.4 + phases[i]) * 52
        ang = t * 85 * (1 if i % 2 == 0 else -1) + phases[i] * 50
        bw = int(96 * sizes[i])
        bh = int(46 * sizes[i] * (0.45 + 0.55 * abs(math.cos(t * 3.1 + phases[i]))))
        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        hw, hh = bw / 2, bh / 2
        pts = [
            (int(x - hw * ca + hh * sa), int(y - hw * sa - hh * ca)),
            (int(x + hw * ca + hh * sa), int(y + hw * sa - hh * ca)),
            (int(x + hw * ca - hh * sa), int(y + hw * sa + hh * ca)),
            (int(x - hw * ca - hh * sa), int(y - hw * sa + hh * ca)),
        ]
        d.polygon(pts, fill=BILL_GREEN, outline=BILL_DARK, width=3)
        d.ellipse((int(x - 10 * sizes[i]), int(y - 10 * sizes[i]), int(x + 10 * sizes[i]), int(y + 10 * sizes[i])), fill=(195, 240, 185, 235))


def draw_sleep_orbs(base: Image.Image, src: tuple[int, int], dst: tuple[int, int], t: float) -> None:
    """Glowing cyan-violet sleep orbs sucked out of Mina's head into the kiosk."""
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    d = ImageDraw.Draw(base)
    for i in range(6):
        u = (t * 0.85 + i / 6.0) % 1.0
        arc = math.sin(u * math.pi) * (-110 + (i % 2) * 35)
        ox = int(src[0] + (dst[0] - src[0]) * u)
        oy = int(src[1] + (dst[1] - src[1]) * u + arc)
        r = int(12 + 12 * math.sin(u * math.pi))
        gd.ellipse((ox - r * 2, oy - r * 2, ox + r * 2, oy + r * 2), fill=(120, 225, 255, int(190 * (1 - 0.35 * u))))
        d.ellipse((ox - r, oy - r, ox + r, oy + r), fill=(235, 250, 255, 245))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=14))
    base.alpha_composite(glow)


def draw_shadow_eyes(base: Image.Image, t: float, intensity: float = 1.0) -> None:
    """Eerie glowing red/white pairs of eyes slowly blinking open in the background fog."""
    spots = [
        (110, 420, 1.0, 0.0), (470, 320, 0.82, 0.5), (305, 510, 0.72, 1.1),
        (560, 560, 0.90, 0.3), (170, 620, 0.65, 1.5), (410, 220, 0.58, 0.8),
    ]
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    d = ImageDraw.Draw(base)
    for x, y, sc, delay in spots:
        op = max(0.0, min(1.0, (t - delay) * 1.4)) * intensity
        if op <= 0.05:
            continue
        blink = 0.15 if (math.sin(t * 2.1 + delay * 5.0) > 0.92) else 1.0
        ew = int(26 * sc)
        eh = max(3, int(13 * sc * blink))
        sep = int(38 * sc)
        col_g = (255, 42, 48, int(175 * op))
        col_c = (255, 232, 220, int(245 * op))
        for ex in (x - sep // 2, x + sep // 2):
            gd.ellipse((ex - ew, y - eh * 2, ex + ew, y + eh * 2), fill=col_g)
            d.ellipse((ex - ew // 2, y - eh // 2, ex + ew // 2, y + eh // 2), fill=col_c)
            d.ellipse((ex - 3, y - 3, ex + 3, y + 3), fill=(255, 40, 40, int(255 * op)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=12))
    base.alpha_composite(glow)


def _draw_thick_arm(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[int, int]],
    *,
    sleeve_color: tuple[int, int, int, int] = HOODIE,
    skin_color: tuple[int, int, int, int] = (247, 243, 255, 255),
    s: float = 1.0,
    detailed_hand: bool = False,
) -> None:
    """Draw smooth rubber-hose inked hoodie sleeve with rounded joints + hand."""
    r_out = int(26 * s)
    r_in = int(19 * s)
    # Outline pass (lines + rounded caps at every joint)
    for i in range(len(pts) - 1):
        draw.line((pts[i], pts[i + 1]), fill=INK, width=r_out * 2)
    for px, py in pts:
        draw.ellipse((px - r_out, py - r_out, px + r_out, py + r_out), fill=INK)
    # Inner fill pass
    for i in range(len(pts) - 1):
        draw.line((pts[i], pts[i + 1]), fill=sleeve_color, width=r_in * 2)
    for px, py in pts:
        draw.ellipse((px - r_in, py - r_in, px + r_in, py + r_in), fill=sleeve_color)

    # Cuff ring
    hx, hy = pts[-1]
    cr = int(20 * s)
    draw.ellipse((hx - cr, hy - cr, hx + cr, hy + cr), fill=HOODIE_DARK, outline=INK, width=max(3, int(5 * s)))
    # Hand
    if detailed_hand:
        hr = int(23 * s)
        # Draw smooth splayed fingers behind palm
        for ang in (-0.82, -0.32, 0.18, 0.68):
            fx = int(hx + math.cos(ang) * 40 * s)
            fy = int(hy + math.sin(ang) * 40 * s)
            draw.line((hx, hy, fx, fy), fill=INK, width=max(6, int(15 * s)))
            draw.ellipse((fx - int(7 * s), fy - int(7 * s), fx + int(7 * s), fy + int(7 * s)), fill=INK)
        for ang in (-0.82, -0.32, 0.18, 0.68):
            fx = int(hx + math.cos(ang) * 40 * s)
            fy = int(hy + math.sin(ang) * 40 * s)
            draw.line((hx, hy, fx, fy), fill=skin_color, width=max(3, int(8 * s)))
            draw.ellipse((fx - int(4 * s), fy - int(4 * s), fx + int(4 * s), fy + int(4 * s)), fill=skin_color)
        draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=skin_color, outline=INK, width=max(3, int(5 * s)))
    else:
        hr = int(21 * s)
        draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=INK)


def draw_mina(
    base: Image.Image,
    *,
    cx: int,
    foot_y: int,
    scale: float = 1.0,
    t: float = 0.0,
    mouth_open: float = 0.0,
    mood: str = "tired_curious",
    pose: str = "holding_mug",
    stage: int = 0,  # 0=fresh, 1=rich/smug, 2=bags/jitter, 3=sleepless terror
    rim_color: tuple[int, int, int] = (34, 211, 238),
    facing: int = 1,  # 1=right, -1=left
) -> tuple[int, int]:
    """Draw expressive 2D cartoon stick-figure Mina. Returns head center (hx, hy)."""
    s = scale
    # Dynamic idle bob + panic jitter
    jitter_x = math.sin(t * 58.0) * (5 if stage == 2 else 11) * s if stage >= 2 else 0
    jitter_y = math.cos(t * 47.0) * (3 if stage == 2 else 7) * s if stage >= 2 else 0
    bob = int(math.sin(t * (3.2 if stage < 2 else 7.5)) * 7 * s)
    if pose == "arms_up_party":
        bob = int(-abs(math.sin(t * 7.0)) * 22 * s)
    lean = 16 * s * facing if pose in ("tap_button", "mash_button", "reach_desperate", "squint_shock") else (-10 * s * facing if pose == "clutch_head" else 0)

    bx = int(cx + jitter_x)
    by = int(foot_y + bob + jitter_y)

    # Soft ground contact shadow
    sh_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh_layer)
    sd.ellipse((cx - int(115 * s), foot_y - int(22 * s), cx + int(115 * s), foot_y + int(22 * s)), fill=(0, 0, 0, 125))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=int(12 * s)))
    base.alpha_composite(sh_layer)

    d = ImageDraw.Draw(base)

    # Skin tint shifts cold/pale-blue as sleep debt climbs!
    if stage <= 1:
        skin = (249, 245, 255, 255)
    elif stage == 2:
        skin = (228, 224, 242, 255)
    else:
        skin = (198, 208, 224, 255)

    # --- Legs & teal-stripe sneakers ---
    hip_y = by - int(255 * s)
    lx_f, rx_f = bx - int(44 * s), bx + int(46 * s)
    d.line((bx - int(32 * s), hip_y, lx_f, foot_y - int(14 * s)), fill=INK, width=max(6, int(18 * s)))
    d.line((bx + int(32 * s), hip_y, rx_f, foot_y - int(14 * s)), fill=INK, width=max(6, int(18 * s)))
    for fx in (lx_f, rx_f):
        sw, sh = int(68 * s), int(34 * s)
        sx0 = fx - int(22 * s) if facing > 0 else fx - int(46 * s)
        d.rounded_rectangle((sx0, foot_y - sh, sx0 + sw, foot_y), radius=int(16 * s), fill=SHOE, outline=INK, width=max(3, int(6 * s)))
        d.rectangle((sx0 + 6, foot_y - int(12 * s), sx0 + sw - 6, foot_y - 4), fill=SHOE_ACCENT)

    # --- Back arm (drawn behind torso) ---
    sh_y = hip_y - int(175 * s)
    tx = int(bx + lean)
    if pose == "arms_up_party":
        _draw_thick_arm(d, [(tx - int(66 * s), sh_y), (tx - int(145 * s), sh_y - int(95 * s)), (tx - int(195 * s), sh_y - int(185 * s))], s=s)
    elif pose == "clutch_head":
        _draw_thick_arm(d, [(tx - int(72 * s), sh_y), (tx - int(165 * s), sh_y - int(65 * s)), (tx - int(135 * s), sh_y - int(185 * s))], skin_color=skin, s=s, detailed_hand=True)
    elif pose == "cool_flex":
        _draw_thick_arm(d, [(tx - int(66 * s), sh_y), (tx - int(132 * s), sh_y + int(75 * s)), (tx - int(82 * s), hip_y - int(32 * s))], s=s)

    # --- Hoodie torso (vibrant violet!) ---
    tw, th = int(162 * s), int(218 * s)
    hood_y = hip_y - th
    d.rounded_rectangle((tx - tw // 2, hood_y, tx + tw // 2, hip_y + int(16 * s)), radius=int(48 * s), fill=HOODIE, outline=INK, width=max(4, int(8 * s)))
    # Ribbed hem + shade side
    d.rounded_rectangle((tx - tw // 2 + int(6 * s), hip_y - int(18 * s), tx + tw // 2 - int(6 * s), hip_y + int(14 * s)), radius=int(18 * s), fill=HOODIE_DARK, outline=INK, width=max(3, int(5 * s)))
    # Kangaroo pocket
    pw, ph = int(96 * s), int(62 * s)
    d.rounded_rectangle((tx - pw // 2, hip_y - int(98 * s), tx + pw // 2, hip_y - int(36 * s)), radius=int(16 * s), fill=HOODIE_DARK, outline=INK, width=max(2, int(4 * s)))
    # Cream hoodie drawstrings
    for dx in (-22, 22):
        ddx = tx + int(dx * s)
        d.line((ddx, hood_y + int(22 * s), ddx + int(math.sin(t * 4 + dx) * 4 * s), hood_y + int(92 * s)), fill=(246, 240, 255, 255), width=max(3, int(8 * s)))
        d.ellipse((ddx - int(6 * s), hood_y + int(88 * s), ddx + int(6 * s), hood_y + int(100 * s)), fill=(246, 240, 255, 255))
    # Subtle neon rim-light highlight along torso edge facing kiosk
    rx_edge = tx + tw // 2 - int(8 * s) if facing > 0 else tx - tw // 2 + int(8 * s)
    d.line((rx_edge, hood_y + int(42 * s), rx_edge, hip_y - int(32 * s)), fill=(*rim_color, 185), width=max(3, int(9 * s)))

    # --- Head + ponytail (bouncing!) ---
    hr = int(124 * s)
    hx = int(tx + lean * 0.45)
    hy = int(hood_y - hr + int(22 * s))

    # Curved organic side ponytail behind head (no harsh diamond!)
    pt_sway = math.sin(t * 4.0) * 10 * s
    pt_side = -facing
    px0, py0 = hx + int(hr * 0.86 * pt_side), hy - int(32 * s)
    d.ellipse((px0 - int(28 * s), py0 - int(30 * s), px0 + int(68 * s) if pt_side > 0 else px0 + int(28 * s), py0 + int(76 * s)), fill=HAIR, outline=INK, width=max(3, int(7 * s)))
    if pt_side < 0:
        d.ellipse((px0 - int(72 * s) + int(pt_sway), py0 - int(18 * s), px0 + int(18 * s), py0 + int(88 * s)), fill=HAIR, outline=INK, width=max(3, int(7 * s)))
        d.ellipse((px0 - int(96 * s) + int(pt_sway * 1.4), py0 + int(30 * s), px0 - int(18 * s) + int(pt_sway), py0 + int(126 * s)), fill=HAIR, outline=INK, width=max(3, int(7 * s)))
        # Inner clean fill to hide overlap seam
        d.ellipse((px0 - int(66 * s) + int(pt_sway), py0 - int(12 * s), px0 + int(12 * s), py0 + int(82 * s)), fill=HAIR)
    else:
        d.ellipse((px0 - int(18 * s), py0 - int(18 * s), px0 + int(72 * s) + int(pt_sway), py0 + int(88 * s)), fill=HAIR, outline=INK, width=max(3, int(7 * s)))
        d.ellipse((px0 + int(18 * s) + int(pt_sway), py0 + int(30 * s), px0 + int(96 * s) + int(pt_sway * 1.4), py0 + int(126 * s)), fill=HAIR, outline=INK, width=max(3, int(7 * s)))
        d.ellipse((px0 - int(12 * s), py0 - int(12 * s), px0 + int(66 * s) + int(pt_sway), py0 + int(82 * s)), fill=HAIR)
    # Scrunchie tie (bright lavender accent)
    d.ellipse((px0 - int(20 * s), py0 - int(24 * s), px0 + int(20 * s), py0 + int(16 * s)), fill=HOODIE_LIGHT, outline=INK, width=max(2, int(5 * s)))

    # Round head + crisp neon rim glow
    d.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=skin, outline=INK, width=max(5, int(9 * s)))
    # Colored rim arc on kiosk-facing side
    if facing > 0:
        d.arc((hx - hr + 6, hy - hr + 6, hx + hr - 6, hy + hr - 6), start=-58, end=52, fill=(*rim_color, 210), width=max(3, int(9 * s)))
    else:
        d.arc((hx - hr + 6, hy - hr + 6, hx + hr - 6, hy + hr - 6), start=128, end=238, fill=(*rim_color, 210), width=max(3, int(9 * s)))

    # Smooth rounded hair dome + soft bangs (bigger, cuter cartoon hair!)
    friz = int(10 * s) if stage >= 3 else 0
    d.pieslice((hx - hr - int(4 * s), hy - hr - int(12 * s), hx + hr + int(4 * s), hy + int(22 * s)), start=178, end=362, fill=HAIR, outline=INK, width=max(3, int(7 * s)))
    # Cover straight lower pieslice outline seam so hair flows smoothly into curved bangs
    d.rectangle((hx - hr + int(10 * s), hy - int(48 * s), hx + hr - int(10 * s), hy - int(10 * s)), fill=HAIR)
    # Smooth fringe curves across top forehead
    for i, (sx, sy, rw) in enumerate([(-68, -26, 36), (-22, -14, 34), (24, -22, 34), (66, -32, 32)]):
        d.ellipse((hx + int((sx - rw) * s), hy + int((sy - 40) * s), hx + int((sx + rw + (i % 2) * friz) * s), hy + int((sy + 8) * s)), fill=HAIR)
    # Cute glossy hair highlight arc
    d.arc((hx - int(66 * s), hy - int(102 * s), hx + int(28 * s), hy - int(58 * s)), start=195, end=315, fill=(92, 86, 148, 215), width=max(3, int(7 * s)))

    # --- Expressive Eyes, Bags, Glasses ---
    blink_closed = (mood not in ("bloodshot_panic", "terror_hallucination", "countdown_horror", "sunglasses_smug", "rich_manic")) and ((t % 3.6) > 3.46)
    eye_dx = int(42 * s)
    eye_shift = int(20 * s * facing)
    ex_l = hx - eye_dx + eye_shift
    ex_r = hx + eye_dx + eye_shift
    ey = hy + int(6 * s)

    # Exhaustion purple dark eye bags (stage 2 & 3!)
    if stage >= 2:
        bag_col = (108, 66, 134, 215) if stage == 2 else (68, 42, 86, 235)
        for ex in (ex_l, ex_r):
            d.arc((ex - int(32 * s), ey + int(8 * s), ex + int(32 * s), ey + int(48 * s)), start=10, end=170, fill=bag_col, width=max(4, int(10 * s)))
            if stage == 3:
                d.arc((ex - int(26 * s), ey + int(22 * s), ex + int(26 * s), ey + int(56 * s)), start=20, end=160, fill=(44, 30, 56, 200), width=max(3, int(6 * s)))

    if mood in ("sunglasses_smug", "rich_manic"):
        # Cool gold-rimmed dark shades!
        for ex in (ex_l, ex_r):
            d.rounded_rectangle((ex - int(38 * s), ey - int(28 * s), ex + int(38 * s), ey + int(28 * s)), radius=int(14 * s), fill=(16, 18, 28, 255), outline=(250, 204, 21, 255), width=max(3, int(7 * s)))
            d.line((ex - int(22 * s), ey - int(14 * s), ex - int(2 * s), ey + int(10 * s)), fill=(255, 255, 255, 195), width=max(2, int(6 * s)))
        d.line((ex_l + int(36 * s), ey - int(8 * s), ex_r - int(36 * s), ey - int(8 * s)), fill=(250, 204, 21, 255), width=max(3, int(7 * s)))
    else:
        for idx, ex in enumerate((ex_l, ex_r)):
            if blink_closed:
                d.line((ex - int(22 * s), ey, ex + int(22 * s), ey), fill=INK, width=max(4, int(8 * s)))
            else:
                er = int((28 if stage < 3 else 33) * s)
                ey_h = int((26 if mood != "tired_curious" else 20) * s) if stage < 3 else int(35 * s)
                d.ellipse((ex - er, ey - ey_h, ex + er, ey + ey_h), fill=(255, 255, 255, 255), outline=INK, width=max(3, int(6 * s)))
                # Bloodshot red veins in stage 3!
                if stage == 3:
                    d.line((ex - er + 5, ey - 8, ex - 10, ey - 2), fill=(220, 42, 48, 240), width=max(2, int(4 * s)))
                    d.line((ex + er - 5, ey + 6, ex + 10, ey + 2), fill=(220, 42, 48, 240), width=max(2, int(4 * s)))
                    d.line((ex + 6, ey - ey_h + 6, ex + 4, ey - 10), fill=(220, 42, 48, 235), width=max(2, int(3 * s)))
                pr = int((13 if stage < 3 else 6) * s)
                px_off = int(6 * s * facing)
                d.ellipse((ex - pr + px_off, ey - pr, ex + pr + px_off, ey + pr), fill=INK)
                if mood == "sparkle_joy":
                    d.ellipse((ex - int(14 * s), ey - int(18 * s), ex - int(2 * s), ey - int(6 * s)), fill=(255, 255, 255, 255))
                    d.ellipse((ex + int(6 * s), ey + int(4 * s), ex + int(14 * s), ey + int(12 * s)), fill=(255, 255, 255, 255))
                else:
                    d.ellipse((ex - int(5 * s) + px_off, ey - int(12 * s), ex + int(4 * s) + px_off, ey - int(3 * s)), fill=(255, 255, 255, 255))

        # Round glasses frames (crooked & cracked at stage >= 2!)
        tilt = int(12 * s) if stage >= 2 else 0
        for i, ex in enumerate((ex_l, ex_r)):
            gr = int(38 * s)
            gy = ey + (tilt if i == 1 else -tilt // 2)
            d.ellipse((ex - gr, gy - gr, ex + gr, gy + gr), outline=INK, width=max(3, int(6 * s)))
            if stage >= 3 and i == 1:
                # Cracked lens diagonal
                d.line((ex - int(18 * s), gy - int(28 * s), ex + int(12 * s), gy + int(6 * s), ex - int(4 * s), gy + int(30 * s)), fill=(220, 240, 255, 220), width=max(2, int(4 * s)))
        d.line((ex_l + int(36 * s), ey - tilt // 2, ex_r - int(36 * s), ey + tilt), fill=INK, width=max(3, int(6 * s)))

    # Expressive eyebrows
    brow_y = ey - int(48 * s)
    if mood in ("bloodshot_panic", "terror_hallucination", "countdown_horror"):
        d.line((ex_l - int(28 * s), brow_y + int(10 * s), ex_l + int(22 * s), brow_y - int(14 * s)), fill=INK, width=max(4, int(9 * s)))
        d.line((ex_r - int(22 * s), brow_y - int(14 * s), ex_r + int(28 * s), brow_y + int(10 * s)), fill=INK, width=max(4, int(9 * s)))
    elif mood in ("smug_bold", "jittery_bags"):
        d.line((ex_l - int(22 * s), brow_y, ex_l + int(22 * s), brow_y + int(10 * s)), fill=INK, width=max(3, int(8 * s)))
        d.line((ex_r - int(22 * s), brow_y + int(10 * s), ex_r + int(22 * s), brow_y), fill=INK, width=max(3, int(8 * s)))
    elif mood in ("curious", "sparkle_joy"):
        d.line((ex_l - int(20 * s), brow_y - int(8 * s), ex_l + int(20 * s), brow_y - int(14 * s)), fill=INK, width=max(3, int(8 * s)))
        d.line((ex_r - int(20 * s), brow_y - int(14 * s), ex_r + int(20 * s), brow_y - int(8 * s)), fill=INK, width=max(3, int(8 * s)))

    # Blush cheeks on sparkle_joy
    if mood == "sparkle_joy":
        for bx_c in (ex_l - int(22 * s), ex_r + int(22 * s)):
            d.ellipse((bx_c - int(16 * s), ey + int(32 * s), bx_c + int(16 * s), ey + int(50 * s)), fill=(255, 145, 178, 170))

    # --- Audio-driven Lip-Sync Mouth ---
    mx = hx + eye_shift
    my = hy + int(68 * s)
    op = max(0.0, min(1.0, mouth_open))
    if mood in ("sparkle_joy", "sunglasses_smug", "rich_manic"):
        mh = int((26 + 22 * op) * s)
        mw = int(38 * s)
        box = (mx - mw, my - mh, mx + mw, my + mh)
        d.pieslice(box, start=0, end=180, fill=(68, 16, 30, 255), outline=INK, width=max(3, int(6 * s)))
        # Clean white upper tooth band right below center line of pieslice
        d.rectangle((mx - mw + int(8 * s), my + int(2 * s), mx + mw - int(8 * s), my + int(12 * s)), fill=(255, 255, 255, 255))
        d.line((mx - mw, my, mx + mw, my), fill=INK, width=max(3, int(6 * s)))
    elif mood in ("bloodshot_panic", "terror_hallucination", "countdown_horror"):
        mh = int((24 + 26 * op) * s)
        mw = int(34 * s)
        d.ellipse((mx - mw, my - mh // 2, mx + mw, my + mh), fill=(48, 12, 22, 255), outline=INK, width=max(3, int(7 * s)))
        d.line((mx - int(22 * s), my - int(2 * s), mx + int(22 * s), my - int(2 * s)), fill=(245, 245, 250, 255), width=max(3, int(7 * s)))
    elif op > 0.14:
        mh = int((8 + 22 * op) * s)
        mw = int((16 + 14 * op) * s)
        d.ellipse((mx - mw, my - mh // 2, mx + mw, my + mh), fill=(52, 14, 24, 255), outline=INK, width=max(3, int(6 * s)))
    else:
        if mood == "smug_bold":
            d.arc((mx - int(26 * s), my - int(16 * s), mx + int(26 * s), my + int(14 * s)), start=10, end=150, fill=INK, width=max(3, int(7 * s)))
        else:
            d.line((mx - int(20 * s), my + int(4 * s), mx + int(20 * s), my), fill=INK, width=max(3, int(7 * s)))

    # Flying sweat drops on panic stages!
    if stage >= 2:
        sw_pts = [(hx - int(96 * s), hy - int(48 * s)), (hx + int(102 * s), hy - int(32 * s)), (hx - int(108 * s), hy + int(22 * s))]
        for i, (sx, sy) in enumerate(sw_pts[: (1 if stage == 2 else 3)]):
            dy = int((t * 95 + i * 28) % 52) * s
            d.polygon([(sx, sy + dy - int(18 * s)), (sx - int(10 * s), sy + dy + int(8 * s)), (sx + int(10 * s), sy + dy + int(8 * s))], fill=(140, 225, 255, 235), outline=INK, width=2)
            d.ellipse((sx - int(10 * s), sy + dy, sx + int(10 * s), sy + dy + int(18 * s)), fill=(140, 225, 255, 235))

    # --- Front Arm & Prop ---
    if pose == "holding_mug":
        hp = (tx + int(105 * s * facing), sh_y + int(76 * s))
        _draw_thick_arm(d, [(tx + int(56 * s * facing), sh_y + int(12 * s)), (tx + int(92 * s * facing), sh_y + int(95 * s)), hp], s=s)
        # Cute coffee mug + rising steam
        mx0, my0 = hp[0] - int(10 * s), hp[1] - int(36 * s)
        d.rounded_rectangle((mx0, my0, mx0 + int(44 * s), my0 + int(48 * s)), radius=8, fill=(242, 232, 250, 255), outline=INK, width=4)
        for st_i in range(2):
            sx_s = mx0 + int((14 + st_i * 16) * s) + int(math.sin(t * 4 + st_i * 2) * 6 * s)
            d.line((sx_s, my0 - 8, sx_s + int(6 * s), my0 - int(34 * s)), fill=(255, 255, 255, 170), width=4)
    elif pose == "hug_cash":
        hp = (tx + int(88 * s * facing), sh_y + int(78 * s))
        _draw_thick_arm(d, [(tx - int(58 * s), sh_y + int(14 * s)), (tx - int(22 * s), sh_y + int(98 * s)), (tx + int(42 * s), sh_y + int(84 * s))], s=s)
        for stack_i in range(4):
            _draw_bill_stack(d, tx + int(52 * s * facing), sh_y + int((96 - stack_i * 24) * s), w=142 * s, h=30 * s, angle_deg=-3 + stack_i * 2)
        _draw_thick_arm(d, [(tx + int(58 * s * facing), sh_y + int(12 * s)), (tx + int(108 * s * facing), sh_y + int(92 * s)), hp], s=s)
    elif pose in ("tap_button", "mash_button"):
        jab = int(math.sin(t * 28.0) * 18 * s) if pose == "mash_button" else 0
        _draw_thick_arm(d, [(tx + int(62 * s * facing), sh_y + int(12 * s)), (tx + int(170 * s * facing), sh_y + int(34 * s)), (tx + int(255 * s * facing + jab), sh_y + int(12 * s))], skin_color=skin, s=s, detailed_hand=True)
    elif pose == "cool_flex":
        _draw_thick_arm(d, [(tx + int(62 * s * facing), sh_y + int(12 * s)), (tx + int(148 * s * facing), sh_y + int(38 * s)), (tx + int(202 * s * facing), sh_y - int(28 * s))], s=s)
        _draw_bill_stack(d, tx + int(218 * s * facing), sh_y - int(48 * s), w=116 * s, h=28 * s, angle_deg=-18)
    elif pose == "arms_up_party":
        _draw_thick_arm(d, [(tx + int(66 * s), sh_y), (tx + int(148 * s), sh_y - int(95 * s)), (tx + int(198 * s), sh_y - int(185 * s))], s=s)
    elif pose == "hands_tremble":
        tx_j = int(math.sin(t * 48.0) * 12 * s)
        _draw_thick_arm(d, [(tx - int(58 * s), sh_y + int(12 * s)), (tx - int(128 * s), sh_y + int(85 * s)), (tx - int(108 * s + tx_j), sh_y + int(142 * s))], skin_color=skin, s=s, detailed_hand=True)
        _draw_thick_arm(d, [(tx + int(58 * s), sh_y + int(12 * s)), (tx + int(152 * s), sh_y + int(52 * s)), (tx + int(212 * s - tx_j), sh_y + int(42 * s))], skin_color=skin, s=s, detailed_hand=True)
    elif pose == "reach_desperate":
        _draw_thick_arm(d, [(tx - int(58 * s), sh_y + int(12 * s)), (tx + int(34 * s * facing), sh_y + int(68 * s)), (tx + int(145 * s * facing), sh_y + int(62 * s))], skin_color=skin, s=s, detailed_hand=True)
        _draw_thick_arm(d, [(tx + int(58 * s * facing), sh_y + int(12 * s)), (tx + int(172 * s * facing), sh_y + int(18 * s)), (tx + int(265 * s * facing), sh_y - int(8 * s))], skin_color=skin, s=s, detailed_hand=True)
    elif pose == "clutch_head":
        _draw_thick_arm(d, [(tx + int(72 * s), sh_y), (tx + int(165 * s), sh_y - int(65 * s)), (tx + int(135 * s), sh_y - int(185 * s))], skin_color=skin, s=s, detailed_hand=True)
    elif pose == "squint_shock":
        _draw_thick_arm(d, [(tx + int(62 * s * facing), sh_y + int(12 * s)), (tx + int(112 * s * facing), sh_y + int(85 * s)), (tx + int(154 * s * facing), sh_y + int(56 * s))], s=s)

    return (hx, hy)

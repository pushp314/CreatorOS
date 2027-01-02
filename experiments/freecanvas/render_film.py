"""Project FreeCanvas — 'THE LAST BELL (Aakhiri Ghanti)' Full 10-Shot Film Renderer (`render_film.py`).

100% original Luminous Ukiyo-Noir animated short film (`1080x1920`, `30 FPS`, `h264_videotoolbox`,
BT.709, `-14.6 LUFS`, `<= -1.2 dBTP`, English subtitles).
Also produces a high-contrast `thumbnail.jpg` (`1080x1920`) and 8-tile `sheet_film.jpg`.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from creatoros.config import resolve_ffmpeg
from creatoros.qa import run_qa
from experiments.freecanvas.anime_art import (
    C_AMBER,
    C_CRIMSON,
    C_INK,
    C_JADE,
    C_SILVER,
    add_glow,
    draw_anime_sigil,
    draw_courtyard,
    draw_dev_closeup,
    draw_dev_fullbody,
    draw_ink_tendrils,
    draw_rain_layer,
    draw_rhea_closeup,
    draw_rhea_fullbody,
    draw_speed_lines,
    draw_spirit_bell,
    make_sky_cache,
)
from experiments.motionforge_ii.compositor import get_font

FC_DIR = Path(__file__).resolve().parent
VID_DIR = FC_DIR / "videos"
RES_DIR = FC_DIR / "results"
W, H, FPS = 1080, 1920, 30


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _cinema_sub(img: np.ndarray, speaker: str, text: str, col, f_sub, f_spk) -> None:
    """Crisp, borderless-feel cinematic dark-pill English subtitle (safe zone: y=1565..1700)."""
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    # Wrap cleanly to 2 lines max
    words = text.split()
    lines, cur = [], ""
    for wd in words:
        cand = f"{cur} {wd}".strip()
        if d.textbbox((0, 0), cand, font=f_sub)[2] <= W - 150:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    lines = lines[:2]
    lh = 50
    box_h = 34 + len(lines) * lh + 24
    y0 = 1585 - box_h // 2
    max_tw = max(d.textbbox((0, 0), ln, font=f_sub)[2] for ln in lines)
    x0 = max(56, (W - max_tw) // 2 - 36)
    x1 = min(W - 56, x0 + max_tw + 72)
    # Soft translucent backing
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x1, y0 + box_h), (6, 10, 18), -1)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0.0, img)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    d.rectangle([x0, y0, x0 + 6, y0 + box_h], fill=col)
    d.text((x0 + 22, y0 + 8), speaker.upper(), font=f_spk, fill=col)
    for k, ln in enumerate(lines):
        d.text((x0 + 22, y0 + 36 + k * lh), ln, font=f_sub, fill=(248, 250, 252))
    img[:] = np.asarray(pil, dtype=np.uint8)


def _letterbox(img: np.ndarray, bar_h: int = 128) -> None:
    if bar_h <= 0:
        return
    img[:bar_h, :] = C_INK
    img[H - bar_h :, :] = C_INK


def _vignette_mask(w: int, h: int) -> np.ndarray:
    yy, xx = np.ogrid[0:h, 0:w]
    nx = (xx - w * 0.5) / (w * 0.62)
    ny = (yy - h * 0.48) / (h * 0.62)
    v = 1.0 - np.clip((nx * nx + ny * ny - 0.35) * 0.55, 0.0, 0.52)
    return v[..., None].astype(np.float32)


def _probe_duration(p: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
        capture_output=True, text=True, check=True, timeout=15,
    ).stdout.strip()
    return float(out)


def _build_thumbnail(sky_crim: np.ndarray, out_jpg: Path) -> None:
    """High-contrast vertical theatrical poster thumbnail (`1080x1920`) with clean unobstructed header."""
    fr = sky_crim.copy()
    draw_anime_sigil(fr, W // 2, 820, 400, 0.8, strength=0.85)
    draw_courtyard(fr, ground_y=1490, t_s=2.0, bell_angle_deg=9.0, bell_glow=0.95, danger=0.75, shatter=0.45)
    draw_ink_tendrils(fr, W // 2, 690, 2.4, extend=0.88, count=5)
    draw_rhea_fullbody(fr, 290, 1490, t_s=1.0, pose="raise", facing=1, lantern_glow=1.35, scale=1.22)
    draw_dev_fullbody(fr, 780, 1490, t_s=1.2, pose="guard", facing=-1, umbrella_open=1.0, scale=1.22)
    # Soft top dark fade so poster title pops cleanly with zero shard collisions
    top_fade = np.linspace(0.86, 0.0, 390, dtype=np.float32)[:, None, None]
    fr[:390] = np.clip(fr[:390].astype(np.float32) * (1.0 - top_fade) + np.array([6, 8, 16], dtype=np.float32) * top_fade, 0, 255).astype(np.uint8)
    pil = Image.fromarray(fr)
    d = ImageDraw.Draw(pil)
    f_kicker, f_t1, f_t2 = get_font(32, True), get_font(108, True), get_font(56, True)
    d.text((W // 2, 92), "03:03 AM · ORIGINAL ANIME", font=f_kicker, fill=C_JADE, anchor="mm")
    d.text((W // 2, 186), "AAKHIRI", font=f_t1, fill=(255, 250, 245), anchor="mm")
    d.text((W // 2, 292), "GHANTI", font=f_t1, fill=C_CRIMSON, anchor="mm")
    d.text((W // 2, 1585), "THE LAST BELL", font=f_t2, fill=C_AMBER, anchor="mm")
    d.text((W // 2, 1648), "EPISODE 01 · SHORT FILM", font=get_font(28, True), fill=(215, 232, 242), anchor="mm")
    pil.save(out_jpg, quality=94)


def main() -> None:
    tl = json.loads((FC_DIR / "film_timeline.json").read_text(encoding="utf-8"))
    audio_m4a = Path(tl["master_audio_path"])
    dur = min(float(tl["duration_s"]), _probe_duration(audio_m4a))
    n_frames = int(round(dur * FPS))
    cues = tl["cues"]
    lines = tl["lines"]
    envs = tl["envelopes"]

    t_bell = float(cues["bell_freeze_s"])
    t_land = float(cues["dev_land_s"])
    t_slash = float(cues["slash_s"])
    t_surge = float(cues["surge_s"])
    t_sil = float(cues["cliff_silence_s"])
    t_end = float(cues["title_bell_s"])

    VID_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    sky_calm = make_sky_cache(W, H, tint_crimson=0.0)
    sky_mid = make_sky_cache(W, H, tint_crimson=0.45)
    sky_crim = make_sky_cache(W, H, tint_crimson=0.88)
    vig = _vignette_mask(W, H)

    # Pooled rain arrays (460 drops)
    rng = np.random.default_rng(303)
    rn = 460
    rx = rng.uniform(0, W, rn).astype(np.float32)
    ry = rng.uniform(0, 1520, rn).astype(np.float32)
    rz = rng.uniform(0.55, 1.45, rn).astype(np.float32)

    out_mp4 = VID_DIR / "The_Last_Bell_FreeCanvas.mp4"
    cmd = [
        resolve_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_m4a), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "h264_videotoolbox", "-b:v", "6500k", "-allow_sw", "0",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sheet_idxs = {int(round(ts * FPS)): k for k, ts in enumerate([
        1.95,   # Shot 1: bell freeze hook
        6.4,    # Shot 2: Rhea sprinting
        12.5,   # Shot 3: Rhea close-up (d1)
        17.85,  # Shot 4: Dev landing shockwave
        24.5,   # Shot 5: Two-shot face-off (d2)
        32.02,  # Shot 6: Clash & slash (d3)
        41.0,   # Shot 7: Bell Echo twist (d4)
        52.5,   # Shot 8: Manga split-screen (d5/d6)
        57.8,   # Shot 9: The Surge sideways rain
        63.2,   # Shot 10: Cliffhanger shadow eyes (d7)
    ])}
    tiles = [None] * 10
    f_sub, f_spk = get_font(38, True), get_font(22, True)
    f_title_big, f_title_sm = get_font(96, True), get_font(36, True)
    t0 = time.perf_counter()

    def _active_line(ts: float):
        for ln in lines:
            if ln["start_s"] - 0.08 <= ts <= ln["end_s"] + 0.18:
                return ln
        return None

    try:
        for i in range(n_frames):
            t = i / float(FPS)
            dt = 1.0 / FPS
            r_env = float(envs["rhea"][i]) if i < len(envs["rhea"]) else 0.0
            d_env = float(envs["dev"][i]) if i < len(envs["dev"]) else 0.0
            e_env = float(envs["echo"][i]) if i < len(envs["echo"]) else 0.0
            blink = 1.0 if ((i % 108) in (0, 1, 2, 3)) else 0.0
            shake_x, shake_y = 0, 0
            flash = 0

            # Advance rain state cleanly!
            if t < t_bell:
                rain_state = "pour"
                ry = (ry + 1450.0 * rz * dt) % 1560.0
                rx = (rx - 220.0 * rz * dt) % W
            elif t < t_surge:
                rain_state = "freeze"
            else:
                rain_state = "arrows"
                rx = (rx + 1850.0 * rz * dt) % W
                ry = (ry - 240.0 * rz * dt) % 1560.0

            # --- 10 DISTINCT CINEMATIC SHOTS ---
            if t < 4.5:
                # SHOT 1: HOOK — Extreme bell close-up -> DONGGG! -> 2-frame white impact flash -> rain freezes!
                fr = sky_calm.copy()
                if t >= t_bell and t < t_bell + 0.07:
                    flash = 1
                if t >= t_bell and t < t_bell + 0.45:
                    shake_x = int(math.sin(t * 95) * 18)
                    shake_y = int(math.cos(t * 82) * 14)
                ang = math.sin(t * 14.0) * 16.0 * math.exp(-max(0.0, t - t_bell) * 0.7) if t >= t_bell else math.sin(t * 4.5) * 3.0
                draw_spirit_bell(fr, W // 2 + shake_x, 380 + shake_y, scale=2.15, angle_deg=ang, glow=0.95 if t >= t_bell else 0.3, danger=0.0 if t < t_bell else 0.55, t_s=t)
                if t >= t_bell:
                    rad_ring = 140 + (t - t_bell) * 580
                    cv2.circle(fr, (W // 2, 760), int(rad_ring), C_JADE, 6, cv2.LINE_AA)
                draw_rain_layer(fr, rx, ry, rz, state=rain_state, t_s=t)
                if t < 2.2:
                    pil = Image.fromarray(fr)
                    ImageDraw.Draw(pil).text((W // 2 - 140, 1460), "03:03 AM", font=get_font(62, True), fill=C_JADE)
                    fr = np.asarray(pil, dtype=np.uint8)

            elif t < 10.2:
                # SHOT 2: Wide courtyard tracking pan — Rhea sprints in with flowing crimson scarf + glowing lantern!
                u = (t - 4.5) / 5.7
                fr = sky_calm.copy()
                draw_courtyard(fr, cam_x=u * 260.0, ground_y=1480, t_s=t, bell_angle_deg=math.sin(t * 3.0) * 6.0, bell_glow=0.65)
                rhea_x = -80.0 + min(1.0, u / 0.72) * 440.0
                pose = "run" if u < 0.72 else "crouch"
                draw_rhea_fullbody(fr, rhea_x, 1480, t_s=t, pose=pose, facing=1, lantern_glow=1.15, scale=1.08)
                draw_rain_layer(fr, rx, ry, rz, state="freeze", t_s=t)

            elif t < 16.8:
                # SHOT 3: Rhea expressive close-up speaking Hinglish (`d1`)!
                fr = sky_calm.copy()
                add_glow(fr, 240, 1180, 420, C_JADE, 0.35)
                draw_rhea_closeup(fr, W // 2, 860, scale=1.78, mouth_open=r_env, blink=blink, brow_tilt=-0.35, t_s=t, danger=0.15)
                draw_rain_layer(fr, rx, ry, rz, state="freeze", t_s=t)

            elif t < 21.3:
                # SHOT 4: Dev leaps down from archway in parabolic gravity arc -> ground slam + shockwave!
                fr = sky_mid.copy()
                draw_courtyard(fr, cam_x=160.0, ground_y=1480, t_s=t, bell_angle_deg=math.sin(t * 4.0) * 8.0, bell_glow=0.72, danger=0.35)
                draw_rhea_fullbody(fr, 310, 1480, t_s=t, pose="idle", facing=1, lantern_glow=1.0, scale=1.02)
                if t < t_land:
                    ju = max(0.0, min(1.0, (t - 16.8) / max(0.1, t_land - 16.8)))
                    air_y = 680.0 * (1.0 - ju * ju)
                    draw_dev_fullbody(fr, 760, 1480, t_s=t, air_y=air_y, pose="crouch", facing=-1, umbrella_open=0.35, scale=1.08)
                else:
                    lt = t - t_land
                    if 0.0 <= lt < 0.35:
                        shake_y = int(math.sin(lt * 95) * 20 * (1.0 - lt / 0.35))
                        cv2.ellipse(fr, (760, 1482), (int(90 + lt * 820), int(22 + lt * 120)), 0.0, 0, 360, C_AMBER, 5, cv2.LINE_AA)
                    draw_dev_fullbody(fr, 760, 1480, t_s=t, air_y=0.0, pose="crouch" if lt < 0.9 else "idle", facing=-1, umbrella_open=1.0, scale=1.08)
                draw_rain_layer(fr, rx, ry, rz, state="freeze", t_s=t)

            elif t < 29.5:
                # SHOT 5: Two-shot face-off (`d2` Dev warns Rhea!)
                fr = sky_mid.copy()
                draw_courtyard(fr, cam_x=120.0 + math.sin(t * 0.4) * 35.0, ground_y=1480, t_s=t, bell_angle_deg=math.sin(t * 5.0) * 10.0, bell_glow=0.80, danger=0.45)
                draw_rhea_fullbody(fr, 300, 1480, t_s=t, pose="idle", facing=1, lantern_glow=1.1, scale=1.12)
                draw_dev_fullbody(fr, 770, 1480, t_s=t, pose="guard", facing=-1, umbrella_open=1.0, scale=1.14)
                draw_rain_layer(fr, rx, ry, rz, state="freeze", t_s=t)
                if d_env > 0.12:
                    add_glow(fr, 765, 960, 140, C_AMBER, 0.25 * d_env)

            elif t < 37.8:
                # SHOT 6: CLASH — Ink tendrils erupt! Dev slashes with umbrella-blade (`d3`) + 2-frame B&W impact!
                fr = sky_crim.copy()
                lt = t - t_slash
                if 0.0 <= lt < 0.07:
                    flash = 2  # crisp B&W manga impact frame!
                draw_speed_lines(fr, W // 2, 920, t, color=C_CRIMSON if lt > 0 else C_SILVER, count=36, alpha=0.52)
                draw_courtyard(fr, cam_x=200.0, ground_y=1480, t_s=t, bell_angle_deg=math.sin(t * 14.0) * 18.0, bell_glow=1.0, danger=0.85)
                ext = min(1.0, max(0.0, (t - 29.5) / 2.2))
                draw_ink_tendrils(fr, W // 2, 690, t, extend=ext, count=6)
                draw_rhea_fullbody(fr, 250, 1480, t_s=t, pose="crouch", facing=1, lantern_glow=1.25, scale=1.02)
                sl_phase = max(0.0, min(1.0, (lt + 0.15) / 0.55))
                draw_dev_fullbody(fr, 620, 1480, t_s=t, air_y=110.0 * math.sin(sl_phase * math.pi), pose="slash", facing=-1, umbrella_open=1.0, slash_phase=sl_phase, scale=1.18)
                draw_rain_layer(fr, rx, ry, rz, state="freeze", t_s=t)

            elif t < 46.2:
                # SHOT 7: Eerie lantern close-up & Bell Echo speaks in Rhea's brother's voice (`d4`)!
                fr = sky_crim.copy()
                draw_anime_sigil(fr, W // 2, 660, 320, t, strength=0.65)
                draw_ink_tendrils(fr, W // 2, 620, t, extend=0.85, count=5)
                draw_rhea_closeup(fr, W // 2, 940, scale=1.65, mouth_open=0.0, blink=0.0, brow_tilt=0.45, t_s=t, danger=0.72 + 0.25 * e_env)
                # Pulsing crimson voice ring around bell echo!
                if e_env > 0.08:
                    cv2.circle(fr, (W // 2, 620), int(120 + e_env * 220), C_CRIMSON, 4, cv2.LINE_AA)
                draw_rain_layer(fr, rx, ry, rz, state="freeze", t_s=t)

            elif t < t_surge:
                # SHOT 8: Dynamic diagonal MANGA SPLIT-SCREEN (`d5` Rhea + `d6` Dev)!
                fr = np.zeros((H, W, 3), dtype=np.uint8)
                top_bg = sky_mid.copy()
                draw_rhea_closeup(top_bg, 380, 620, scale=1.45, mouth_open=r_env, blink=blink, brow_tilt=0.55, t_s=t, danger=0.60)
                bot_bg = sky_crim.copy()
                draw_speed_lines(bot_bg, 720, 1240, t, color=C_AMBER, count=22, alpha=0.35)
                draw_dev_closeup(bot_bg, 700, 1260, scale=1.48, glow=1.0 + 0.6 * d_env, t_s=t)
                # Diagonal mask split
                yy, xx = np.mgrid[0:H, 0:W]
                split = yy > (930 + (xx - W * 0.5) * 0.22)
                fr[:] = np.where(split[..., None], bot_bg, top_bg)
                cv2.line(fr, (0, int(930 - W * 0.11)), (W, int(930 + W * 0.11)), C_AMBER if d_env > r_env else C_JADE, 14, cv2.LINE_AA)
                cv2.line(fr, (0, int(930 - W * 0.11)), (W, int(930 + W * 0.11)), C_INK, 4, cv2.LINE_AA)

            elif t < t_sil:
                # SHOT 9: THE SURGE — Clocktower shatters, giant rotating sigil, frozen raindrops blast SIDEWAYS!
                fr = sky_crim.copy()
                draw_anime_sigil(fr, W // 2, 720, 440, t * 1.4, strength=0.95)
                draw_speed_lines(fr, W // 2, 820, t, color=C_JADE, count=28, alpha=0.38)
                draw_courtyard(fr, cam_x=90.0 + math.sin(t * 2.0) * 20.0, ground_y=1480, t_s=t, bell_angle_deg=math.sin(t * 10.0) * 14.0, bell_glow=1.0, danger=0.95, shatter=1.0)
                draw_ink_tendrils(fr, W // 2, 680, t, extend=1.0, count=6)
                draw_rhea_fullbody(fr, 340, 1480, t_s=t, pose="raise", facing=1, lantern_glow=1.5, scale=1.08)
                draw_dev_fullbody(fr, 730, 1480, t_s=t, pose="guard", facing=-1, umbrella_open=1.0, scale=1.10)
                draw_rain_layer(fr, rx, ry, rz, state="arrows", t_s=t)

            elif t < t_end:
                # SHOT 10: CLIFFHANGER — Silence -> heartbeat -> crimson shadow EYES slowly open & smile behind Rhea!
                fr = np.full((H, W, 3), (8, 10, 18), dtype=np.uint8)
                # Rising looming shadow behind Rhea
                sh_grow = min(1.0, max(0.0, (t - t_sil) / 2.2))
                cv2.ellipse(fr, (W // 2, 920), (int(260 + sh_grow * 110), int(480 + sh_grow * 120)), 0.0, 0, 360, (4, 5, 10), -1)
                # Glowing crimson eyes slowly slit open & terrifying crescent grin!
                eye_open = min(1.0, max(0.0, (t - (t_sil + 0.45)) / 1.4))
                if eye_open > 0.04:
                    eh = max(2, int(28 * eye_open))
                    for sgn in (-1, 1):
                        ex, ey = W // 2 + sgn * 118, 620
                        add_glow(fr, ex, ey, 110, C_CRIMSON, 0.55 * eye_open)
                        cv2.ellipse(fr, (ex, ey), (58, eh), sgn * -14.0, 0, 360, C_CRIMSON, -1, cv2.LINE_AA)
                        cv2.circle(fr, (ex, ey), max(2, min(eh - 1, 12)), (255, 240, 235), -1, cv2.LINE_AA)
                    if eye_open > 0.5:
                        cv2.ellipse(fr, (W // 2, 745), (155, int(68 * (eye_open - 0.35))), 0.0, 12, 168, C_CRIMSON, 9, cv2.LINE_AA)
                draw_rhea_closeup(fr, W // 2, 1130, scale=1.22, mouth_open=r_env, blink=0.0, brow_tilt=0.65, t_s=t, danger=0.95)
                if d_env > 0.15:
                    draw_speed_lines(fr, W // 2, 960, t, color=C_CRIMSON, count=30, alpha=0.42)

            else:
                # FINAL TITLE CARD: smash-cut black -> glowing centered AAKHIRI GHANTI / THE LAST BELL!
                u = min(1.0, (t - t_end) / 0.65)
                fr = np.full((H, W, 3), (6, 8, 14), dtype=np.uint8)
                draw_anime_sigil(fr, W // 2, 920, 360, t * 0.4, strength=0.45 * u)
                add_glow(fr, W // 2, 920, 320, C_CRIMSON, 0.30 * u)
                pil = Image.fromarray(fr)
                d = ImageDraw.Draw(pil)
                d.text((W // 2, 790), "AAKHIRI", font=f_title_big, fill=(255, 248, 242), anchor="mm")
                d.text((W // 2, 900), "GHANTI", font=f_title_big, fill=C_CRIMSON, anchor="mm")
                d.text((W // 2, 1005), "THE LAST BELL", font=f_title_sm, fill=C_AMBER, anchor="mm")
                d.text((W // 2, 1085), "EPISODE 01 · TO BE CONTINUED", font=get_font(26, True), fill=C_JADE, anchor="mm")
                d.text((W // 2, 1155), "Created autonomously in CreatorOS", font=get_font(22, False), fill=(150, 175, 190), anchor="mm")
                fr = np.asarray(pil, dtype=np.uint8)

            # Cinematic grade, impact flash, letterbox & English subtitles!
            if flash == 1:
                fr = np.clip(fr.astype(np.float32) * 0.35 + 210.0, 0, 255).astype(np.uint8)
            elif flash == 2:
                gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
                bw = np.where(gray > 105, 255, 0).astype(np.uint8)
                fr = np.stack([bw, bw, bw], axis=2)
            else:
                fr = np.clip(fr.astype(np.float32) * vig, 0, 255).astype(np.uint8)

            _letterbox(fr, 118)
            ln = _active_line(t)
            if ln and t < t_end:
                col = C_JADE if ln["speaker"] == "rhea" else (C_AMBER if ln["speaker"] == "dev" else C_CRIMSON)
                _cinema_sub(fr, ln["speaker"], ln["sub_en"], col, f_sub, f_spk)

            if shake_x or shake_y:
                M = np.float32([[1, 0, shake_x], [0, 1, shake_y]])
                fr = cv2.warpAffine(fr, M, (W, H), borderMode=cv2.BORDER_REPLICATE)

            proc.stdin.write(fr.tobytes())
            if i in sheet_idxs:
                tiles[sheet_idxs[i]] = cv2.resize(fr, (320, 569), interpolation=cv2.INTER_AREA)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed: {err[-600:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    ren_s = round(time.perf_counter() - t0, 3)
    sheet_p = RES_DIR / "sheet_film.jpg"
    thumb_p = RES_DIR / "thumbnail.jpg"
    Image.fromarray(np.vstack([np.hstack(tiles[0:5]), np.hstack(tiles[5:10])]), mode="RGB").save(sheet_p, quality=92)
    _build_thumbnail(sky_crim, thumb_p)

    qa = run_qa(out_mp4, min_duration=60.0, max_duration=90.0)
    srt_p = Path(tl["srt_path"])
    srt_rel = str(srt_p.relative_to(Path.cwd())) if srt_p.is_absolute() and str(srt_p).startswith(str(Path.cwd())) else str(srt_p)
    rec = {
        "title": "THE LAST BELL (Aakhiri Ghanti)",
        "video": str(out_mp4.relative_to(Path.cwd())),
        "thumbnail": str(thumb_p.relative_to(Path.cwd())),
        "sheet": str(sheet_p.relative_to(Path.cwd())),
        "srt": srt_rel,
        "sha256": _sha256(out_mp4),
        "file_size_bytes": out_mp4.stat().st_size,
        "duration_s": dur,
        "render_time_s": ren_s,
        "effective_fps": round(n_frames / max(0.01, ren_s), 2),
        "qa": qa,
    }
    (RES_DIR / "film_qa.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[fc-film] DONE dur={dur:.2f}s size={rec['file_size_bytes']/1e6:.2f}MB ren={ren_s:.1f}s fps={rec['effective_fps']} qa={qa['passed']} lufs={qa.get('integrated_lufs')} tp={qa.get('true_peak_dbfs')}", flush=True)


if __name__ == "__main__":
    main()

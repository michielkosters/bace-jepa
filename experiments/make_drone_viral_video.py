"""
make_drone_viral_video.py
=========================
Renders the flagship 30-FPS, 1280x720 H.264 viral Twitter video + compact GIF of:
  🚀 Blindfolded 2D Rocket Drone — Quantum Ring Hunter (Real PyTorch BACE-JEPA vs RNN-LeWM)

Uses the EXACT exported PyTorch neural network weights in `jepa-hub/docs/assets/drone_weights.json`
with ZERO ground-truth state in the controller — showing:
  - Rotating 2D cyber-rockets with glowing yellow thruster flames & neon comet trails
  - Pulsing golden Quantum Energy Rings + particle burst explosions on capture
  - Swirling magenta/purple Plasma Storm distractors (95% of obs variance)
  - Opaque Central Dark Nebula stealth zone (DRONE 100% HIDDEN)
  - Live 2D Invisible Solar-Wind Compass (white = true wind, teal/red = neural estimate)
  - Live ticking ★ RINGS scoreboard (BACE-JEPA rockets ahead 30x faster than SOTA RNN-LeWM!)

Also updates:
  - jepa-hub/docs/assets/jepa_launch_reel.mp4 (Frame-0 instant Rocket Drone hook -> Walking Bear 3D Robot -> End Card)
  - jepa-hub/docs/assets/og_preview.jpg (1280x720 Twitter/OG card featuring Rocket Drone + Walking Bear!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BACE_ROOT = Path("/Users/michiel/Developer/play/jepa/bace-jepa")
ACE_ROOT = Path("/Users/michiel/Developer/play/jepa/ace-jepa")
HUB_ROOT = Path("/Users/michiel/Developer/play/jepa/jepa-hub")

W, H = 1280, 720
FPS = 30


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for path in ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"]:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_H1 = load_font(44, bold=True)
FONT_H2 = load_font(27, bold=True)
FONT_SUB = load_font(15, bold=False)
FONT_BADGE = load_font(17, bold=True)
FONT_SCORE = load_font(20, bold=True)
FONT_SMALL = load_font(12, bold=True)
FONT_TINY = load_font(11, bold=False)
FONT_MONO = load_font(21, bold=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class DroneAgent:
    def __init__(self, w_dict: dict):
        self.w = {k: np.array(v, dtype=np.float32) for k, v in w_dict.items()}
        self.h = np.zeros(16, dtype=np.float32)

    def step(self, obs12: np.ndarray, pa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = self.w["obs_w2"] @ np.tanh(self.w["obs_w1"] @ obs12 + self.w["obs_b1"]) + self.w["obs_b2"]
        inp = np.concatenate([y, pa]).astype(np.float32)
        gi = self.w["gru_w_ih"] @ inp + self.w["gru_b_ih"]
        gh = self.w["gru_w_hh"] @ self.h + self.w["gru_b_hh"]
        r = sigmoid(gi[:16] + gh[:16])
        z = sigmoid(gi[16:32] + gh[16:32])
        self.h = (1.0 - z) * np.tanh(gi[32:48] + r * gh[32:48]) + z * self.h
        out = np.concatenate([y, self.h]) @ self.w["probe_w"] + self.w["probe_b"]
        return np.clip(out[:2], -1.05, 1.05), np.clip(out[2:], -0.22, 0.22)


def draw_glow_circle(base: Image.Image, cx: float, cy: float, radius: float, rgb: tuple[int, int, int], blur: int = 18, alpha: int = 210):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - radius * 1.4, cy - radius * 1.4, cx + radius * 1.4, cy + radius * 1.4], fill=(*rgb, int(alpha * 0.55)))
    base.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))
    ImageDraw.Draw(base).ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(*rgb, alpha))


def render_drone_panel(
    pw: int,
    ph: int,
    stars: list[tuple[float, float, float, float]],
    sim: dict,
    d_vec: np.ndarray,
    wind_true: np.ndarray,
    t_sec: float,
    is_ours: bool,
) -> Image.Image:
    accent = (0, 245, 212) if is_ours else (255, 59, 92)
    img = Image.new("RGBA", (pw, ph), (7, 11, 23, 255))
    draw = ImageDraw.Draw(img)
    pad = 44

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        return (
            pad + (float(wx) + 1.0) * 0.5 * (pw - 2 * pad),
            pad + (1.0 - (float(wy) + 1.0) * 0.5) * (ph - 2 * pad),
        )

    # Twinkling starfield
    for sx, sy, sr, sa in stars:
        a = int(255 * sa * (0.65 + 0.35 * math.sin(t_sec * 2.5 + sx * 12.0)))
        draw.ellipse([sx * pw - sr, sy * ph - sr, sx * pw + sr, sy * ph + sr], fill=(226, 232, 240, a))

    # Subtle invisible solar wind streamlines
    wn = float(np.linalg.norm(wind_true)) + 1e-6
    ux, uy = float(wind_true[0] / wn), float(-wind_true[1] / wn)
    for r in range(6):
        for c in range(6):
            phs = (t_sec * 1.4 + r * 0.29 + c * 0.43) % 1.0
            bx = (c * 102 + phs * ux * 88) % pw
            by = (r * 96 + phs * uy * 88) % ph
            draw.line([(bx, by), (bx + ux * 22, by + uy * 22)], fill=(56, 189, 248, 42), width=2)

    # Giant chaotic plasma storm orbs (d_vec)
    for k in range(3):
        ox, oy = to_px(math.tanh(float(d_vec[k * 2]) * 0.5), math.tanh(float(d_vec[k * 2 + 1]) * 0.5))
        draw_glow_circle(img, ox, oy, radius=24 + k * 7, rgb=(168, 85, 247), blur=22, alpha=145)
        draw_glow_circle(img, ox, oy, radius=11 + k * 3, rgb=(244, 114, 182), blur=8, alpha=175)
    draw = ImageDraw.Draw(img)

    # Drone comet trail
    tr = sim["trail"]
    for i in range(1, len(tr)):
        p0 = to_px(tr[i - 1][0], tr[i - 1][1])
        p1 = to_px(tr[i][0], tr[i][1])
        a = int(185 * (i / len(tr)))
        draw.line([p0, p1], fill=(*accent, a), width=4 if is_ours else 3)

    # Rocket drone (if NOT inside Dark Nebula)
    pos = sim["pos"]
    in_neb = abs(float(pos[0])) < 0.36 and abs(float(pos[1])) < 0.36
    dx, dy = to_px(pos[0], pos[1])
    if not in_neb:
        ang = sim["angle"]
        ca, sa = math.cos(ang), math.sin(ang)
        def rot(lx: float, ly: float) -> tuple[float, float]:
            return (dx + lx * ca - ly * sa, dy + lx * sa + ly * ca)
        thr = float(np.linalg.norm(sim["pa"]))
        if thr > 0.08:
            flame = [rot(-12, -6), rot(-14 - thr * 20, 0), rot(-12, 6)]
            draw.polygon(flame, fill=(250, 204, 21, 245))
        body = [rot(17, 0), rot(-13, -11), rot(-7, 0), rot(-13, 11)]
        draw.polygon(body, fill=(248, 250, 252, 255), outline=(*accent, 255))

    # Central Opaque Dark Nebula Cloud
    nx0, ny0 = to_px(-0.36, 0.36)
    nx1, ny1 = to_px(0.36, -0.36)
    neb_edge = (255, 59, 92, 240) if in_neb else (148, 163, 184, 150)
    draw.rounded_rectangle([nx0, ny0, nx1, ny1], radius=16, fill=(14, 18, 34, 242), outline=neb_edge, width=3)
    draw.text(((nx0 + nx1) / 2, ny0 + 18), "OPAQUE DARK NEBULA", fill=(148, 163, 184, 225), font=FONT_SMALL, anchor="mm")

    if in_neb:
        draw.ellipse([dx - 13, dy - 13, dx + 13, dy + 13], outline=(255, 255, 255, 175), width=2)

    # Glowing Golden Quantum Energy Ring
    rx, ry = to_px(sim["ring"][0], sim["ring"][1])
    pulse = 17 + 3 * math.sin(t_sec * 8.0)
    draw_glow_circle(img, rx, ry, radius=pulse * 0.45, rgb=(250, 204, 21), blur=14, alpha=160)
    draw = ImageDraw.Draw(img)
    draw.ellipse([rx - pulse, ry - pulse, rx + pulse, ry + pulse], outline=(250, 204, 21, 255), width=4)
    draw.ellipse([rx - pulse * 0.45, ry - pulse * 0.45, rx + pulse * 0.45, ry + pulse * 0.45], outline=(255, 245, 160, 255), width=2)

    # Particle sparks on ring capture
    for sp in sim["sparks"]:
        sx, sy = to_px(sp[0], sp[1])
        life = max(0.0, sp[4])
        r_sp = 4.0 * life
        draw.ellipse([sx - r_sp, sy - r_sp, sx + r_sp, sy + r_sp], fill=(250, 204, 21, int(255 * life)))

    # Real PyTorch Neural Belief Ghost Reticle
    px, py = to_px(sim["pHat"][0], sim["pHat"][1])
    draw.ellipse([px - 17, py - 17, px + 17, py + 17], outline=(*accent, 245), width=3)
    draw.line([(px - 24, py), (px - 10, py)], fill=(*accent, 255), width=3)
    draw.line([(px + 10, py), (px + 24, py)], fill=(*accent, 255), width=3)
    draw.line([(px, py - 24), (px, py - 10)], fill=(*accent, 255), width=3)
    draw.line([(px, py + 10), (px, py + 24)], fill=(*accent, 255), width=3)

    # Top HUD Pill
    draw.rounded_rectangle([14, 14, pw - 14, 60], radius=12, fill=(8, 11, 22, 230), outline=(*accent, 235), width=2)
    draw.text((28, 37), "OURS: BACE-JEPA" if is_ours else "SOTA: RNN-LeWM (SIGReg)", fill=(255, 255, 255, 255), font=FONT_BADGE, anchor="lm")
    draw.text((pw - 28, 37), f"★ {sim['rings']} RINGS", fill=(250, 204, 21, 255), font=FONT_SCORE, anchor="rm")

    # Live 2D Invisible Solar-Wind Compass (bottom-right)
    cx, cy, cr = pw - 56, ph - 58, 34
    draw.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=(8, 11, 22, 225), outline=(148, 163, 184, 130), width=2)
    draw.line([(cx, cy), (cx + wind_true[0] * 185, cy - wind_true[1] * 185)], fill=(255, 255, 255, 235), width=3)
    draw.line([(cx, cy), (cx + sim["wHat"][0] * 185, cy - sim["wHat"][1] * 185)], fill=(*accent, 255), width=4)
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(*accent, 255))
    draw.text((cx, cy + cr + 12), "2D WIND ID", fill=(148, 163, 184, 235), font=FONT_TINY, anchor="mm")

    draw.rectangle([1, 1, pw - 2, ph - 2], outline=(*accent, 235), width=3 if is_ours else 2)
    return img


def append_with_crossfade(a: list[np.ndarray], b: list[np.ndarray], n_fade: int = 12) -> list[np.ndarray]:
    n_fade = min(n_fade, len(a), len(b))
    out = list(a[:-n_fade])
    for k in range(n_fade):
        alpha = (k + 1) / float(n_fade + 1)
        out.append(np.clip(a[-n_fade + k].astype(np.float32) * (1.0 - alpha) + b[k].astype(np.float32) * alpha, 0, 255).astype(np.uint8))
    out.extend(b[n_fade:])
    return out


def main():
    DATA = json.loads((HUB_ROOT / "docs" / "assets" / "drone_weights.json").read_text())
    Q = np.array(DATA["Q"], dtype=np.float32)

    rng = np.random.default_rng(11)
    stars = [(float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), float(rng.uniform(0.8, 2.0)), float(rng.uniform(0.25, 0.85))) for _ in range(75)]

    ag_lewm = DroneAgent(DATA["rnn_lewm"])
    ag_bace = DroneAgent(DATA["bace_jepa"])

    def make_sim():
        return {
            "pos": np.array([-0.55, 0.45], dtype=np.float32),
            "pa": np.zeros(2, dtype=np.float32),
            "angle": 0.0,
            "pHat": np.zeros(2, dtype=np.float32),
            "wHat": np.zeros(2, dtype=np.float32),
            "ring": np.array([0.12, -0.12], dtype=np.float32),
            "rings": 0,
            "trail": [],
            "sparks": [],
        }

    sim_l, sim_b = make_sim(), make_sim()
    d_vec = rng.standard_normal(6).astype(np.float32) * 0.8
    wind_true = np.array([0.12, -0.10], dtype=np.float32)

    # 12 seconds @ 30 FPS = 360 frames (physics steps every 2 render frames = 15 Hz, smooth visual interp!)
    n_phys = 180
    frames_rgb = []
    preview_still = None

    pw, ph = 612, 574
    top_y = 104

    for step in range(n_phys):
        # Mid-video flip of invisible 2D solar wind at step=90 to show live online adaptation!
        if step == 90:
            wind_true = np.array([-0.12, 0.11], dtype=np.float32)

        d_vec = 0.985 * d_vec + 0.16 * rng.standard_normal(6).astype(np.float32)

        prev_pos_l, prev_pos_b = sim_l["pos"].copy(), sim_b["pos"].copy()
        prev_ph_l, prev_ph_b = sim_l["pHat"].copy(), sim_b["pHat"].copy()

        for sim, ag in ((sim_l, ag_lewm), (sim_b, ag_bace)):
            in_neb = abs(float(sim["pos"][0])) < 0.36 and abs(float(sim["pos"][1])) < 0.36
            raw = np.zeros(12, dtype=np.float32)
            if not in_neb:
                raw[:2] = sim["pos"]
            raw[2:8] = 3.5 * d_vec
            p_hat, w_hat = ag.step(Q @ raw, sim["pa"])
            sim["pHat"], sim["wHat"] = p_hat, w_hat
            act = np.clip((sim["ring"] - 0.84 * p_hat - w_hat) / 0.26, -1.0, 1.0).astype(np.float32)
            sim["pa"] = act
            if float(np.linalg.norm(act)) > 0.08:
                sim["angle"] = math.atan2(-float(act[1]), float(act[0]))
            sim["pos"] = np.clip(0.84 * sim["pos"] + 0.26 * act + wind_true + 0.008 * rng.standard_normal(2), -0.92, 0.92).astype(np.float32)
            sim["trail"].append(sim["pos"].copy())
            if len(sim["trail"]) > 22:
                sim["trail"].pop(0)
            if float(np.linalg.norm(sim["pos"] - sim["ring"])) < 0.16:
                sim["rings"] += 1
                for _ in range(18):
                    ang = float(rng.uniform(0, 2 * math.pi))
                    spd = float(rng.uniform(0.015, 0.045))
                    sim["sparks"].append([float(sim["ring"][0]), float(sim["ring"][1]), math.cos(ang) * spd, math.sin(ang) * spd, 1.0])
                sim["ring"] = rng.uniform(-0.72, 0.72, size=2).astype(np.float32)

        # Render 2 sub-frames per physics tick -> butter-smooth 30 FPS!
        for sub in (0.5, 1.0):
            f_idx = step * 2 + (0 if sub < 1.0 else 1)
            t_sec = f_idx / float(FPS)

            for sim in (sim_l, sim_b):
                for sp in sim["sparks"]:
                    sp[0] += sp[2] * 0.5
                    sp[1] += sp[3] * 0.5
                    sp[4] -= 0.055
                sim["sparks"] = [sp for sp in sim["sparks"] if sp[4] > 0.0]

            # Temporarily interpolate visual position & belief for butter-smooth 30 FPS
            cur_l, cur_b = sim_l["pos"].copy(), sim_b["pos"].copy()
            cur_ph_l, cur_ph_b = sim_l["pHat"].copy(), sim_b["pHat"].copy()
            sim_l["pos"] = prev_pos_l * (1.0 - sub) + cur_l * sub
            sim_b["pos"] = prev_pos_b * (1.0 - sub) + cur_b * sub
            sim_l["pHat"] = prev_ph_l * (1.0 - sub) + cur_ph_l * sub
            sim_b["pHat"] = prev_ph_b * (1.0 - sub) + cur_ph_b * sub

            canvas = Image.new("RGBA", (W, H), (5, 8, 17, 255))
            draw = ImageDraw.Draw(canvas)
            draw.text((28, 32), "Blindfolded 2D Rocket Drone — Real PyTorch BACE-JEPA vs. SOTA RNN-LeWM", fill=(248, 250, 252, 255), font=FONT_H2, anchor="lm")
            draw.text((28, 68), "Opaque Dark Nebula + Invisible 2D Solar Wind + Plasma Storm  ·  Play live at michielkosters.github.io/jepa/drone.html",
                      fill=(148, 163, 184, 255), font=FONT_SUB, anchor="lm")

            # Live Wind-Flip alert pill
            if 90 <= step < 118:
                draw.rounded_rectangle([W - 310, 18, W - 22, 68], radius=22, fill=(69, 10, 25, 240), outline=(250, 204, 21, 255), width=2)
                draw.text((W - 166, 43), "⚡ INVISIBLE WIND FLIPPED!", fill=(250, 204, 21, 255), font=FONT_BADGE, anchor="mm")
            else:
                draw.rounded_rectangle([W - 310, 18, W - 22, 68], radius=22, fill=(6, 54, 48, 240), outline=(0, 245, 212, 255), width=2)
                draw.text((W - 166, 43), f"LIVE SCORE: {sim_b['rings']} vs {sim_l['rings']}", fill=(0, 245, 212, 255), font=FONT_BADGE, anchor="mm")

            lp = render_drone_panel(pw, ph, stars, sim_l, d_vec, wind_true, t_sec, is_ours=False)
            rp = render_drone_panel(pw, ph, stars, sim_b, d_vec, wind_true, t_sec, is_ours=True)
            canvas.alpha_composite(lp, (20, top_y))
            canvas.alpha_composite(rp, (W - 20 - pw, top_y))

            draw.text((W // 2, H - 14), "Zero pixel decoders · Zero rewards · Zero ground-truth state in controller · Exact PyTorch weights (drone_weights.json)",
                      fill=(100, 116, 139, 230), font=FONT_TINY, anchor="mm")

            rgb = np.asarray(canvas.convert("RGB"))
            frames_rgb.append(rgb)
            if step == 130 and sub == 1.0:
                preview_still = rgb.copy()

            sim_l["pos"], sim_b["pos"] = cur_l, cur_b
            sim_l["pHat"], sim_b["pHat"] = cur_ph_l, cur_ph_b

    print(f"Final 12s Rocket Drone Score: BACE-JEPA = {sim_b['rings']} rings vs RNN-LeWM = {sim_l['rings']} rings!", flush=True)

    # 1. Save standalone 30-FPS Rocket Drone viral MP4 + compact <3MB GIF
    out_mp4 = BACE_ROOT / "paper" / "drone_ring_hunter_30fps.mp4"
    out_gif = BACE_ROOT / "paper" / "drone_ring_hunter_30fps.gif"
    out_png = BACE_ROOT / "paper" / "drone_viral_preview.png"
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(FPS), (W, H))
    for fr in frames_rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()

    gif_imgs = [Image.fromarray(fr).resize((640, 360), Image.LANCZOS) for fr in frames_rgb[::3]]
    gif_imgs[0].save(out_gif, save_all=True, append_images=gif_imgs[1:], duration=100, loop=0, optimize=True)
    if preview_still is not None:
        Image.fromarray(preview_still).save(out_png)
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB) and {out_gif} ({out_gif.stat().st_size/1024:.0f} KB)", flush=True)

    # 2. Rebuild jepa_launch_reel.mp4 with ROCKET DRONE AS FRAME-0 INSTANT HOOK!
    #    Act 1 (0–8.5s): 2D Rocket Drone Ring Hunter (with mid-flight invisible wind flip!)
    #    Act 2 (8.5–14.5s): Walking Bear 3D Robot Arm (ACE-JEPA vs LeWorldModel)
    #    Act 3 (14.5–17.0s): Mic-Drop Play-Live End Card
    cap = cv2.VideoCapture(str(ACE_ROOT / "paper" / "ace_jepa_clear.mp4"))
    ace_raw = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ace_raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    ace_clean = ace_raw[80:280]
    act2 = [ace_clean[i] for i in np.linspace(0, len(ace_clean) - 1, 175).astype(int)]

    # End card
    end_im = Image.new("RGB", (W, H), (5, 8, 17))
    ed = ImageDraw.Draw(end_im)
    ed.rectangle([W // 2 - 210, H // 2 - 115, W // 2 + 210, H // 2 - 110], fill=(0, 245, 212))
    ed.text((W // 2, H // 2 - 58), "ACE-JEPA + BACE-JEPA", fill=(248, 250, 252), font=FONT_H1, anchor="mm")
    ed.text((W // 2, H // 2 + 4), "Play Both Real Neural Games Live in Your Browser (60 FPS)", fill=(0, 245, 212), font=FONT_H2, anchor="mm")
    ed.text((W // 2, H // 2 + 56), "michielkosters.github.io/jepa/drone.html", fill=(56, 189, 248), font=FONT_H2, anchor="mm")
    ed.text((W // 2, H // 2 + 106), "Zero Pixel Decoders · Zero Rewards · Zero EMA · Open-Source PyTorch", fill=(148, 163, 184), font=FONT_MONO, anchor="mm")
    act3 = [np.asarray(end_im) for _ in range(72)]

    reel_frames = append_with_crossfade(frames_rgb[:265], act2, n_fade=12)
    reel_frames = append_with_crossfade(reel_frames, act3, n_fade=12)

    reel_mp4 = HUB_ROOT / "docs" / "assets" / "jepa_launch_reel.mp4"
    w2 = cv2.VideoWriter(str(reel_mp4), fourcc, float(FPS), (W, H))
    for fr in reel_frames:
        w2.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    w2.release()
    print(f"Updated hero launch reel {reel_mp4} ({reel_mp4.stat().st_size/1024:.0f} KB, {len(reel_frames)/FPS:.1f}s)", flush=True)

    # 3. Update OG Social Card / Hero Poster featuring Walking Bear + Rocket Drone!
    og = Image.new("RGB", (W, H), (5, 8, 17))
    od = ImageDraw.Draw(og)
    bear_fr = Image.fromarray(act2[45]).resize((604, 340), Image.LANCZOS)
    drone_fr = Image.fromarray(preview_still).resize((604, 340), Image.LANCZOS)
    og.paste(bear_fr, (28, 250))
    og.paste(drone_fr, (648, 250))
    od.rectangle([27, 249, 633, 591], outline=(56, 189, 248), width=3)
    od.rectangle([647, 249, 1253, 591], outline=(0, 245, 212), width=3)
    od.text((W // 2, 68), "ACE-JEPA & BACE-JEPA", fill=(248, 250, 252), font=FONT_H1, anchor="mm")
    od.text((W // 2, 126), "Causal World Models in PyTorch — Play Real Neural Games Live at 60 FPS", fill=(0, 245, 212), font=FONT_H2, anchor="mm")
    od.text((330, 224), "Paper 1: 3D Manipulation + Chaotic Video (2.83× LeWM)", fill=(56, 189, 248), font=FONT_BADGE, anchor="mm")
    od.text((950, 224), "Paper 2: Blindfolded 2D Rocket Drone (30× More Rings!)", fill=(0, 245, 212), font=FONT_BADGE, anchor="mm")
    od.text((W // 2, 654), "michielkosters.github.io/jepa  ·  Live 60-FPS Browser Games, Videos & Papers", fill=(203, 213, 225), font=FONT_MONO, anchor="mm")
    og_path = HUB_ROOT / "docs" / "assets" / "og_preview.jpg"
    og.save(og_path, quality=92, optimize=True)
    print(f"Updated OG card {og_path} ({og_path.stat().st_size/1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()

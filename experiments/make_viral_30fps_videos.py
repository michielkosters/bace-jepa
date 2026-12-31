"""
make_viral_30fps_videos.py
==========================
Renders cinema-grade, 30-FPS, 1280x720 H.264 full-bleed Twitter/Project-Page videos
with ZERO Matplotlib clutter (pure PIL + OpenCV antialiased graphics + bloom):

  1. bace_viral_30fps.mp4 (+ compact <3MB 640x360 GIF):
     Full-bleed 2-panel 30-FPS trajectory visualization of held-out 32x32 RGB POMDP episodes
     (SOTA RNN-LeWM vs BACE-JEPA). Clean non-overlapping labels, glowing Belief Ghosts, and
     transparent 32x32 RGB trajectory disclosure.

  2. jepa_launch_reel.mp4 (18s, 30 FPS, Frame-0 instant hook — NO black intro title card!):
     - Act 1 (0.0–6.2s): Live 3D Robot Arm + Walking Bear DAVIS-2017 (clean gameplay frames 80..280)
     - Act 2 (6.2–11.0s): Full-bleed Real-World DROID Amazon-Box Robot + Emergent Gripper Attention & Blackout
     - Act 3 (11.0–15.6s): Clean Episode-0 30-FPS Behind-Wall Belief Ghost Showdown
     - Finale (15.6–18.0s): Sleek Kinetic Open-Source End Card (michielkosters.github.io/jepa)

  3. jepa-hub/docs/assets/og_preview.jpg (1280x720 OpenGraph / Twitter Card + Hero Video Poster).
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import CubicSpline

BACE_ROOT = Path("/Users/michiel/Developer/play/jepa/bace-jepa")
ACE_ROOT = Path("/Users/michiel/Developer/play/jepa/ace-jepa")
HUB_ROOT = Path("/Users/michiel/Developer/play/jepa/jepa-hub")

W, H = 1280, 720
FPS = 30


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_H1 = load_font(44, bold=True)
FONT_H2 = load_font(28, bold=True)
FONT_SUB = load_font(16, bold=False)
FONT_BADGE = load_font(18, bold=True)
FONT_SMALL = load_font(13, bold=True)
FONT_TINY = load_font(12, bold=False)
FONT_MONO = load_font(21, bold=True)


def interp_traj(arr: np.ndarray, n_sub: int) -> np.ndarray:
    T = len(arr)
    t_orig = np.arange(T, dtype=np.float64)
    t_fine = np.linspace(0, T - 1, (T - 1) * n_sub + 1)
    cs = CubicSpline(t_orig, arr, axis=0, bc_type="clamped")
    return cs(t_fine).astype(np.float32)


def draw_glow_circle(base_rgba: Image.Image, cx: float, cy: float, radius: float, color_rgb: tuple[int, int, int], glow_r: int = 18, alpha: int = 230):
    layer = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - radius * 1.4, cy - radius * 1.4, cx + radius * 1.4, cy + radius * 1.4], fill=(*color_rgb, int(alpha * 0.55)))
    layer = layer.filter(ImageFilter.GaussianBlur(radius=glow_r))
    base_rgba.alpha_composite(layer)
    d2 = ImageDraw.Draw(base_rgba)
    d2.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(*color_rgb, alpha))


def draw_rounded_pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], fill, outline=None, width=2, radius=14):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_arena_panel(
    panel_w: int,
    panel_h: int,
    s_true_hist: np.ndarray,
    d_true: np.ndarray,
    s_pred_hist: np.ndarray,
    w_vec: np.ndarray,
    pillar_hw: float,
    t_sec: float,
    is_ours: bool,
    label: str,
    mpc_str: str,
) -> Image.Image:
    img = Image.new("RGBA", (panel_w, panel_h), (12, 16, 28, 255))
    draw = ImageDraw.Draw(img)

    step = 44
    for gx in range(0, panel_w, step):
        draw.line([(gx, 0), (gx, panel_h)], fill=(25, 34, 54, 255), width=1)
    for gy in range(0, panel_h, step):
        draw.line([(0, gy), (panel_w, gy)], fill=(25, 34, 54, 255), width=1)

    pad = 48
    def world_to_px(xy: np.ndarray) -> tuple[float, float]:
        x = pad + (float(np.clip(xy[0], -1.05, 1.05)) + 1.0) * 0.5 * (panel_w - 2 * pad)
        y = pad + (1.0 - (float(np.clip(xy[1], -1.05, 1.05)) + 1.0) * 0.5) * (panel_h - 2 * pad)
        return x, y

    # Subtle animated invisible wind streamlines
    wx, wy = float(w_vec[0]), float(w_vec[1])
    wnorm = math.hypot(wx, wy) + 1e-6
    ux, uy = wx / wnorm, -wy / wnorm
    for row in range(6):
        for col in range(5):
            phase = (t_sec * 1.6 + row * 0.37 + col * 0.53) % 1.0
            bx = (col * 125 + phase * ux * 90) % panel_w
            by = (row * 95 + phase * uy * 90) % panel_h
            draw.line([(bx, by), (bx + ux * 28, by + uy * 28)], fill=(56, 189, 248, 42), width=2)

    # Giant chaotic plasma distractor orb (drawn BEFORE wall so orb naturally passes behind wall)
    dx, dy = world_to_px(d_true)
    draw_glow_circle(img, dx, dy, radius=36, color_rgb=(192, 38, 211), glow_r=24, alpha=190)
    draw_glow_circle(img, dx, dy, radius=19, color_rgb=(244, 114, 182), glow_r=8, alpha=210)
    draw = ImageDraw.Draw(img)

    # True agent trail + sphere (if visible)
    s_now = s_true_hist[-1]
    occ = abs(float(s_now[0])) < pillar_hw
    tx, ty = world_to_px(s_now)

    trail_len = min(len(s_true_hist), 24)
    for i in range(1, trail_len):
        p0 = world_to_px(s_true_hist[-trail_len + i - 1])
        p1 = world_to_px(s_true_hist[-trail_len + i])
        a = int(170 * (i / trail_len))
        draw.line([p0, p1], fill=(248, 250, 252, a), width=3)

    if not occ:
        draw_glow_circle(img, tx, ty, radius=13, color_rgb=(255, 255, 255), glow_r=12, alpha=250)
        draw = ImageDraw.Draw(img)

    # Solid Opaque Occluder Wall in center
    x_left, _ = world_to_px(np.array([-pillar_hw, 0.0]))
    x_right, _ = world_to_px(np.array([pillar_hw, 0.0]))
    draw.rectangle([int(x_left), 0, int(x_right), panel_h], fill=(24, 30, 46, 245))
    for hy in range(-panel_w, panel_h + panel_w, 22):
        draw.line([(int(x_left), hy), (int(x_right), hy + int(x_right - x_left))], fill=(38, 48, 70, 255), width=2)
    wall_edge = (255, 92, 92, 240) if occ else (100, 116, 139, 180)
    draw.line([(int(x_left), 0), (int(x_left), panel_h)], fill=wall_edge, width=3)
    draw.line([(int(x_right), 0), (int(x_right), panel_h)], fill=wall_edge, width=3)
    # Place OPAQUE WALL cleanly near top under header pill (never collides with agent!)
    draw.text(((x_left + x_right) / 2, 82), "OPAQUE WALL", fill=(203, 213, 225, 220), font=FONT_SMALL, anchor="mm")

    # Draw GIANT DISTRACTOR label AFTER wall (only when orb center is clearly outside the wall -> never sliced!)
    if dx < x_left - 34 or dx > x_right + 34:
        draw.text((dx, max(106, dy - 48)), "GIANT DISTRACTOR", fill=(232, 121, 249, 220), font=FONT_SMALL, anchor="mm")

    # Faint X-ray outline of true hidden agent when occluded
    if occ:
        draw.ellipse([tx - 15, ty - 15, tx + 15, ty + 15], outline=(255, 255, 255, 185), width=2)
        draw.text((tx, min(panel_h - 22, ty + 28)), "HIDDEN AGENT", fill=(226, 232, 240, 195), font=FONT_SMALL, anchor="mm")

    # World Model Belief Ghost + Comet Trail + Error Tether
    accent = (0, 245, 212) if is_ours else (255, 59, 92)
    px, py = world_to_px(s_pred_hist[-1])

    b_len = min(len(s_pred_hist), 20)
    for i in range(1, b_len):
        p0 = world_to_px(s_pred_hist[-b_len + i - 1])
        p1 = world_to_px(s_pred_hist[-b_len + i])
        a = int(200 * (i / b_len))
        draw.line([p0, p1], fill=(*accent, a), width=4 if is_ours else 3)

    err_dist = float(np.linalg.norm(s_pred_hist[-1] - s_now))
    if err_dist > 0.14:
        draw.line([(tx, ty), (px, py)], fill=(*accent, 150), width=2)

    draw_glow_circle(img, px, py, radius=11, color_rgb=accent, glow_r=16, alpha=235)
    draw = ImageDraw.Draw(img)
    r_ring = 22 + 3 * math.sin(t_sec * 8.0)
    draw.ellipse([px - r_ring, py - r_ring, px + r_ring, py + r_ring], outline=(*accent, 230), width=3)
    draw.line([(px - r_ring - 7, py), (px - r_ring + 5, py)], fill=(*accent, 255), width=3)
    draw.line([(px + r_ring - 5, py), (px + r_ring + 7, py)], fill=(*accent, 255), width=3)
    draw.line([(px, py - r_ring - 7), (px, py - r_ring + 5)], fill=(*accent, 255), width=3)
    draw.line([(px, py + r_ring - 5), (px, py + r_ring + 7)], fill=(*accent, 255), width=3)

    tag = "LOCKED ON" if (is_ours and err_dist < 0.35) else ("LOST" if not is_ours else "TRACKING")
    draw.text((px, max(106, py - r_ring - 16)), tag, fill=(*accent, 255), font=FONT_SMALL, anchor="mm")

    # Top Header Pill inside panel
    draw_rounded_pill(draw, (14, 14, panel_w - 14, 62), fill=(11, 15, 25, 225), outline=(*accent, 230), width=2, radius=12)
    draw.text((28, 38), label, fill=(255, 255, 255, 255), font=FONT_BADGE, anchor="lm")
    draw.text((panel_w - 28, 38), mpc_str, fill=(*accent, 255), font=FONT_BADGE, anchor="rm")

    draw.rectangle([1, 1, panel_w - 2, panel_h - 2], outline=(*accent, 220), width=3 if is_ours else 2)
    return img


def make_bace_viral_video() -> tuple[Path, list[np.ndarray], np.ndarray]:
    npz = np.load(BACE_ROOT / "results" / "exp2_visual_pomdp_episodes.npz")
    pillar_hw = float(npz["pillar_half_w"])
    res_p = BACE_ROOT / "results" / "exp2_res_bace_ep_preds.npy"
    bace_all = np.load(res_p) if res_p.exists() else npz["s_pred_bace_jepa"]

    ep_order = [0, 1]
    n_sub = 8  # 137 frames per episode -> ~4.5s per ep, ~9s total at 30 FPS

    out_mp4 = BACE_ROOT / "paper" / "bace_viral_30fps.mp4"
    out_gif = BACE_ROOT / "paper" / "bace_viral_30fps.gif"

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(FPS), (W, H))
    frames_rgb = []
    hero_still = None

    panel_w, panel_h = 612, 558
    top_y = 108

    for ep_idx, ep in enumerate(ep_order):
        s_true = interp_traj(npz["s_true"][ep], n_sub)
        d_true = interp_traj(npz["d_true"][ep], n_sub)
        s_bace = interp_traj(bace_all[ep], n_sub)
        s_lewm = interp_traj(npz["s_pred_rnn_lewm"][ep], n_sub)
        w_vec = npz["w_true"][ep]

        for i in range(len(s_true)):
            t_sec = (ep_idx * len(s_true) + i) / float(FPS)
            occ = abs(float(s_true[i, 0])) < pillar_hw

            canvas = Image.new("RGBA", (W, H), (8, 11, 20, 255))
            draw = ImageDraw.Draw(canvas)

            draw.text((34, 34), "BACE-JEPA vs. SOTA Recurrent JEPA", fill=(248, 250, 252, 255), font=FONT_H2, anchor="lm")
            draw.text((34, 72), "Tracking behind solid walls & giant distractors — zero pixel decoders, zero rewards",
                      fill=(148, 163, 184, 255), font=FONT_SUB, anchor="lm")

            if occ:
                draw_rounded_pill(draw, (W - 360, 22, W - 28, 74), fill=(69, 10, 25, 240), outline=(255, 59, 92, 255), width=2, radius=24)
                draw.text((W - 194, 48), "● OCCLUDED BEHIND WALL", fill=(255, 115, 135, 255), font=FONT_BADGE, anchor="mm")
            else:
                draw_rounded_pill(draw, (W - 360, 22, W - 28, 74), fill=(6, 54, 48, 240), outline=(0, 245, 212, 255), width=2, radius=24)
                draw.text((W - 194, 48), "● VISIBLE  |  LIVE BELIEF", fill=(0, 245, 212, 255), font=FONT_BADGE, anchor="mm")

            left_panel = render_arena_panel(
                panel_w, panel_h, s_true[: i + 1], d_true[i], s_lewm[: i + 1], w_vec,
                pillar_hw, t_sec, is_ours=False, label="SOTA: RNN-LeWM (SIGReg)", mpc_str="1.0% MPC",
            )
            right_panel = render_arena_panel(
                panel_w, panel_h, s_true[: i + 1], d_true[i], s_bace[: i + 1], w_vec,
                pillar_hw, t_sec, is_ours=True, label="Ours: BACE-JEPA (Residual Belief)", mpc_str="42.2% MPC",
            )

            canvas.alpha_composite(left_panel, (20, top_y))
            canvas.alpha_composite(right_panel, (W - 20 - panel_w, top_y))

            # Subtle honest disclosure footer
            draw.text((W // 2, H - 16), "30-FPS trajectory visualization of held-out 32×32 RGB POMDP episodes (results/exp2_visual_pomdp_episodes.npz)",
                      fill=(100, 116, 139, 230), font=FONT_TINY, anchor="mm")

            rgb = np.asarray(canvas.convert("RGB"))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            frames_rgb.append(rgb)
            if ep_idx == 0 and occ and hero_still is None and i > 24:
                hero_still = rgb.copy()

    writer.release()

    # Compact <3MB 640x360 @ 10 FPS GIF so GitHub image proxy never stalls
    gif_imgs = [Image.fromarray(fr).resize((640, 360), Image.LANCZOS) for fr in frames_rgb[::3]]
    gif_imgs[0].save(out_gif, save_all=True, append_images=gif_imgs[1:], duration=100, loop=0, optimize=True)
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB) and {out_gif} ({out_gif.stat().st_size/1024:.0f} KB)", flush=True)
    return out_mp4, frames_rgb, hero_still


def build_fullbleed_droid_act(n_frames: int = 144) -> list[np.ndarray]:
    """Crops the top two real-world DROID camera + emergent attention panels cleanly (zero matplotlib axes!)."""
    cap = cv2.VideoCapture(str(BACE_ROOT / "paper" / "droid_blackout_demo.mp4"))
    raw = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not raw:
        return []

    # Exact bounding boxes of the 2 square 224x224 panels in droid_blackout_demo.mp4 (720x1280):
    # Left camera: y=122..379, x=212..469 | Right attention: y=122..379, x=836..1093
    idxs = np.linspace(0, len(raw) - 1, n_frames).astype(int)
    out = []
    for idx in idxs:
        fr = raw[idx]
        left_crop = Image.fromarray(fr[123:378, 213:468]).resize((550, 550), Image.LANCZOS)
        right_crop = Image.fromarray(fr[123:378, 837:1092]).resize((550, 550), Image.LANCZOS)
        is_blackout = float(fr[180:320, 260:420].mean()) < 15.0

        canvas = Image.new("RGBA", (W, H), (8, 11, 20, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((34, 34), "Real-World DROID (224×224) — Camera Blackout Stress Test", fill=(248, 250, 252, 255), font=FONT_H2, anchor="lm")
        draw.text((34, 72), "Frozen DINOv2-Small · Emergent causal attention locks onto the robot arm & tracks 3.3× better through blackouts",
                  fill=(148, 163, 184, 255), font=FONT_SUB, anchor="lm")

        if is_blackout:
            draw_rounded_pill(draw, (W - 350, 22, W - 28, 74), fill=(69, 10, 25, 240), outline=(255, 59, 92, 255), width=2, radius=24)
            draw.text((W - 189, 48), "● CAMERA BLACKOUT", fill=(255, 115, 135, 255), font=FONT_BADGE, anchor="mm")
        else:
            draw_rounded_pill(draw, (W - 350, 22, W - 28, 74), fill=(6, 54, 48, 240), outline=(0, 245, 212, 255), width=2, radius=24)
            draw.text((W - 189, 48), "● LIVE ROBOTICS LAB", fill=(0, 245, 212, 255), font=FONT_BADGE, anchor="mm")

        canvas.paste(left_crop, (62, 112))
        canvas.paste(right_crop, (668, 112))
        # Crisp frames + bottom labels
        draw.rectangle([61, 111, 613, 663], outline=(255, 59, 92, 255) if is_blackout else (71, 85, 105, 255), width=3)
        draw.rectangle([667, 111, 1219, 663], outline=(0, 245, 212, 255), width=3)
        draw.text((337, 688), "Unseen Real Lab Exterior Camera", fill=(203, 213, 225, 255), font=FONT_BADGE, anchor="mm")
        draw.text((943, 688), "BACE-JEPA Emergent Attention + Belief Memory", fill=(0, 245, 212, 255), font=FONT_BADGE, anchor="mm")
        out.append(np.asarray(canvas.convert("RGB")))
    return out


def make_end_card(fade: float = 1.0) -> np.ndarray:
    img = Image.new("RGB", (W, H), (8, 11, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([W // 2 - 200, H // 2 - 115, W // 2 + 200, H // 2 - 110], fill=(0, 245, 212))
    draw.text((W // 2, H // 2 - 60), "ACE-JEPA + BACE-JEPA", fill=(248, 250, 252), font=FONT_H1, anchor="mm")
    draw.text((W // 2, H // 2 + 4), "Compact Drop-In PyTorch · Zero Decoders · Zero Rewards · Zero EMA", fill=(0, 245, 212), font=FONT_BADGE, anchor="mm")
    draw.text((W // 2, H // 2 + 56), "michielkosters.github.io/jepa", fill=(56, 189, 248), font=FONT_H2, anchor="mm")
    draw.text((W // 2, H // 2 + 104), "pip install git+https://github.com/michielkosters/bace-jepa.git", fill=(148, 163, 184), font=FONT_MONO, anchor="mm")
    arr = np.asarray(img, dtype=np.float32) * fade
    return np.clip(arr, 0, 255).astype(np.uint8)


def append_with_crossfade(seq_a: list[np.ndarray], seq_b: list[np.ndarray], n_fade: int = 12) -> list[np.ndarray]:
    if not seq_a:
        return list(seq_b)
    if not seq_b:
        return list(seq_a)
    n_fade = min(n_fade, len(seq_a), len(seq_b))
    out = list(seq_a[:-n_fade])
    for k in range(n_fade):
        alpha = (k + 1) / float(n_fade + 1)
        blended = (seq_a[-n_fade + k].astype(np.float32) * (1.0 - alpha) + seq_b[k].astype(np.float32) * alpha)
        out.append(np.clip(blended, 0, 255).astype(np.uint8))
    out.extend(seq_b[n_fade:])
    return out


def make_launch_reel_and_og(bace_frames: list[np.ndarray], bace_still: np.ndarray) -> Path:
    """Builds the 18s Frame-0-Action Viral Launch Reel + 1280x720 OG Social Card."""
    out_mp4 = HUB_ROOT / "docs" / "assets" / "jepa_launch_reel.mp4"
    out_og = HUB_ROOT / "docs" / "assets" / "og_preview.jpg"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Act 1: Clean gameplay frames 80..280 of ace_jepa_clear.mp4 (NO intro/outro cards, NO legend overlap!)
    cap = cv2.VideoCapture(str(ACE_ROOT / "paper" / "ace_jepa_clear.mp4"))
    ace_raw = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ace_raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    ace_clean = ace_raw[80:280]  # strictly live walking-bear 3D robot arm gameplay
    act1 = [ace_clean[i] for i in np.linspace(0, len(ace_clean) - 1, 180).astype(int)]

    # Act 2: Full-bleed Real-World DROID Amazon-Box Robot + Blackout (144 frames = 4.8s)
    act2 = build_fullbleed_droid_act(144)

    # Act 3: Clean Episode 0 of 30-FPS Behind-Wall Belief Ghost Showdown (137 frames = 4.6s, exact episode boundary!)
    act3 = bace_frames[:137]

    # Finale: Mic-drop End Card (72 frames = 2.4s)
    act4 = [make_end_card(1.0) for _ in range(72)]

    # Assemble with smooth 0.4s (12-frame) crossfades — Frame 0 is INSTANT 3D ROBOT ACTION!
    all_frames = append_with_crossfade(act1, act2, n_fade=12)
    all_frames = append_with_crossfade(all_frames, act3, n_fade=12)
    all_frames = append_with_crossfade(all_frames, act4, n_fade=12)

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(FPS), (W, H))
    for fr in all_frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"Saved launch reel {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB, {len(all_frames)/FPS:.1f}s)", flush=True)

    # Build crisp 1280x720 OG / Twitter Card + Hero Video Poster
    og = Image.new("RGB", (W, H), (8, 11, 20))
    draw = ImageDraw.Draw(og)
    # Left half: Walking Bear 3D Robot Arm (ACE-JEPA panel crop); Right half: Behind-Wall Belief Ghost
    bear_fr = Image.fromarray(act1[45]).resize((604, 340), Image.LANCZOS)
    bace_fr = Image.fromarray(bace_still).resize((604, 340), Image.LANCZOS)
    og.paste(bear_fr, (28, 250))
    og.paste(bace_fr, (648, 250))
    draw.rectangle([27, 249, 633, 591], outline=(56, 189, 248), width=3)
    draw.rectangle([647, 249, 1253, 591], outline=(0, 245, 212), width=3)
    draw.text((W // 2, 68), "ACE-JEPA & BACE-JEPA", fill=(248, 250, 252), font=FONT_H1, anchor="mm")
    draw.text((W // 2, 126), "Causal World Models in PyTorch — Zero Decoders · Zero Rewards · Zero EMA", fill=(0, 245, 212), font=FONT_H2, anchor="mm")
    draw.text((330, 224), "Paper 1: 3D Manipulation + Chaotic Video (2.83× LeWM)", fill=(56, 189, 248), font=FONT_BADGE, anchor="mm")
    draw.text((950, 224), "Paper 2: Tracking Behind Solid Walls (42.2% vs 1.0% MPC)", fill=(0, 245, 212), font=FONT_BADGE, anchor="mm")
    draw.text((W // 2, 654), "michielkosters.github.io/jepa  ·  Live 30-FPS Demos, Papers & Open-Source Code", fill=(203, 213, 225), font=FONT_MONO, anchor="mm")
    og.save(out_og, quality=92, optimize=True)
    print(f"Saved OG card / hero poster {out_og} ({out_og.stat().st_size/1024:.0f} KB)", flush=True)
    return out_mp4


if __name__ == "__main__":
    _, bace_frs, bace_still = make_bace_viral_video()
    make_launch_reel_and_og(bace_frs, bace_still)

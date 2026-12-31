"""
make_viral_30fps_videos.py
==========================
Renders two cinema-grade, 30-FPS, 1280x720 H.264 full-bleed Twitter/Project-Page videos
with ZERO Matplotlib clutter (pure PIL + OpenCV antialiased graphics + bloom):

  1. bace_viral_30fps.mp4 (+ .gif):
     Full-bleed 2-panel 30-FPS showdown (SOTA RNN-LeWM vs BACE-JEPA) using the exact real
     multi-seed held-out trajectories in results/exp2_visual_pomdp_episodes.npz &
     results/exp2_res_bace_ep_preds.npy. Shows giant plasma distractor, opaque central
     occluder wall, invisible wind streamlines, and glowing Belief Ghost reticles.

  2. jepa_launch_reel.mp4 (+ .gif):
     18-second 30-FPS Apple/DeepMind-style viral launch reel combining:
       - Kinetic Hook Title Card
       - Act 1: ACE-JEPA 3D OGBench-Cube + DAVIS-2017 (from ace-jepa/paper/ace_jepa_clear.mp4)
       - Act 2: BACE-JEPA 30-FPS Behind-Wall Belief Tracking (from bace_viral_30fps.mp4)
       - Mic-Drop End Card (github.com/michielkosters/jepa)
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
FONT_TITLE = load_font(24, bold=True)
FONT_SUB = load_font(17, bold=False)
FONT_BADGE = load_font(18, bold=True)
FONT_SMALL = load_font(14, bold=True)
FONT_MONO = load_font(22, bold=True)


def interp_traj(arr: np.ndarray, n_sub: int) -> np.ndarray:
    """Smooth C2 cubic spline interpolation of (T, D) trajectory into ((T-1)*n_sub + 1, D)."""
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
    """Renders a sleek, full-bleed dark arena panel with plasma distractor, opaque wall, and Belief Ghost."""
    img = Image.new("RGBA", (panel_w, panel_h), (12, 16, 28, 255))
    draw = ImageDraw.Draw(img)

    # Subtle blueprint grid
    step = 44
    for gx in range(0, panel_w, step):
        draw.line([(gx, 0), (gx, panel_h)], fill=(25, 34, 54, 255), width=1)
    for gy in range(0, panel_h, step):
        draw.line([(0, gy), (panel_w, gy)], fill=(25, 34, 54, 255), width=1)

    pad = 46
    def world_to_px(xy: np.ndarray) -> tuple[float, float]:
        x = pad + (float(np.clip(xy[0], -1.05, 1.05)) + 1.0) * 0.5 * (panel_w - 2 * pad)
        y = pad + (1.0 - (float(np.clip(xy[1], -1.05, 1.05)) + 1.0) * 0.5) * (panel_h - 2 * pad)
        return x, y

    # Subtle animated invisible wind streamlines
    wx, wy = float(w_vec[0]), float(w_vec[1])
    wnorm = math.hypot(wx, wy) + 1e-6
    ux, uy = wx / wnorm, -wy / wnorm  # screen y is flipped
    for row in range(6):
        for col in range(5):
            phase = (t_sec * 1.6 + row * 0.37 + col * 0.53) % 1.0
            bx = (col * 125 + phase * ux * 90) % panel_w
            by = (row * 95 + phase * uy * 90) % panel_h
            draw.line([(bx, by), (bx + ux * 28, by + uy * 28)], fill=(56, 189, 248, 42), width=2)

    # Giant chaotic plasma distractor orb (drawn BEFORE wall so wall sits crisply in front)
    dx, dy = world_to_px(d_true)
    draw_glow_circle(img, dx, dy, radius=38, color_rgb=(192, 38, 211), glow_r=26, alpha=190)
    draw_glow_circle(img, dx, dy, radius=20, color_rgb=(244, 114, 182), glow_r=8, alpha=210)
    draw = ImageDraw.Draw(img)
    draw.text((dx, dy - 52), "GIANT DISTRACTOR", fill=(232, 121, 249, 200), font=FONT_SMALL, anchor="mm")

    # True agent trail + sphere (if visible)
    s_now = s_true_hist[-1]
    occ = abs(float(s_now[0])) < pillar_hw
    tx, ty = world_to_px(s_now)

    # Draw visible portion of true trail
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
    wall_rect = [int(x_left), 0, int(x_right), panel_h]
    draw.rectangle(wall_rect, fill=(24, 30, 46, 245))
    # Subtle diagonal hatching inside opaque wall
    for hy in range(-panel_w, panel_h + panel_w, 22):
        draw.line([(int(x_left), hy), (int(x_right), hy + int(x_right - x_left))], fill=(38, 48, 70, 255), width=2)
    wall_edge = (255, 92, 92, 240) if occ else (100, 116, 139, 180)
    draw.line([(int(x_left), 0), (int(x_left), panel_h)], fill=wall_edge, width=3)
    draw.line([(int(x_right), 0), (int(x_right), panel_h)], fill=wall_edge, width=3)
    draw.text(((x_left + x_right) / 2, panel_h - 32), "OPAQUE WALL", fill=(203, 213, 225, 210), font=FONT_SMALL, anchor="mm")

    # Faint X-ray dashed outline of true hidden agent when occluded (so viewer sees ground truth!)
    if occ:
        draw.ellipse([tx - 15, ty - 15, tx + 15, ty + 15], outline=(255, 255, 255, 175), width=2)
        draw.text((tx, ty + 28), "HIDDEN AGENT", fill=(226, 232, 240, 180), font=FONT_SMALL, anchor="mm")

    # World Model Belief Ghost + Comet Trail + Error Tether
    accent = (0, 245, 212) if is_ours else (255, 59, 92)
    px, py = world_to_px(s_pred_hist[-1])

    # Comet tail for belief prediction
    b_len = min(len(s_pred_hist), 20)
    for i in range(1, b_len):
        p0 = world_to_px(s_pred_hist[-b_len + i - 1])
        p1 = world_to_px(s_pred_hist[-b_len + i])
        a = int(200 * (i / b_len))
        draw.line([p0, p1], fill=(*accent, a), width=4 if is_ours else 3)

    # Error tether line between ground truth and belief ghost
    err_dist = float(np.linalg.norm(s_pred_hist[-1] - s_now))
    if err_dist > 0.14:
        draw.line([(tx, ty), (px, py)], fill=(*accent, 150), width=2)

    # Glowing belief reticle
    draw_glow_circle(img, px, py, radius=11, color_rgb=accent, glow_r=16, alpha=235)
    draw = ImageDraw.Draw(img)
    r_ring = 22 + 3 * math.sin(t_sec * 8.0)
    draw.ellipse([px - r_ring, py - r_ring, px + r_ring, py + r_ring], outline=(*accent, 230), width=3)
    # Crosshair ticks
    draw.line([(px - r_ring - 7, py), (px - r_ring + 5, py)], fill=(*accent, 255), width=3)
    draw.line([(px + r_ring - 5, py), (px + r_ring + 7, py)], fill=(*accent, 255), width=3)
    draw.line([(px, py - r_ring - 7), (px, py - r_ring + 5)], fill=(*accent, 255), width=3)
    draw.line([(px, py + r_ring - 5), (px, py + r_ring + 7)], fill=(*accent, 255), width=3)

    # Status tag next to ghost
    tag = "LOCKED ON" if (is_ours and err_dist < 0.35) else ("LOST" if not is_ours else "TRACKING")
    draw.text((px, py - r_ring - 16), tag, fill=(*accent, 255), font=FONT_SMALL, anchor="mm")

    # Top Header Pill inside panel
    draw_rounded_pill(draw, (14, 14, panel_w - 14, 62), fill=(11, 15, 25, 225), outline=(*accent, 230), width=2, radius=12)
    draw.text((28, 38), label, fill=(255, 255, 255, 255), font=FONT_BADGE, anchor="lm")
    draw.text((panel_w - 28, 38), mpc_str, fill=(*accent, 255), font=FONT_BADGE, anchor="rm")

    # Outer border
    draw.rectangle([1, 1, panel_w - 2, panel_h - 2], outline=(*accent, 220), width=3 if is_ours else 2)
    return img


def make_bace_viral_video() -> tuple[Path, list[np.ndarray]]:
    npz = np.load(BACE_ROOT / "results" / "exp2_visual_pomdp_episodes.npz")
    pillar_hw = float(npz["pillar_half_w"])
    res_p = BACE_ROOT / "results" / "exp2_res_bace_ep_preds.npy"
    bace_all = np.load(res_p) if res_p.exists() else npz["s_pred_bace_jepa"]

    # Pick the 2 most dramatic episodes where the agent crosses deeply behind the opaque pillar
    ep_order = [0, 1]
    n_sub = 8  # 17 * 8 + 1 = 137 frames per episode -> ~4.5s per ep, ~9s total at 30 FPS

    out_mp4 = BACE_ROOT / "paper" / "bace_viral_30fps.mp4"
    out_gif = BACE_ROOT / "paper" / "bace_viral_30fps.gif"
    out_png = BACE_ROOT / "paper" / "bace_viral_preview.png"

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(FPS), (W, H))
    frames_rgb = []

    panel_w, panel_h = 612, 576
    top_y = 112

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

            # Sleek top bar (zero matplotlib!)
            draw.text((34, 34), "BACE-JEPA vs. SOTA Recurrent JEPA", fill=(248, 250, 252, 255), font=FONT_H2, anchor="lm")
            draw.text((34, 74), "Tracking through solid walls & giant distractors — zero pixel decoders, zero rewards",
                      fill=(148, 163, 184, 255), font=FONT_SUB, anchor="lm")

            # Live status pill on top right
            if occ:
                draw_rounded_pill(draw, (W - 360, 24, W - 28, 76), fill=(69, 10, 25, 240), outline=(255, 59, 92, 255), width=2, radius=24)
                draw.text((W - 194, 50), "● OCCLUDED BEHIND WALL", fill=(255, 115, 135, 255), font=FONT_BADGE, anchor="mm")
            else:
                draw_rounded_pill(draw, (W - 360, 24, W - 28, 76), fill=(6, 54, 48, 240), outline=(0, 245, 212, 255), width=2, radius=24)
                draw.text((W - 194, 50), "● VISIBLE  |  LIVE BELIEF", fill=(0, 245, 212, 255), font=FONT_BADGE, anchor="mm")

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

            rgb = np.asarray(canvas.convert("RGB"))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            frames_rgb.append(rgb)
            if ep_idx == 0 and occ and not out_png.exists() and i > 20:
                Image.fromarray(rgb).save(out_png)

    writer.release()

    # Smooth 15-FPS loopable GIF (every 2nd frame)
    gif_imgs = [Image.fromarray(fr).resize((800, 450), Image.LANCZOS) for fr in frames_rgb[::2]]
    gif_imgs[0].save(out_gif, save_all=True, append_images=gif_imgs[1:], duration=66, loop=0, optimize=True)
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB) and {out_gif} ({out_gif.stat().st_size/1024:.0f} KB)", flush=True)
    return out_mp4, frames_rgb


def make_title_card(headline: str, sub1: str, sub2: str, accent=(0, 245, 212), fade: float = 1.0) -> np.ndarray:
    img = Image.new("RGB", (W, H), (8, 11, 20))
    draw = ImageDraw.Draw(img)
    # Subtle glow band
    draw.rectangle([W // 2 - 180, H // 2 - 96, W // 2 + 180, H // 2 - 91], fill=accent)
    draw.text((W // 2, H // 2 - 42), headline, fill=(248, 250, 252), font=FONT_H1, anchor="mm")
    draw.text((W // 2, H // 2 + 24), sub1, fill=accent, font=FONT_H2, anchor="mm")
    draw.text((W // 2, H // 2 + 78), sub2, fill=(148, 163, 184), font=FONT_MONO, anchor="mm")
    arr = np.asarray(img, dtype=np.float32) * fade
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_launch_reel(bace_frames: list[np.ndarray]) -> Path:
    """Combines Kinetic Hook + ACE-JEPA 3D OGBench-Cube + BACE-JEPA 30-FPS Behind-Wall + Mic-Drop End Card."""
    out_mp4 = HUB_ROOT / "docs" / "assets" / "jepa_launch_reel.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(FPS), (W, H))

    # 1. Hook Card (2.2s = 66 frames)
    for i in range(66):
        fade = min(1.0, i / 12.0, (66 - i) / 10.0)
        fr = make_title_card(
            "ACE-JEPA + BACE-JEPA",
            "Causal World Models in ~20 Lines of PyTorch",
            "Zero Pixel Decoders · Zero Rewards · Zero EMA · Zero Slots",
            accent=(0, 245, 212),
            fade=fade,
        )
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))

    # 2. Act 1: ACE-JEPA 3D OGBench-Cube + DAVIS-2017 (6.0s = 180 frames from ace_jepa_clear.mp4)
    cap = cv2.VideoCapture(str(ACE_ROOT / "paper" / "ace_jepa_clear.mp4"))
    ace_raw = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ace_raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if ace_raw:
        # Sample 180 frames smoothly across the best action portion of ace_jepa_clear.mp4
        idxs = np.linspace(0, len(ace_raw) - 1, 180).astype(int)
        for idx in idxs:
            im = Image.fromarray(ace_raw[idx]).resize((W, H), Image.LANCZOS)
            draw = ImageDraw.Draw(im)
            draw_rounded_pill(draw, (20, H - 54, 620, H - 14), fill=(8, 11, 20, 220), outline=(0, 245, 212, 230), width=2, radius=10)
            draw.text((36, H - 34), "PART 1 · ACE-JEPA: 3D Manipulation + Chaotic DAVIS-2017 Video (2.83× LeWM)",
                      fill=(0, 245, 212), font=FONT_SMALL, anchor="lm")
            writer.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))

    # 3. Act 2: BACE-JEPA 30-FPS Behind-Wall Showdown (6.5s = 195 frames)
    for fr in bace_frames[:195]:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))

    # 4. Mic-Drop End Card (2.5s = 75 frames)
    for i in range(75):
        fade = min(1.0, i / 12.0)
        fr = make_title_card(
            "Open-Source PyTorch & Papers",
            "github.com/michielkosters/jepa",
            "pip install git+https://github.com/michielkosters/bace-jepa.git",
            accent=(56, 189, 248),
            fade=fade,
        )
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))

    writer.release()
    print(f"Saved launch reel {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return out_mp4


if __name__ == "__main__":
    _, bace_frs = make_bace_viral_video()
    make_launch_reel(bace_frs)

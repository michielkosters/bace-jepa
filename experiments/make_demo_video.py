"""Render a crisp 1280x720 HD MP4 + GitHub animated GIF of BACE-JEPA behind-pillar visual belief tracking."""
from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper"
OUT.mkdir(parents=True, exist_ok=True)

C_BACE = "#00BFA5"
C_MEM = "#42A5F5"
C_NAIVE = "#EF5350"
C_TRUE = "#FFFFFF"


def xy_to_px(xy: np.ndarray, size: int = 32) -> tuple[float, float]:
    # World coordinates in [-1, 1] -> pixel coords in [0, size-1]
    px = (float(xy[0]) + 1.0) * 0.5 * (size - 1)
    py = (1.0 - (float(xy[1]) + 1.0) * 0.5) * (size - 1)
    return px, py


def render_frame(npz, ep: int, t: int, pillar_hw: float) -> np.ndarray:
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0E1117")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.25], wspace=0.22, left=0.05, right=0.96, top=0.84, bottom=0.11)

    s_true = npz["s_true"][ep]
    res_p = RES / "exp2_res_bace_ep_preds.npy"
    s_bace = np.load(res_p)[ep] if res_p.exists() else npz["s_pred_bace_jepa"][ep]
    s_mem = npz["s_pred_memless_ace"][ep]
    s_naive = npz["s_pred_naive_rec_ace"][ep]
    frame = np.clip(npz["frames"][ep, t], 0, 1)
    occ = abs(s_true[t, 0]) < pillar_hw

    # Title bar
    status = "OCCLUDED BEHIND PILLAR — BACE-JEPA TRACKING VIA BELIEF" if occ else "VISIBLE — DISTRACTOR ANNIHILATED"
    status_color = "#FF6E40" if occ else "#00E676"
    fig.text(0.50, 0.94, "BACE-JEPA: Live 32×32 RGB Visual Belief Tracking Under Opaque Occlusion & Distractors",
             ha="center", va="center", color="white", fontsize=15, fontweight="bold")
    fig.text(0.50, 0.89, f"Held-Out Episode {ep + 1}/3  |  Step t = {t:02d}/17  |  {status}",
             ha="center", va="center", color=status_color, fontsize=11.5, fontweight="bold")

    # Left Panel: Raw 32x32 RGB Frame with Live Decoded Crosshairs
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#161B22")
    ax1.imshow(frame, interpolation="nearest")
    tx, ty = xy_to_px(s_true[t])
    bx, by = xy_to_px(s_bace[t])
    mx, my = xy_to_px(s_mem[t])
    nx, ny = xy_to_px(s_naive[t])

    ax1.scatter([tx], [ty], s=190, facecolors="none", edgecolors=C_TRUE, linewidths=2.4, label="True Agent")
    ax1.scatter([bx], [by], s=130, marker="o", color=C_BACE, edgecolors="black", linewidths=1.2, label="BACE-JEPA (Ours)")
    ax1.scatter([mx], [my], s=110, marker="^", color=C_MEM, edgecolors="black", linewidths=1.0, label="Memless-ACE")
    ax1.scatter([nx], [ny], s=110, marker="x", color=C_NAIVE, linewidths=2.2, label="Naive-Rec-ACE (Leak)")

    if occ:
        for sp in ax1.spines.values():
            sp.set_edgecolor("#FF6E40")
            sp.set_linewidth(3.0)
    else:
        for sp in ax1.spines.values():
            sp.set_edgecolor("#30363D")
            sp.set_linewidth(1.5)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("Raw 32×32 RGB Input + Decoded Beliefs", color="white", fontsize=11.5, pad=8)
    leg1 = ax1.legend(loc="lower left", facecolor="#0E1117", edgecolor="#30363D", labelcolor="white", fontsize=8.8)

    # Right Panel: Live X-Trajectory Across the Opaque Pillar
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#161B22")
    ts = np.arange(t + 1)
    ax2.axhspan(-pillar_hw, pillar_hw, color="#FF6E40", alpha=0.18, label="Opaque Pillar (Agent 100% Hidden)")
    ax2.axhline(-pillar_hw, color="#FF6E40", ls="--", lw=1.0, alpha=0.7)
    ax2.axhline(pillar_hw, color="#FF6E40", ls="--", lw=1.0, alpha=0.7)

    ax2.plot(ts, s_true[: t + 1, 0], color=C_TRUE, lw=2.8, label="True Position $s_x$")
    ax2.plot(ts, s_bace[: t + 1, 0], color=C_BACE, lw=2.6, marker="o", ms=5.0, label="BACE-JEPA (Ours)")
    ax2.plot(ts, s_mem[: t + 1, 0], color=C_MEM, lw=1.8, ls="--", label="Memless-ACE (No Memory)")
    ax2.plot(ts, s_naive[: t + 1, 0], color=C_NAIVE, lw=1.5, ls=":", label="Naive-Rec-ACE (Action-Leakage)")

    ax2.set_xlim(0, 17)
    ax2.set_ylim(-0.95, 0.95)
    ax2.set_xlabel("Timestep $t$", color="#C9D1D9", fontsize=11)
    ax2.set_ylabel("Horizontal Position $s_x$", color="#C9D1D9", fontsize=11)
    ax2.tick_params(colors="#C9D1D9")
    ax2.grid(alpha=0.2, ls="--", color="#8B949E")
    ax2.set_title("Real-Time Behind-Pillar Trajectory Decoding", color="white", fontsize=11.5, pad=8)
    for sp in ["top", "right"]:
        ax2.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax2.spines[sp].set_color("#30363D")
    ax2.legend(loc="lower right", facecolor="#0E1117", edgecolor="#30363D", labelcolor="white", fontsize=8.8)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def main():
    npz = np.load(RES / "exp2_visual_pomdp_episodes.npz")
    pillar_hw = float(npz["pillar_half_w"])
    frames_rgb = []
    for ep in range(3):
        for t in range(18):
            img = render_frame(npz, ep, t, pillar_hw)
            frames_rgb.append(img)
            # Hold final frame briefly
            if t == 17:
                for _ in range(4):
                    frames_rgb.append(img)

    # 1. Write 1280x720 HD MP4 via OpenCV
    mp4_path = OUT / "bace_jepa_demo.mp4"
    h, w, _ = frames_rgb[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, 5.0, (w, h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 5.0, (w, h))
    for fr in frames_rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()

    # 2. Write crisp GitHub-ready GIF (960x540, 200ms/frame)
    gif_path = OUT / "bace_jepa_demo.gif"
    pil_frames = [Image.fromarray(fr).resize((960, 540), Image.Resampling.LANCZOS) for fr in frames_rgb]
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=200,
        loop=0,
        optimize=True,
    )
    print(f"Saved HD MP4 ({mp4_path.stat().st_size / 1e3:.1f} KB) and GIF ({gif_path.stat().st_size / 1e3:.1f} KB)!")


if __name__ == "__main__":
    main()

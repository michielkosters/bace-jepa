"""
Experiment 3 (BACE-JEPA): 3-Seed 3D MuJoCo Hidden-Physics Swimmer-v5 + Official DAVIS-2017 Dynamic Video
========================================================================================================
Tests the History-Leakage Dilemma and zero-shot adaptive visual control in a 3D MuJoCo POMDP with:
  - Strictly invisible Tier-3 hidden physics: episode-constant actuator gear ratios
    `gear_scale ~ Uniform[0.35, 2.0]^2` (independently per joint, multiplying `actuator_gear[:, 0]`).
    Visually identical across episodes; identifiable ONLY from interaction history (o_{0:t}, a_{0:t-1}).
  - Official DAVIS-2017 480p dynamic natural video distractors composited onto sky/floor pixels
    (`geom_id <= 0` via exact MuJoCo segmentation; ~95% of image area), with a strict train/test
    split across DAVIS-2017 video clips (14 train clips / 6 unseen test & MPC clips).

4 Matched Methods (matched ConvEncoder64 + BeliefGRU / ResidualMLPPredictor, matched steps, 3 seeds [0,1,2]):
  1. RNN-LeWM (SIGReg)     : Recurrent JEPA + Epps-Pulley SIGReg on belief states b_t
  2. Naive-Rec-ACE         : Recurrent counterfactual ACE targeting belief states b_{t+k} (action leakage!)
  3. Memless-ACE (2-frame) : Memoryless 2-frame-stack ACE targeting o_{t+k} (no hidden physics!)
  4. BACE-JEPA (Ours)      : Asymmetric belief-to-action-free-observation ACE (`bace_jepa_loss`)

Works on both Apple Silicon MPS and NVIDIA CUDA (Colab).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

# Auto-configure headless MuJoCo GL backend on Linux/Colab without overriding macOS default
if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import stats

# Ensure bace_jepa is importable whether invoked with PYTHONPATH or directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bace_jepa import bace_jepa_loss, freeze_params, scale_hyperparams


# =============================================================================
# 1. Official DAVIS-2017 Dynamic Video Loader (64x64 uint8)
# =============================================================================

DEFAULT_DAVIS_CACHE = Path("/Users/michiel/Developer/play/jepa/paper2/_davis_cache/davis2017_112.npz")


def load_davis2017_clips(
    cache_npz: Path = DEFAULT_DAVIS_CACHE,
    img_size: int = 64,
    fallback_dir: Path | None = None,
) -> list[np.ndarray]:
    """Loads official DAVIS-2017 dynamic video clips and resizes frames to (T_clip, img_size, img_size, 3) uint8."""
    clips: list[np.ndarray] = []

    if cache_npz.exists():
        d = np.load(cache_npz)
        for k in sorted(d.files):
            arr = d[k]  # (T, H, W, 3) uint8
            if arr.shape[1] != img_size or arr.shape[2] != img_size:
                resized = [
                    np.asarray(Image.fromarray(fr).resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
                    for fr in arr
                ]
                clips.append(np.stack(resized, axis=0))
            else:
                clips.append(arr.astype(np.uint8))
        return clips

    # Fallback for Colab / fresh machines: download official DAVIS-2017 480p trainval
    cdir = fallback_dir or (REPO_ROOT / "_davis_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    local_npz = cdir / f"davis2017_{img_size}.npz"
    if local_npz.exists():
        d = np.load(local_npz)
        return [d[k] for k in sorted(d.files)]

    davis_url = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
    davis_zip = cdir / "davis2017.zip"
    if not davis_zip.exists():
        print("Downloading official DAVIS-2017 dynamic video dataset...", flush=True)
        urllib.request.urlretrieve(davis_url, davis_zip)
    with zipfile.ZipFile(davis_zip, "r") as zf:
        vids: dict[str, list[str]] = {}
        for name in zf.namelist():
            if "JPEGImages/480p/" in name and name.endswith(".jpg"):
                vname = name.split("/")[-2]
                vids.setdefault(vname, []).append(name)
        for vname in sorted(vids.keys())[:20]:
            fnames = sorted(vids[vname])
            if len(fnames) < 35:
                continue
            arr = []
            for fn in fnames[:75]:
                with zf.open(fn) as f:
                    im = Image.open(f).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
                    arr.append(np.asarray(im, dtype=np.uint8))
            clips.append(np.stack(arr, axis=0))
    assert len(clips) >= 10, f"Expected >= 10 DAVIS clips, got {len(clips)}"
    np.savez_compressed(local_npz, **{f"c{i:03d}": c for i, c in enumerate(clips)})
    return clips


def compute_video_distractor_features(vid_frame_hwc: np.ndarray) -> np.ndarray:
    """7D appearance+spatial summary of a DAVIS video frame: [mean_R, mean_G, mean_B, 2x2 quadrant luma]."""
    vf = vid_frame_hwc.astype(np.float32) / 255.0
    mean_rgb = vf.mean(axis=(0, 1))  # (3,)
    luma = 0.299 * vf[:, :, 0] + 0.587 * vf[:, :, 1] + 0.114 * vf[:, :, 2]
    h, w = luma.shape
    hm, wm = h // 2, w // 2
    quads = np.array(
        [
            luma[:hm, :wm].mean(),
            luma[:hm, wm:].mean(),
            luma[hm:, :wm].mean(),
            luma[hm:, wm:].mean(),
        ],
        dtype=np.float32,
    )
    return np.concatenate([mean_rgb, quads], axis=0).astype(np.float32)


# =============================================================================
# 2. 3D MuJoCo Hidden-Physics Swimmer-v5 + DAVIS-2017 Wrapper
# =============================================================================

class HiddenPhysicsDAVISSwimmer:
    """Official 3D MuJoCo Swimmer-v5 with invisible Tier-3 actuator gear randomization and DAVIS-2017 video."""

    def __init__(
        self,
        clips: list[np.ndarray],
        img_size: int = 64,
        action_repeat: int = 4,
        gear_low: float = 0.35,
        gear_high: float = 2.0,
        seed: int = 0,
    ):
        self.clips = clips
        self.img_size = img_size
        self.action_repeat = action_repeat
        self.gear_low = gear_low
        self.gear_high = gear_high
        self.rng = np.random.default_rng(seed)

        self.env = gym.make("Swimmer-v5", render_mode="rgb_array", width=img_size, height=img_size)
        self.env.reset(seed=seed)
        self.uenv = self.env.unwrapped
        self.act_dim = int(self.env.action_space.shape[0])
        self.base_gear = self.uenv.model.actuator_gear[:, 0].copy()

        self.rgb_renderer = mujoco.Renderer(self.uenv.model, height=img_size, width=img_size)
        self.seg_renderer = mujoco.Renderer(self.uenv.model, height=img_size, width=img_size)
        self.seg_renderer.enable_segmentation_rendering()
        # Mid-body tracking camera (~15% 3D swimmer foreground / ~85% official DAVIS-2017 dynamic video)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = 2  # middle link of 3-link Swimmer-v5
        self.cam.distance = 2.0
        self.cam.elevation = -75.0
        self.cam.azimuth = 90.0

        self.gear_scale = np.ones(self.act_dim, dtype=np.float32)
        self.clip_id = 0
        self.frame_idx = 0
        self.frame_dir = 1

    def render_frame(self, return_raw: bool = False):
        self.rgb_renderer.update_scene(self.uenv.data, camera=self.cam)
        rgb = self.rgb_renderer.render()
        self.seg_renderer.update_scene(self.uenv.data, camera=self.cam)
        seg = self.seg_renderer.render()
        # In MuJoCo Swimmer-v5 segmentation: geom_id == -1 (sky) and geom_id == 0 (floor)
        bg_mask = seg[:, :, 0] <= 0
        clip = self.clips[self.clip_id]
        vid_frame = clip[self.frame_idx % len(clip)]
        out = rgb.copy()
        out[bg_mask] = vid_frame[bg_mask]
        dist_feat = compute_video_distractor_features(vid_frame)
        chw = out.transpose(2, 0, 1)  # (3, 64, 64) uint8
        if return_raw:
            return chw, dist_feat, rgb, out, (~bg_mask).astype(np.uint8)
        return chw, dist_feat

    def joint_angles(self) -> np.ndarray:
        return np.asarray(self.uenv.data.qpos[3:5], dtype=np.float32).copy()

    def set_gear_scale(self, gear_scale: np.ndarray) -> None:
        self.gear_scale = np.asarray(gear_scale, dtype=np.float32).copy()
        self.uenv.model.actuator_gear[:, 0] = self.base_gear * self.gear_scale

    def reset(
        self,
        gear_scale: np.ndarray | None = None,
        clip_id: int | None = None,
        reset_seed: int | None = None,
    ):
        rs = int(self.rng.integers(0, 1_000_000)) if reset_seed is None else int(reset_seed)
        self.env.reset(seed=rs)
        if gear_scale is None:
            gs = self.rng.uniform(self.gear_low, self.gear_high, size=self.act_dim).astype(np.float32)
        else:
            gs = np.asarray(gear_scale, dtype=np.float32)
        self.set_gear_scale(gs)

        self.clip_id = int(self.rng.integers(0, len(self.clips))) if clip_id is None else int(clip_id % len(self.clips))
        self.frame_idx = int(self.rng.integers(0, len(self.clips[self.clip_id])))
        self.frame_dir = int(self.rng.choice([-1, 1]))
        chw, dist_feat = self.render_frame()
        return chw, self.joint_angles(), self.gear_scale.copy(), dist_feat

    def step(self, action: np.ndarray):
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        for _ in range(self.action_repeat):
            self.env.step(a)
        self.frame_idx = (self.frame_idx + self.frame_dir) % len(self.clips[self.clip_id])
        chw, dist_feat = self.render_frame()
        return chw, self.joint_angles(), dist_feat

    def close(self):
        self.rgb_renderer.close()
        self.seg_renderer.close()
        self.env.close()


def collect_swimmer_dataset(
    clips: list[np.ndarray],
    n_eps: int,
    ep_len: int,
    seed: int,
    save_samples: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    env = HiddenPhysicsDAVISSwimmer(clips=clips, img_size=64, action_repeat=4, seed=seed)
    rng = np.random.default_rng(seed)
    T = ep_len + 1
    obs = np.zeros((n_eps, T, 3, 64, 64), dtype=np.uint8)
    acts = np.zeros((n_eps, ep_len, 2), dtype=np.float32)
    qpos = np.zeros((n_eps, T, 2), dtype=np.float32)
    gears = np.zeros((n_eps, 2), dtype=np.float32)
    dists = np.zeros((n_eps, T, 7), dtype=np.float32)

    sample_raw, sample_comp, sample_mask, sample_gears, sample_qpos = [], [], [], [], []
    sample_eps = set(np.linspace(0, n_eps - 1, save_samples, dtype=int).tolist()) if save_samples > 0 else set()

    for ep in range(n_eps):
        fr, qp, gs, df = env.reset()
        obs[ep, 0] = fr
        qpos[ep, 0] = qp
        gears[ep] = gs
        dists[ep, 0] = df
        # Smooth Markov AR(1) exploration: unpredictable future actions + persistent joint excitation
        a_prev = np.zeros(2, dtype=np.float32)
        for t in range(ep_len):
            a = np.clip(0.50 * a_prev + rng.uniform(-0.85, 0.85, 2), -1.0, 1.0).astype(np.float32)
            a_prev = a
            fr, qp, df = env.step(a)
            acts[ep, t] = a
            obs[ep, t + 1] = fr
            qpos[ep, t + 1] = qp
            dists[ep, t + 1] = df
            if ep in sample_eps and t == ep_len // 2:
                _, _, raw_rgb, comp_rgb, fg_mask = env.render_frame(return_raw=True)
                sample_raw.append(raw_rgb)
                sample_comp.append(comp_rgb)
                sample_mask.append(fg_mask)
                sample_gears.append(gs.copy())
                sample_qpos.append(qp.copy())
    env.close()

    data = {"obs": obs, "actions": acts, "qpos": qpos, "gears": gears, "dists": dists}
    samples = None
    if save_samples > 0 and len(sample_raw) > 0:
        samples = {
            "raw_rgb": np.stack(sample_raw, axis=0),
            "davis_rgb": np.stack(sample_comp, axis=0),
            "fg_mask": np.stack(sample_mask, axis=0),
            "gear_scale": np.stack(sample_gears, axis=0),
            "qpos_joints": np.stack(sample_qpos, axis=0),
        }
    return data, samples


# =============================================================================
# 3. Matched Backbone Components (No BatchNorm -> safe with freeze_params)
# =============================================================================

class ConvEncoder64(nn.Module):
    def __init__(self, in_channels: int = 3, latent_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return self.net(x)


class BeliefGRU(nn.Module):
    def __init__(self, d_y: int, d_a: int, d_b: int):
        super().__init__()
        self.d_a = d_a
        self.d_b = d_b
        self.gru = nn.GRU(d_y + d_a, d_b, batch_first=True)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        """Maps y_seq (B, L, d_y) and a_seq (B, L-1, d_a) -> b_seq (B, L, d_b)."""
        B, L, _ = y_seq.shape
        z0 = torch.zeros(B, 1, self.d_a, device=y_seq.device, dtype=y_seq.dtype)
        a_in = torch.cat([z0, a_seq], dim=1) if L > 1 else z0
        out, _ = self.gru(torch.cat([y_seq, a_in], dim=-1))
        return out

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        """Maps y_hist (B, L, d_y) and a_hist (B, L-1, d_a) -> final belief b_{L-1} (B, d_b)."""
        return self.forward_seq(y_hist, a_hist)[:, -1]


class ResidualMLPPredictor(nn.Module):
    def __init__(self, d_state: int, d_a: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_state + d_a, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_state),
        )

    def forward(self, state: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return state + self.net(torch.cat([state, a], dim=-1))


class EppsPulleySIGReg(nn.Module):
    """Standard Epps-Pulley Sketching Isotropic Gaussian Regularizer (LeWM)."""

    def __init__(self, n_proj: int = 64):
        super().__init__()
        self.n_proj = n_proj
        t = torch.linspace(0.2, 2.5, 11)
        self.register_buffer("t_grid", t)
        self.register_buffer("gauss_cf", torch.exp(-0.5 * t * t))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, D = z.shape
        dirs = torch.randn(D, self.n_proj, device=z.device, dtype=z.dtype)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-6)
        proj = z @ dirs  # (B, n_proj)
        # (B, n_proj, n_t)
        pt = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        ecf_real = torch.cos(pt).mean(dim=0)
        ecf_imag = torch.sin(pt).mean(dim=0)
        diff2 = (ecf_real - self.gauss_cf.view(1, -1)).pow(2) + ecf_imag.pow(2)
        return diff2.mean() * B


# =============================================================================
# 4. Four Matched World Model Methods
# =============================================================================

class RNNLeWMModel(nn.Module):
    """Baseline 1: RNN-LeWM (SIGReg) — recurrent belief JEPA with Epps-Pulley SIGReg."""

    name = "RNN-LeWM (SIGReg)"
    is_recurrent = True

    def __init__(self, act_dim: int = 2, d_y: int = 32, d_b: int = 48):
        super().__init__()
        self.d_y = d_y
        self.d_b = d_b
        self.obs_enc = ConvEncoder64(in_channels=3, latent_dim=d_y)
        self.belief_enc = BeliefGRU(d_y=d_y, d_a=act_dim, d_b=d_b)
        self.dyn_pred = ResidualMLPPredictor(d_state=d_b, d_a=act_dim)
        self.sigreg = EppsPulleySIGReg()

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor, t_anchor: int, ib_scale: float = 1.0):
        B, T = x_seq.shape[:2]
        H = (T - 1) - t_anchor
        y_all = self.obs_enc(x_seq.flatten(0, 1)).reshape(B, T, self.d_y)
        b_all = self.belief_enc.forward_seq(y_all, a_seq)  # (B, T, d_b)
        b_hat = b_all[:, t_anchor]
        lp = x_seq.new_zeros((), dtype=torch.float32)
        for k in range(H):
            b_hat = self.dyn_pred(b_hat, a_seq[:, t_anchor + k])
            lp = lp + (b_hat - b_all[:, t_anchor + 1 + k]).pow(2).sum(-1).mean() / H
        reg = self.sigreg(b_all[:, t_anchor])
        return lp + 0.1 * reg, {"loss_pred": lp.detach(), "sigreg": reg.detach()}

    @torch.no_grad()
    def encode_sequence(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T = x_seq.shape[:2]
        y_all = self.obs_enc(x_seq.flatten(0, 1)).reshape(B, T, self.d_y)
        b_all = self.belief_enc.forward_seq(y_all, a_seq)
        return b_all, b_all  # (state_repr, target_repr)

    @torch.no_grad()
    def rollout_state(self, state: torch.Tensor, a_fut: torch.Tensor) -> torch.Tensor:
        b = state
        for k in range(a_fut.shape[1]):
            b = self.dyn_pred(b, a_fut[:, k])
        return b

    @torch.no_grad()
    def encode_goal(self, x_goal: torch.Tensor) -> torch.Tensor:
        # Stationary goal sequence (6 identical frames, zero actions)
        y_g = self.obs_enc(x_goal)  # (1, d_y)
        y_seq = y_g.unsqueeze(1).expand(-1, 6, -1)
        a_zero = torch.zeros(y_g.size(0), 5, 2, device=y_g.device, dtype=y_g.dtype)
        return self.belief_enc(y_seq, a_zero)


class NaiveRecACEModel(nn.Module):
    """Baseline 2: Naive-Rec-ACE — counterfactual ACE targeting recurrent beliefs b_{t+k} (History-Leakage!)."""

    name = "Naive-Rec-ACE"
    is_recurrent = True

    def __init__(self, act_dim: int = 2, d_y: int = 32, d_b: int = 48, n_neg: int = 63):
        super().__init__()
        self.d_y = d_y
        self.d_b = d_b
        self.n_neg = n_neg
        self.obs_enc = ConvEncoder64(in_channels=3, latent_dim=d_y)
        self.belief_enc = BeliefGRU(d_y=d_y, d_a=act_dim, d_b=d_b)
        self.dyn_pred = ResidualMLPPredictor(d_state=d_b, d_a=act_dim)
        self.tau, self.beta_b = scale_hyperparams(d_b)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor, t_anchor: int, ib_scale: float = 1.0):
        B, T = x_seq.shape[:2]
        H = (T - 1) - t_anchor
        y_all = self.obs_enc(x_seq.flatten(0, 1)).reshape(B, T, self.d_y)
        b_all = self.belief_enc.forward_seq(y_all, a_seq)  # (B, T, d_b)
        b_t = b_all[:, t_anchor]
        b_fut = b_all[:, t_anchor + 1 :]  # (B, H, d_b) — LEAKS a_{t:t+H-1}!
        a_fut = a_seq[:, t_anchor:]

        sb = 0.08 * ib_scale
        b_t_tilde = b_t + sb * torch.randn_like(b_t) if sb > 0 else b_t
        b_fut_tilde = b_fut + sb * torch.randn_like(b_fut) if sb > 0 else b_fut

        # 1. Forward predictor on detached beliefs
        b_hat = b_t_tilde.detach()
        loss_pred = y_all.new_zeros(())
        for k in range(H):
            b_hat = self.dyn_pred(b_hat, a_fut[:, k])
            loss_pred = loss_pred + (b_hat - b_fut[:, k].detach()).pow(2).sum(-1).mean() / H

        # 2. Counterfactual InfoNCE targeting recurrent beliefs b_{t+k}
        K = self.n_neg
        with freeze_params(self.dyn_pred):
            offset = torch.randint(1, B, (B, K), device=a_seq.device)
            neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
            a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)
            b_r = b_t_tilde.unsqueeze(1).expand(B, 1 + K, self.d_b)
            loss_cf = y_all.new_zeros(())
            loss_anc = y_all.new_zeros(())
            tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
            for k in range(H):
                b_r = self.dyn_pred(
                    b_r.reshape(B * (1 + K), self.d_b),
                    a_all[:, :, k].reshape(B * (1 + K), -1),
                ).reshape(B, 1 + K, self.d_b)
                err = -(b_r - b_fut_tilde[:, k : k + 1]).pow(2).sum(-1) / self.tau
                loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                loss_anc = loss_anc + (b_r[:, 0] - b_fut[:, k]).pow(2).sum(-1).mean() / H

        g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
        rate = b_t.pow(2).sum(-1).mean() + b_fut.pow(2).sum(-1).mean()
        loss_enc = loss_cf + (0.05 * g) * loss_anc + (0.5 * self.beta_b * g) * rate
        return loss_pred + loss_enc, {"loss_pred": loss_pred.detach(), "loss_cf": loss_cf.detach(), "gate": g.detach()}

    @torch.no_grad()
    def encode_sequence(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T = x_seq.shape[:2]
        y_all = self.obs_enc(x_seq.flatten(0, 1)).reshape(B, T, self.d_y)
        b_all = self.belief_enc.forward_seq(y_all, a_seq)
        return b_all, b_all

    @torch.no_grad()
    def rollout_state(self, state: torch.Tensor, a_fut: torch.Tensor) -> torch.Tensor:
        b = state
        for k in range(a_fut.shape[1]):
            b = self.dyn_pred(b, a_fut[:, k])
        return b

    @torch.no_grad()
    def encode_goal(self, x_goal: torch.Tensor) -> torch.Tensor:
        y_g = self.obs_enc(x_goal)
        y_seq = y_g.unsqueeze(1).expand(-1, 6, -1)
        a_zero = torch.zeros(y_g.size(0), 5, 2, device=y_g.device, dtype=y_g.dtype)
        return self.belief_enc(y_seq, a_zero)


class MemlessACEModel(nn.Module):
    """Baseline 3: Memless-ACE (2-frame stack) — memoryless counterfactual ACE (o_{t-1}, o_t) -> (o_{t+k-1}, o_{t+k})."""

    name = "Memless-ACE (2-frame)"
    is_recurrent = False

    def __init__(self, act_dim: int = 2, d_z: int = 48, n_neg: int = 63):
        super().__init__()
        self.d_z = d_z
        self.n_neg = n_neg
        self.obs_enc = ConvEncoder64(in_channels=6, latent_dim=d_z)
        self.dyn_pred = ResidualMLPPredictor(d_state=d_z, d_a=act_dim)
        self.tau, self.beta_z = scale_hyperparams(d_z)

    @staticmethod
    def _stack2(x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, 3, H, W) -> (B, T, 6, H, W) with [x_{t-1}, x_t] (x_0 duplicated at t=0)
        x_prev = torch.cat([x_seq[:, :1], x_seq[:, :-1]], dim=1)
        return torch.cat([x_prev, x_seq], dim=2)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor, t_anchor: int, ib_scale: float = 1.0):
        B, T = x_seq.shape[:2]
        H = (T - 1) - t_anchor
        x2 = self._stack2(x_seq[:, t_anchor - 1 :])  # slice from t_anchor-1 so x2[:, 1] is [x_{t_anchor-1}, x_{t_anchor}]
        x_win = x2[:, 1:]  # (B, H+1, 6, 64, 64)
        a_fut = a_seq[:, t_anchor:]  # (B, H, A)

        z_win = self.obs_enc(x_win.flatten(0, 1)).reshape(B, H + 1, self.d_z)
        sz = 0.08 * ib_scale
        z_tilde = z_win + sz * torch.randn_like(z_win) if sz > 0 else z_win

        z_hat = z_tilde[:, 0].detach()
        loss_pred = z_win.new_zeros(())
        for k in range(H):
            z_hat = self.dyn_pred(z_hat, a_fut[:, k])
            loss_pred = loss_pred + (z_hat - z_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H

        K = self.n_neg
        with freeze_params(self.dyn_pred):
            offset = torch.randint(1, B, (B, K), device=a_seq.device)
            neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
            a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)
            z_r = z_tilde[:, 0].unsqueeze(1).expand(B, 1 + K, self.d_z)
            loss_cf = z_win.new_zeros(())
            loss_anc = z_win.new_zeros(())
            tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
            for k in range(H):
                z_r = self.dyn_pred(
                    z_r.reshape(B * (1 + K), self.d_z),
                    a_all[:, :, k].reshape(B * (1 + K), -1),
                ).reshape(B, 1 + K, self.d_z)
                err = -(z_r - z_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / self.tau
                loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                loss_anc = loss_anc + (z_r[:, 0] - z_win[:, k + 1]).pow(2).sum(-1).mean() / H

        g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
        rate = z_win[:, 0].pow(2).sum(-1).mean()
        loss_enc = loss_cf + (0.05 * g) * loss_anc + (self.beta_z * g) * rate
        return loss_pred + loss_enc, {"loss_pred": loss_pred.detach(), "loss_cf": loss_cf.detach(), "gate": g.detach()}

    @torch.no_grad()
    def encode_sequence(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T = x_seq.shape[:2]
        x2 = self._stack2(x_seq)
        z_all = self.obs_enc(x2.flatten(0, 1)).reshape(B, T, self.d_z)
        return z_all, z_all

    @torch.no_grad()
    def rollout_state(self, state: torch.Tensor, a_fut: torch.Tensor) -> torch.Tensor:
        z = state
        for k in range(a_fut.shape[1]):
            z = self.dyn_pred(z, a_fut[:, k])
        return z

    @torch.no_grad()
    def encode_goal(self, x_goal: torch.Tensor) -> torch.Tensor:
        x2 = torch.cat([x_goal, x_goal], dim=1)
        return self.obs_enc(x2)


class BACEJEPAModel(nn.Module):
    """Ours: BACE-JEPA — Asymmetric belief-to-action-free-observation counterfactual JEPA via `bace_jepa_loss`."""

    name = "BACE-JEPA (Ours)"
    is_recurrent = True

    def __init__(self, act_dim: int = 2, d_y: int = 32, d_b: int = 48, n_neg: int = 63):
        super().__init__()
        self.d_y = d_y
        self.d_b = d_b
        self.n_neg = n_neg
        self.obs_enc = ConvEncoder64(in_channels=3, latent_dim=d_y)
        self.belief_enc = BeliefGRU(d_y=d_y, d_a=act_dim, d_b=d_b)
        self.dyn_pred = ResidualMLPPredictor(d_state=d_b, d_a=act_dim)
        self.obs_readout = nn.Linear(d_b, d_y)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor, t_anchor: int, ib_scale: float = 1.0):
        return bace_jepa_loss(
            obs_enc=self.obs_enc,
            belief_enc=self.belief_enc,
            dyn_pred=self.dyn_pred,
            obs_readout=self.obs_readout,
            x_seq=x_seq,
            a_seq=a_seq,
            t_anchor=t_anchor,
            n_neg=self.n_neg,
            ib_scale=ib_scale,
        )

    @torch.no_grad()
    def encode_sequence(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T = x_seq.shape[:2]
        y_all = self.obs_enc(x_seq.flatten(0, 1)).reshape(B, T, self.d_y)
        b_all = self.belief_enc.forward_seq(y_all, a_seq)
        return b_all, y_all  # state_repr = belief b_t, target_repr = action-free obs latent y_t

    @torch.no_grad()
    def rollout_state(self, state: torch.Tensor, a_fut: torch.Tensor) -> torch.Tensor:
        b = state
        for k in range(a_fut.shape[1]):
            b = self.dyn_pred(b, a_fut[:, k])
        return self.obs_readout(b)

    @torch.no_grad()
    def encode_goal(self, x_goal: torch.Tensor) -> torch.Tensor:
        return self.obs_enc(x_goal)


# =============================================================================
# 5. Probes, Multi-Step Rollout, and Zero-Shot Adaptive CEM MPC
# =============================================================================

def fit_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float = 1.0) -> np.ndarray:
    X1 = np.concatenate([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)], axis=1)
    A = X1.T @ X1 + lam * np.eye(X1.shape[1], dtype=np.float32)
    A[-1, -1] -= lam  # don't regularize intercept
    W = np.linalg.solve(A, X1.T @ Y_tr)
    return W


def eval_ridge_r2(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray, lam: float = 1.0) -> float:
    W = fit_ridge(X_tr, Y_tr, lam=lam)
    X1_te = np.concatenate([X_te, np.ones((len(X_te), 1), dtype=np.float32)], axis=1)
    pred = X1_te @ W
    ss_res = float(np.sum((pred - Y_te) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-8))


def eval_mlp_probe_r2(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    device: torch.device,
    seed: int = 0,
    steps: int = 350,
) -> float:
    """2-layer MLP probe for nonlinearly encoded Tier-3 hidden physics (gear_scale)."""
    g = torch.Generator().manual_seed(seed + 1000)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    ytr = torch.from_numpy(Y_tr.astype(np.float32)).to(device)
    xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(device)

    torch.manual_seed(seed + 1000)
    mlp = nn.Sequential(
        nn.Linear(X_tr.shape[1], 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Linear(64, Y_tr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    N = len(xtr)
    bs = min(256, N)
    mlp.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (bs,), generator=g).to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(mlp(xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        sched.step()

    mlp.eval()
    with torch.no_grad():
        pred = mlp(xte).cpu().numpy()
    ss_res = float(np.sum((pred - Y_te) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-8))


@torch.no_grad()
def encode_dataset(model: nn.Module, data: dict[str, np.ndarray], device: torch.device, bs: int = 32):
    model.eval()
    N = len(data["obs"])
    states_list, targets_list = [], []
    for i in range(0, N, bs):
        xb = torch.from_numpy(data["obs"][i : i + bs]).to(device)
        ab = torch.from_numpy(data["actions"][i : i + bs]).to(device)
        s_seq, t_seq = model.encode_sequence(xb, ab)
        states_list.append(s_seq.cpu().numpy())
        targets_list.append(t_seq.cpu().numpy())
    return np.concatenate(states_list, axis=0), np.concatenate(targets_list, axis=0)


@torch.no_grad()
def eval_multistep_rollout_r2(
    model: nn.Module,
    tr_data: dict[str, np.ndarray],
    te_data: dict[str, np.ndarray],
    tr_target: np.ndarray,
    te_state: np.ndarray,
    device: torch.device,
    horizon: int = 4,
    t_start: int = 12,
) -> float:
    """
    Open-loop H-step latent rollout R^2 decoded to future 3D joint angles qpos[3:5].
    Fits a linear ridge readout from the model's target representation to qpos[3:5] on train,
    rolls out open-loop for H steps on held-out test episodes, and measures R^2 against true qpos_{t+H}[3:5].
    """
    model.eval()
    T = tr_data["obs"].shape[1]
    t_end = T - horizon  # exclusive
    # Fit readout on train target representations across [t_start, T)
    W_pose = fit_ridge(
        tr_target[:, t_start:, :].reshape(-1, tr_target.shape[-1]),
        tr_data["qpos"][:, t_start:, :].reshape(-1, 2),
        lam=1e-2,
    )

    preds, trues = [], []
    N_te = len(te_data["obs"])
    for t in range(t_start, t_end):
        s_t = torch.from_numpy(te_state[:, t, :]).to(device)
        a_fut = torch.from_numpy(te_data["actions"][:, t : t + horizon, :]).to(device)
        pred_lat = model.rollout_state(s_t, a_fut).cpu().numpy()
        X1 = np.concatenate([pred_lat, np.ones((N_te, 1), dtype=np.float32)], axis=1)
        preds.append(X1 @ W_pose)
        trues.append(te_data["qpos"][:, t + horizon, :])
    pred_all = np.concatenate(preds, axis=0)
    true_all = np.concatenate(trues, axis=0)
    ss_res = float(np.sum((pred_all - true_all) ** 2))
    ss_tot = float(np.sum((true_all - true_all.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-8))


@torch.no_grad()
def eval_adaptive_cem_mpc(
    model: nn.Module,
    test_clips: list[np.ndarray],
    device: torch.device,
    n_eps: int = 16,
    warmup_steps: int = 6,
    control_steps: int = 10,
    horizon: int = 4,
    n_cand: int = 64,
    n_elites: int = 12,
    n_iters: int = 4,
    seed: int = 777,
) -> float:
    """
    Zero-shot adaptive closed-loop 3D visual CEM MPC on held-out Swimmer-v5 episodes with:
      - unknown hidden `gear_scale ~ Uniform[0.35, 2.0]^2`,
      - unseen DAVIS-2017 dynamic videos (`test_clips`),
      - 6-step belief warmup followed by 10 closed-loop CEM steps to reach a random target
        3D joint configuration rendered under a DIFFERENT unseen DAVIS-2017 video clip!
    Returns mean final joint angle L2 error ||qpos_final[3:5] - qpos_goal[3:5]||_2 in radians (lower is better).
    """
    model.eval()
    env = HiddenPhysicsDAVISSwimmer(clips=test_clips, img_size=64, action_repeat=4, seed=seed)
    g_env = HiddenPhysicsDAVISSwimmer(clips=test_clips, img_size=64, action_repeat=4, seed=seed + 5000)
    rng = np.random.default_rng(seed)
    errs = []

    for ep in range(n_eps):
        ep_seed = seed * 100 + ep
        ep_rng = np.random.default_rng(ep_seed)
        gear_scale = ep_rng.uniform(0.35, 2.0, size=2).astype(np.float32)
        clip_main = int(ep_rng.integers(0, len(test_clips)))
        clip_goal = (clip_main + 1 + int(ep_rng.integers(0, max(1, len(test_clips) - 1)))) % len(test_clips)

        fr, qp, _, _ = env.reset(gear_scale=gear_scale, clip_id=clip_main, reset_seed=ep_seed)
        obs_hist = [fr]
        act_hist = []

        # 1. 6-step belief warmup (smooth Markov excitation so hidden gear_scale is observable from history)
        a_prev = np.zeros(2, dtype=np.float32)
        for _ in range(warmup_steps):
            a = np.clip(0.50 * a_prev + ep_rng.uniform(-0.85, 0.85, 2), -1.0, 1.0).astype(np.float32)
            a_prev = a
            fr, qp, _ = env.step(a)
            obs_hist.append(fr)
            act_hist.append(a)

        # 2. Generate reachable visual goal 6 steps from current state under a DIFFERENT unseen DAVIS clip
        g_env.reset(gear_scale=gear_scale, clip_id=clip_goal, reset_seed=ep_seed)
        g_env.uenv.data.qpos[:] = env.uenv.data.qpos[:]
        g_env.uenv.data.qvel[:] = env.uenv.data.qvel[:]
        mujoco.mj_forward(g_env.uenv.model, g_env.uenv.data)
        for _ in range(6):
            ga = ep_rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            g_fr, g_qp, _ = g_env.step(ga)
        goal_qpos = g_qp.copy()
        goal_lat = model.encode_goal(torch.from_numpy(g_fr[None]).to(device))  # (1, D_target)

        # 3. Closed-loop visual CEM MPC (10 steps)
        for _ in range(control_steps):
            if model.is_recurrent:
                x_seq_t = torch.from_numpy(np.stack(obs_hist, axis=0)[None]).to(device)  # (1, L, 3, 64, 64)
                a_seq_t = torch.from_numpy(np.stack(act_hist, axis=0)[None]).to(device)  # (1, L-1, 2)
                s_seq, _ = model.encode_sequence(x_seq_t, a_seq_t)
                cur_state = s_seq[:, -1]  # (1, d_b)
            else:
                x2 = np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0)[None]  # (1, 6, 64, 64)
                cur_state = model.obs_enc(torch.from_numpy(x2).to(device))  # (1, d_z)

            mean = torch.zeros(horizon, 2, device=device)
            std = torch.ones(horizon, 2, device=device) * 0.75
            for _ in range(n_iters):
                noise = torch.randn(n_cand, horizon, 2, device=device)
                cand = (mean[None] + std[None] * noise).clamp(-1.0, 1.0)
                sr = cur_state.expand(n_cand, -1)
                pred_lat = model.rollout_state(sr, cand)  # (n_cand, D_target)
                cost = (pred_lat - goal_lat).pow(2).sum(dim=-1)
                elite = cand[cost.topk(n_elites, largest=False).indices]
                mean = elite.mean(dim=0)
                std = elite.std(dim=0).clamp(0.08, 1.0)

            a_exec = mean[0].cpu().numpy().astype(np.float32)
            fr, qp, _ = env.step(a_exec)
            obs_hist.append(fr)
            act_hist.append(a_exec)

        errs.append(float(np.linalg.norm(qp - goal_qpos)))

    env.close()
    g_env.close()
    return float(np.mean(errs))


# =============================================================================
# 6. Training & Evaluation Loop
# =============================================================================

def train_one_model(
    model: nn.Module,
    tr_data: dict[str, np.ndarray],
    device: torch.device,
    seed: int,
    n_steps: int = 800,
    batch_size: int = 48,
    horizon: int = 3,
    lr: float = 8e-4,
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)

    obs_t = torch.from_numpy(tr_data["obs"])
    act_t = torch.from_numpy(tr_data["actions"])
    n_eps, T = obs_t.shape[:2]

    # Fixed window length T_win = L + horizon avoids MPS Metal kernel recompilation
    L = 10
    T_win = L + horizon
    t_anchor = L - 1
    max_start = T - T_win

    t0 = time.perf_counter()
    model.train()
    for step in range(1, n_steps + 1):
        ep_idx = rng.integers(0, n_eps, size=batch_size)
        t_starts = rng.integers(0, max_start + 1, size=batch_size)

        t_obs_grid = t_starts[:, None] + np.arange(T_win)[None, :]
        t_act_grid = t_starts[:, None] + np.arange(T_win - 1)[None, :]
        xb = obs_t[ep_idx[:, None], t_obs_grid].to(device).float() / 255.0
        ab = act_t[ep_idx[:, None], t_act_grid].to(device)

        ib_scale = min(1.0, step / 80.0)
        opt.zero_grad(set_to_none=True)
        loss, _ = model.compute_loss(xb, ab, t_anchor=t_anchor, ib_scale=ib_scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def evaluate_one_model(
    model: nn.Module,
    tr_data: dict[str, np.ndarray],
    te_data: dict[str, np.ndarray],
    test_clips: list[np.ndarray],
    device: torch.device,
    seed: int,
    horizon: int = 4,
    mpc_eps: int = 16,
) -> dict[str, float]:
    tr_state, tr_target = encode_dataset(model, tr_data, device)
    te_state, te_target = encode_dataset(model, te_data, device)

    # Probe across post-warmup timesteps t in [12, 22]
    t0, t1 = 12, 22
    X_tr = tr_state[:, t0:t1, :].reshape(-1, tr_state.shape[-1])
    X_te = te_state[:, t0:t1, :].reshape(-1, te_state.shape[-1])
    T_tr = tr_target[:, t0:t1, :].reshape(-1, tr_target.shape[-1])
    T_te = te_target[:, t0:t1, :].reshape(-1, te_target.shape[-1])

    Y_pose_tr = tr_data["qpos"][:, t0:t1, :].reshape(-1, 2)
    Y_pose_te = te_data["qpos"][:, t0:t1, :].reshape(-1, 2)

    Y_phys_tr = np.repeat(tr_data["gears"][:, None, :], t1 - t0, axis=1).reshape(-1, 2)
    Y_phys_te = np.repeat(te_data["gears"][:, None, :], t1 - t0, axis=1).reshape(-1, 2)

    Y_dist_tr = tr_data["dists"][:, t0:t1, :].reshape(-1, 7)
    Y_dist_te = te_data["dists"][:, t0:t1, :].reshape(-1, 7)

    Y_act_tr = tr_data["actions"][:, t0 - 1 : t1 - 1, :].reshape(-1, 2)
    Y_act_te = te_data["actions"][:, t0 - 1 : t1 - 1, :].reshape(-1, 2)

    pose_r2 = eval_ridge_r2(X_tr, Y_pose_tr, X_te, Y_pose_te)
    phys_r2_lin = eval_ridge_r2(X_tr, Y_phys_tr, X_te, Y_phys_te)
    phys_r2_mlp = eval_mlp_probe_r2(X_tr, Y_phys_tr, X_te, Y_phys_te, device=device, seed=seed)
    dist_r2 = eval_ridge_r2(X_tr, Y_dist_tr, X_te, Y_dist_te)
    target_act_leak_r2 = eval_ridge_r2(T_tr, Y_act_tr, T_te, Y_act_te)
    belief_act_leak_r2 = eval_ridge_r2(X_tr, Y_act_tr, X_te, Y_act_te)

    rollout_r2 = eval_multistep_rollout_r2(
        model=model,
        tr_data=tr_data,
        te_data=te_data,
        tr_target=tr_target,
        te_state=te_state,
        device=device,
        horizon=horizon,
        t_start=t0,
    )
    mpc_err = eval_adaptive_cem_mpc(
        model=model,
        test_clips=test_clips,
        device=device,
        n_eps=mpc_eps,
        warmup_steps=6,
        control_steps=10,
        horizon=horizon,
        seed=777 + seed * 31,
    )
    return {
        "pose_r2": pose_r2,
        "phys_r2_lin": phys_r2_lin,
        "phys_r2_mlp": phys_r2_mlp,
        "dist_r2": dist_r2,
        "act_leak_target_r2": target_act_leak_r2,
        "act_leak_belief_r2": belief_act_leak_r2,
        "rollout_r2": rollout_r2,
        "mpc_err": mpc_err,
    }


def welch_p(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    _, p = stats.ttest_ind(a, b, equal_var=False)
    return float(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=240)
    parser.add_argument("--n-test", type=int, default=60)
    parser.add_argument("--ep-len", type=int, default=26)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--mpc-eps", type=int, default=16)
    parser.add_argument("--only-method", type=str, default=None)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "results" / "exp3_mujoco_hidden_physics.json",
    )
    parser.add_argument(
        "--out-samples",
        type=Path,
        default=REPO_ROOT / "results" / "exp3_davis_swimmer_samples.npz",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"=== Experiment 3: 3D MuJoCo Hidden-Physics Swimmer-v5 + Official DAVIS-2017 (device={device}) ===", flush=True)

    clips = load_davis2017_clips()
    train_clips = clips[:14]
    test_clips = clips[14:]
    print(f"Loaded {len(clips)} official DAVIS-2017 clips -> {len(train_clips)} train / {len(test_clips)} unseen test+MPC clips.", flush=True)

    t0 = time.perf_counter()
    tr_data, _ = collect_swimmer_dataset(train_clips, n_eps=args.n_train, ep_len=args.ep_len, seed=100, save_samples=0)
    te_data, samples = collect_swimmer_dataset(test_clips, n_eps=args.n_test, ep_len=args.ep_len, seed=200, save_samples=4)
    print(f"Collected {args.n_train} train + {args.n_test} test episodes (ep_len={args.ep_len}, ar=4) in {time.perf_counter() - t0:.1f}s.", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if samples is not None:
        np.savez_compressed(args.out_samples, **samples)
        print(f"Saved 4 sample DAVIS-2017 3D Swimmer frames to {args.out_samples}", flush=True)

    n_neg = args.batch_size - 1
    methods = [
        ("RNN-LeWM (SIGReg)", lambda: RNNLeWMModel(act_dim=2, d_y=32, d_b=48)),
        ("Naive-Rec-ACE", lambda: NaiveRecACEModel(act_dim=2, d_y=32, d_b=48, n_neg=n_neg)),
        ("Memless-ACE (2-frame)", lambda: MemlessACEModel(act_dim=2, d_z=48, n_neg=n_neg)),
        ("BACE-JEPA (Ours)", lambda: BACEJEPAModel(act_dim=2, d_y=32, d_b=48, n_neg=n_neg)),
    ]
    if args.only_method:
        methods = [m for m in methods if args.only_method.lower() in m[0].lower()]

    metric_keys = [
        "pose_r2",
        "phys_r2_lin",
        "phys_r2_mlp",
        "dist_r2",
        "act_leak_target_r2",
        "act_leak_belief_r2",
        "rollout_r2",
        "mpc_err",
        "train_sec",
    ]

    results = {
        "config": {
            "env": "Swimmer-v5",
            "img_size": 64,
            "action_repeat": 4,
            "ep_len": args.ep_len,
            "n_train": args.n_train,
            "n_test": args.n_test,
            "gear_scale_range": [0.35, 2.0],
            "n_davis_train_clips": len(train_clips),
            "n_davis_test_clips": len(test_clips),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "horizon": args.horizon,
            "mpc_eps": args.mpc_eps,
            "seeds": args.seeds,
            "device": str(device),
        },
        "methods": {},
        "welch_p_vs_bace_jepa": {},
    }

    for mname, make_fn in methods:
        rows = []
        print(f"\n--- Running {mname} across seeds {args.seeds} ---", flush=True)
        for s in args.seeds:
            model = make_fn()
            train_sec = train_one_model(
                model=model,
                tr_data=tr_data,
                device=device,
                seed=s,
                n_steps=args.steps,
                batch_size=args.batch_size,
                horizon=args.horizon,
            )
            metrics = evaluate_one_model(
                model=model,
                tr_data=tr_data,
                te_data=te_data,
                test_clips=test_clips,
                device=device,
                seed=s,
                horizon=args.horizon,
                mpc_eps=args.mpc_eps,
            )
            row = {"seed": s, **metrics, "train_sec": round(train_sec, 1)}
            rows.append(row)
            print(
                f"  [{mname} | s={s}] Pose={row['pose_r2']:.3f} | Phys(lin/mlp)={row['phys_r2_lin']:.3f}/{row['phys_r2_mlp']:.3f} | "
                f"Dist={row['dist_r2']:.3f} | ActLeak(tgt/bel)={row['act_leak_target_r2']:.3f}/{row['act_leak_belief_r2']:.3f} | "
                f"Roll(H={args.horizon})={row['rollout_r2']:.3f} | MPC={row['mpc_err']:.3f} rad [{train_sec:.1f}s]",
                flush=True,
            )

        summary = {}
        for k in metric_keys:
            vals = [r[k] for r in rows]
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        results["methods"][mname] = {"rows": rows, "summary": summary}
        args.out_json.write_text(json.dumps(results, indent=2))
        print(
            f"==> {mname} ({len(args.seeds)}s): "
            f"Pose={summary['pose_r2']['mean']:.3f}±{summary['pose_r2']['std']:.3f} | "
            f"Phys(lin)={summary['phys_r2_lin']['mean']:.3f}±{summary['phys_r2_lin']['std']:.3f} | "
            f"Phys(mlp)={summary['phys_r2_mlp']['mean']:.3f}±{summary['phys_r2_mlp']['std']:.3f} | "
            f"Dist={summary['dist_r2']['mean']:.3f}±{summary['dist_r2']['std']:.3f} | "
            f"ActLeak(tgt)={summary['act_leak_target_r2']['mean']:.3f}±{summary['act_leak_target_r2']['std']:.3f} | "
            f"Roll={summary['rollout_r2']['mean']:.3f}±{summary['rollout_r2']['std']:.3f} | "
            f"MPC={summary['mpc_err']['mean']:.3f}±{summary['mpc_err']['std']:.3f}",
            flush=True,
        )

    # Compute Welch's t-test p-values comparing BACE-JEPA vs each baseline
    if "BACE-JEPA (Ours)" in results["methods"] and len(args.seeds) >= 2:
        bace_rows = results["methods"]["BACE-JEPA (Ours)"]["rows"]
        for mname, _ in methods:
            if mname == "BACE-JEPA (Ours)":
                continue
            other_rows = results["methods"][mname]["rows"]
            results["welch_p_vs_bace_jepa"][mname] = {
                k: welch_p([r[k] for r in bace_rows], [r[k] for r in other_rows])
                for k in metric_keys
                if k != "train_sec"
            }
        args.out_json.write_text(json.dumps(results, indent=2))

        print("\n=== Welch's t-test p-values (BACE-JEPA vs Baselines) ===", flush=True)
        for mname, pdict in results["welch_p_vs_bace_jepa"].items():
            print(
                f"  vs {mname:22s}: Pose p={pdict['pose_r2']:.4g} | Phys(lin) p={pdict['phys_r2_lin']:.4g} | "
                f"Phys(mlp) p={pdict['phys_r2_mlp']:.4g} | Dist p={pdict['dist_r2']:.4g} | "
                f"ActLeak(tgt) p={pdict['act_leak_target_r2']:.4g} | Roll p={pdict['rollout_r2']:.4g} | "
                f"MPC p={pdict['mpc_err']:.4g}",
                flush=True,
            )

    print(f"\nSaved full results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

"""
Experiment 2: 3-Seed Converged 32x32 RGB Visual Hidden-Physics + Opaque Pillar Occlusion
+ Large Visual Distractor Arena (Apple Silicon MPS).

Compares 4 matched methods (ConvEncoder32 + BeliefGRU + ResidualPredictors) across 3 seeds [0, 1, 2]:
  1. RNN-LeWM (SIGReg)  : Recurrent forward JEPA + VICReg/SIGReg variance-covariance reg
  2. Naive-Rec-ACE      : Symmetric b_t -> b_{t+k} ACE-JEPA (suffers Action-Leakage obs-blindness)
  3. Memless-ACE        : Standard 1-frame o_t -> o_{t+k} ACE-JEPA (no temporal belief)
  4. BACE-JEPA (Ours)   : Asymmetric b_t -> y_{t+k} Belief Action-Counterfactual Energy JEPA
                          using `bace_jepa.bace_jepa_loss`

Evaluates (3-seed mean +/- std with ddof=1 + Welch p-values vs Memless-ACE):
  - R2(s_vis)        : Visible controllable agent position
  - R2(s_occ)        : Occluded agent position strictly behind opaque pillar (|x| < 0.22)
  - R2(w) lin & MLP  : Invisible episode-constant 2D wind w ~ U[-0.12, 0.12]^2
  - R2(u) lin & MLP  : Invisible episode-constant actuator gain u ~ U[0.5, 1.5]
  - R2(d)            : Huge orbiting RGB distractor orb (4.5x agent area) [lower is better]
  - R2(a_{t-1})      : Previous action encoding
  - Jacobian ratio   : Pixel Action-Leakage ||db/do|| / ||db/da||
  - 4-step R2        : Open-loop 4-step latent rollout R2
  - Visual CEM MPC   : Closed-loop planning across the opaque pillar under unknown (w, u)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

from bace_jepa import bace_jepa_loss, freeze_params, scale_hyperparams

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Vectorized 32x32 RGB Visual POMDP Arena (Runs directly on MPS)
# ---------------------------------------------------------------------------
@dataclass
class VisualPOMDPConfig:
    img_size: int = 32
    T: int = 18
    step_scale: float = 0.16
    wind_max: float = 0.12       # Hidden 2D wind w ~ U[-0.12, 0.12]^2
    gain_min: float = 0.50       # Hidden scalar actuator gain u ~ U[0.5, 1.5]
    gain_max: float = 1.50
    pillar_half_w: float = 0.24  # Opaque vertical pillar x in [-0.24, 0.24]
    agent_r: float = 0.14        # Small controllable cyan agent (~4.5x smaller area than orb)
    dist_r: float = 0.30         # Huge orbiting high-contrast RGB distractor orb
    bound: float = 0.88


class VisualHiddenPhysicsArena:
    def __init__(self, cfg: VisualPOMDPConfig, device: torch.device = DEVICE):
        self.cfg = cfg
        self.device = device
        coords = torch.linspace(-1.0, 1.0, cfg.img_size, device=device)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.gx = gx.view(1, 1, cfg.img_size, cfg.img_size)
        self.gy = gy.view(1, 1, cfg.img_size, cfg.img_size)
        self.pillar_mask = self.gx.abs() <= cfg.pillar_half_w
        self.pillar_tex = 0.38 + 0.06 * torch.sin(self.gx * 25.0)

    @torch.no_grad()
    def render(self, s: torch.Tensor, d: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Render batch of states (B, T, 2), distractor (B, T, 2), bg phase (B, T, 1) -> (B, T, 3, 32, 32)."""
        c = self.cfg
        B, T, _ = s.shape
        gx, gy = self.gx, self.gy

        # 1. Full-frame shifting background wave
        ph = phi.view(B, T, 1, 1)
        bg_r = 0.16 + 0.12 * torch.sin(2.5 * gx + ph)
        bg_g = 0.18 + 0.12 * torch.cos(2.5 * gy - 0.8 * ph)
        bg_b = 0.24 + 0.12 * torch.sin(2.0 * (gx + gy) + 0.6 * ph)

        # 2. Huge orbiting RGB distractor orb (bright magenta/orange, ~4.5x agent area)
        dx = d[:, :, 0:1].unsqueeze(-1)
        dy = d[:, :, 1:2].unsqueeze(-1)
        dist_d2 = (gx - dx).pow(2) + (gy - dy).pow(2)
        dist_alpha = torch.exp(-dist_d2 / (2.0 * (c.dist_r * 0.65) ** 2))
        r = bg_r * (1.0 - dist_alpha) + 0.95 * dist_alpha
        g = bg_g * (1.0 - dist_alpha) + 0.28 * dist_alpha
        b = bg_b * (1.0 - dist_alpha) + 0.72 * dist_alpha

        # 3. Tiny controllable cyan agent
        sx = s[:, :, 0:1].unsqueeze(-1)
        sy = s[:, :, 1:2].unsqueeze(-1)
        ag_d2 = (gx - sx).pow(2) + (gy - sy).pow(2)
        ag_alpha = torch.exp(-ag_d2 / (2.0 * (c.agent_r * 0.65) ** 2))
        r = r * (1.0 - ag_alpha) + 0.15 * ag_alpha
        g = g * (1.0 - ag_alpha) + 0.98 * ag_alpha
        b = b * (1.0 - ag_alpha) + 0.92 * ag_alpha

        # 4. Opaque vertical pillar on top (completely occludes agent when |x| <= pillar_half_w)
        pm = self.pillar_mask.expand(B, T, c.img_size, c.img_size)
        pt = self.pillar_tex.expand(B, T, c.img_size, c.img_size)
        r = torch.where(pm, pt, r)
        g = torch.where(pm, pt * 1.05, g)
        b = torch.where(pm, pt * 1.15, b)

        return torch.stack([r, g, b], dim=2)  # (B, T, 3, H, W)

    @torch.no_grad()
    def step_physics(self, s: torch.Tensor, a: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        noise = 0.005 * torch.randn_like(s)
        s_next = s + c.step_scale * u * a + w + noise
        return s_next.clamp(-c.bound, c.bound)

    @torch.no_grad()
    def sample_batch(self, B: int, T: int | None = None) -> dict[str, torch.Tensor]:
        c = self.cfg
        T = T or c.T
        dev = self.device
        w = torch.empty(B, 2, device=dev).uniform_(-c.wind_max, c.wind_max)
        u = torch.empty(B, 1, device=dev).uniform_(c.gain_min, c.gain_max)

        s = torch.zeros(B, T, 2, device=dev)
        d = torch.zeros(B, T, 2, device=dev)
        d_vel = torch.randn(B, 2, device=dev) * 0.08
        phi = torch.zeros(B, T, 1, device=dev)
        a = torch.empty(B, T, 2, device=dev).uniform_(-1.0, 1.0)

        s[:, 0] = torch.empty(B, 2, device=dev).uniform_(-0.75, 0.75)
        d[:, 0] = torch.empty(B, 2, device=dev).uniform_(-0.7, 0.7)
        phi[:, 0] = torch.empty(B, 1, device=dev).uniform_(0.0, 2.0 * math.pi)

        for t in range(T - 1):
            s[:, t + 1] = self.step_physics(s[:, t], a[:, t], w, u)
            d_vel = 0.92 * d_vel + 0.03 * torch.randn_like(d_vel)
            d_next = d[:, t] + d_vel
            hit = d_next.abs() > 0.78
            d_vel = torch.where(hit, -d_vel, d_vel)
            d[:, t + 1] = d_next.clamp(-0.78, 0.78)
            phi[:, t + 1] = phi[:, t] + 0.12 + 0.02 * torch.randn(B, 1, device=dev)

        obs = self.render(s, d, phi)
        return {"obs": obs, "a": a, "s": s, "d": d, "phi": phi, "w": w, "u": u}


# ---------------------------------------------------------------------------
# Matched Architectures (ConvEncoder32 + BeliefGRU + ResidualPredictors)
# ---------------------------------------------------------------------------
class ConvEncoder32(nn.Module):
    def __init__(self, d_y: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.SiLU(),
            nn.Linear(64, d_y),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BeliefGRU(nn.Module):
    def __init__(self, d_y: int, d_a: int, d_b: int, d_hid: int = 96):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_hid, batch_first=True)
        self.proj = nn.Linear(d_hid, d_b)

    def forward(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        a_prev = torch.zeros_like(a_seq)
        a_prev[:, 1:] = a_seq[:, :-1]
        h, _ = self.gru(torch.cat([y_seq, a_prev], dim=-1))
        return self.proj(h)


class ResidualPred(nn.Module):
    def __init__(self, d_z: int, d_a: int, d_hid: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z + d_a, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_z),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class BeliefToObsPred(nn.Module):
    def __init__(self, d_b: int, d_a: int, d_y: int, d_hid: int = 96):
        super().__init__()
        self.trans = ResidualPred(d_b, d_a, d_hid)
        self.readout = nn.Sequential(
            nn.Linear(d_b, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_y),
        )

    def step(self, b: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_next = self.trans(b, a)
        return b_next, self.readout(b_next)


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    """VICReg / SIGReg variance-hinge + off-diagonal covariance reg (prevents z=0 collapse)."""
    B, D = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    loss_cov = off_diag.pow(2).sum() / D
    return 25.0 * loss_var + 1.0 * loss_cov


# ---------------------------------------------------------------------------
# Probes (CPU double precision for numerical stability)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_ridge(X_tr: torch.Tensor, Y_tr: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    X_tr = X_tr.cpu().double()
    Y_tr = Y_tr.cpu().double()
    Xa = torch.cat([X_tr, torch.ones(X_tr.shape[0], 1, dtype=torch.double)], dim=1)
    reg = lam * torch.eye(Xa.shape[1], dtype=torch.double)
    reg[-1, -1] = 0.0
    return torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y_tr)


@torch.no_grad()
def eval_ridge_with_W(Z: torch.Tensor, Y: torch.Tensor, W: torch.Tensor) -> float:
    Zt = torch.cat([Z.cpu().double(), torch.ones(Z.shape[0], 1, dtype=torch.double)], dim=1)
    Yd = Y.cpu().double()
    pred_y = Zt @ W
    ss_res = (Yd - pred_y).pow(2).sum().item()
    ss_tot = (Yd - Yd.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return float(1.0 - ss_res / (ss_tot + 1e-12))


@torch.no_grad()
def ridge_r2(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 1e-2) -> float:
    W = fit_ridge(X_tr, Y_tr, lam=lam)
    return eval_ridge_with_W(X_te, Y_te, W)


def mlp_r2(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, steps: int = 200, seed: int = 0) -> float:
    torch.manual_seed(seed)
    X_tr = X_tr.detach().cpu().float()
    Y_tr = Y_tr.detach().cpu().float()
    X_te = X_te.detach().cpu().float()
    Y_te = Y_te.detach().cpu().float()
    mu, std = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-4)
    X_tr_n, X_te_n = (X_tr - mu) / std, (X_te - mu) / std
    net = nn.Sequential(nn.Linear(X_tr.shape[1], 64), nn.SiLU(), nn.Linear(64, Y_tr.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(net(X_tr_n), Y_tr).backward()
        opt.step()
    with torch.no_grad():
        pred = net(X_te_n)
        ss_res = (Y_te - pred).pow(2).sum().item()
        ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return float(1.0 - ss_res / (ss_tot + 1e-12))


# ---------------------------------------------------------------------------
# Training Loop (All 4 Methods Matched on MPS)
# ---------------------------------------------------------------------------
def train_visual_model(
    method: str,
    arena: VisualHiddenPhysicsArena,
    *,
    steps: int = 1600,
    batch_size: int = 64,
    H: int = 4,
    d_y: int = 12,
    d_b: int = 24,
    n_neg: int = 31,
    lr: float = 2e-3,
    seed: int = 0,
):
    set_seed(seed)
    enc = ConvEncoder32(d_y).to(DEVICE)
    if method == "memless_ace":
        belief = None
        pred = ResidualPred(d_y, 2).to(DEVICE)
        params = list(enc.parameters()) + list(pred.parameters())
    elif method in ("rnn_lewm", "naive_rec_ace"):
        belief = BeliefGRU(d_y, 2, d_b).to(DEVICE)
        pred = ResidualPred(d_b, 2).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters())
    elif method == "bace_jepa":
        belief = BeliefGRU(d_y, 2, d_b).to(DEVICE)
        pred = BeliefToObsPred(d_b, 2, d_y).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters())
    else:
        raise ValueError(method)

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    tau_y, beta_y = scale_hyperparams(d_y)
    tau_b, beta_b = scale_hyperparams(d_b)
    sigma_y, sigma_b, lam_anc = 0.08, 0.08, 0.05
    log_norm = math.log(1 + n_neg)
    anchors = (6, 9, 12)
    M = len(anchors)
    BM = batch_size * M
    identity_enc = nn.Identity()

    t0_wall = time.time()
    last_met: dict[str, float] = {}

    for step in range(steps):
        ib_s = min(1.0, step / 60.0)
        batch = arena.sample_batch(batch_size)
        obs = batch["obs"]  # (B, T, 3, 32, 32)
        a_seq = batch["a"]  # (B, T, 2)
        B, T = obs.shape[0], obs.shape[1]

        y_all = enc(obs.reshape(B * T, 3, 32, 32)).reshape(B, T, d_y)

        if method == "rnn_lewm":
            b_all = belief(y_all, a_seq)
            b_win = torch.cat([b_all[:, t0 : t0 + H + 1] for t0 in anchors], dim=0)
            a_win = torch.cat([a_seq[:, t0 : t0 + H] for t0 in anchors], dim=0)
            b_hat = b_win[:, 0]
            loss_pred = obs.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_win[:, k])
                loss_pred = loss_pred + (b_hat - b_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H
            loss_reg = sigreg_loss(b_win.reshape(-1, d_b))
            loss = loss_pred + 1.0 * loss_reg
            last_met = {"loss_pred": float(loss_pred.item()), "loss_reg": float(loss_reg.item())}

        elif method == "naive_rec_ace":
            b_all = belief(y_all, a_seq)
            b_win = torch.cat([b_all[:, t0 : t0 + H + 1] for t0 in anchors], dim=0)
            a_win = torch.cat([a_seq[:, t0 : t0 + H] for t0 in anchors], dim=0)
            b_tilde = b_win + (sigma_b * ib_s) * torch.randn_like(b_win)

            b_hat = b_tilde[:, 0].detach()
            loss_pred = obs.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_win[:, k])
                loss_pred = loss_pred + (b_hat - b_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H

            with freeze_params(pred):
                offset = torch.randint(1, BM, (BM, n_neg), device=DEVICE)
                neg_idx = (torch.arange(BM, device=DEVICE).unsqueeze(1) + offset) % BM
                a_all = torch.cat([a_win.unsqueeze(1), a_win[neg_idx]], dim=1)
                b_r = b_tilde[:, 0:1].expand(BM, 1 + n_neg, d_b)
                tgt = torch.zeros(BM, dtype=torch.long, device=DEVICE)
                loss_cf = obs.new_zeros(())
                loss_anc = obs.new_zeros(())
                for k in range(H):
                    b_r = pred(
                        b_r.reshape(BM * (1 + n_neg), d_b),
                        a_all[:, :, k].reshape(BM * (1 + n_neg), 2),
                    ).reshape(BM, 1 + n_neg, d_b)
                    err = -(b_r - b_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau_b
                    loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                    loss_anc = loss_anc + (b_r[:, 0] - b_win[:, k + 1]).pow(2).sum(-1).mean() / H

            g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / log_norm))
            rate = b_win[:, 0].pow(2).sum(-1).mean()
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta_b * g * ib_s) * rate
            last_met = {"loss_cf": float(loss_cf.item()), "gate": float(g.item())}

        elif method == "memless_ace":
            y_win = torch.cat([y_all[:, t0 : t0 + H + 1] for t0 in anchors], dim=0)
            a_win = torch.cat([a_seq[:, t0 : t0 + H] for t0 in anchors], dim=0)
            y_tilde = y_win + (sigma_y * ib_s) * torch.randn_like(y_win)

            y_hat = y_tilde[:, 0].detach()
            loss_pred = obs.new_zeros(())
            for k in range(H):
                y_hat = pred(y_hat, a_win[:, k])
                loss_pred = loss_pred + (y_hat - y_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H

            with freeze_params(pred):
                offset = torch.randint(1, BM, (BM, n_neg), device=DEVICE)
                neg_idx = (torch.arange(BM, device=DEVICE).unsqueeze(1) + offset) % BM
                a_all = torch.cat([a_win.unsqueeze(1), a_win[neg_idx]], dim=1)
                y_r = y_tilde[:, 0:1].expand(BM, 1 + n_neg, d_y)
                tgt = torch.zeros(BM, dtype=torch.long, device=DEVICE)
                loss_cf = obs.new_zeros(())
                loss_anc = obs.new_zeros(())
                for k in range(H):
                    y_r = pred(
                        y_r.reshape(BM * (1 + n_neg), d_y),
                        a_all[:, :, k].reshape(BM * (1 + n_neg), 2),
                    ).reshape(BM, 1 + n_neg, d_y)
                    err = -(y_r - y_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau_y
                    loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                    loss_anc = loss_anc + (y_r[:, 0] - y_win[:, k + 1]).pow(2).sum(-1).mean() / H

            g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / log_norm))
            rate = y_win[:, 0].pow(2).sum(-1).mean()
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta_y * g * ib_s) * rate
            last_met = {"loss_cf": float(loss_cf.item()), "gate": float(g.item())}

        elif method == "bace_jepa":
            # Exact BACE-JEPA objective via `bace_jepa.bace_jepa_loss` across 3 anchors per CNN pass
            b_all = belief(y_all, a_seq)
            b_0 = torch.cat([b_all[:, t0] for t0 in anchors], dim=0)
            y_win = torch.cat([y_all[:, t0 : t0 + H + 1] for t0 in anchors], dim=0)
            a_win = torch.cat([a_seq[:, t0 : t0 + H] for t0 in anchors], dim=0)
            loss, met = bace_jepa_loss(
                obs_enc=identity_enc,
                belief_enc=lambda _yh, _ah: b_0,
                dyn_pred=pred.trans,
                obs_readout=pred.readout,
                x_seq=y_win,
                a_seq=a_win,
                t_anchor=0,
                n_neg=n_neg,
                tau=tau_y,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                beta_y=beta_y,
                beta_b=beta_b,
                lam_anc=lam_anc,
                ib_scale=ib_s,
            )
            last_met = {"loss_cf": float(met["loss_cf"].item()), "gate": float(met["gate"].item())}

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()

    if DEVICE.type == "mps":
        torch.mps.synchronize()
    last_met["train_s"] = round(time.time() - t0_wall, 1)
    return enc, belief, pred, last_met


# ---------------------------------------------------------------------------
# Evaluation: Probes + Pixel Action-Leakage Jacobian + Visual CEM MPC
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_eval_dataset(arena: VisualHiddenPhysicsArena, n_eps: int, batch_size: int = 128) -> dict[str, torch.Tensor]:
    chunks = []
    for i in range(0, n_eps, batch_size):
        bs = min(batch_size, n_eps - i)
        chunks.append(arena.sample_batch(bs))
    return {k: torch.cat([c[k] for c in chunks], dim=0) for k in chunks[0]}


def compute_pixel_jacobian(
    enc: nn.Module,
    belief: nn.Module | None,
    te_data: dict[str, torch.Tensor],
    t_eval: int = 13,
    n_samples: int = 64,
) -> tuple[float, float, float | None]:
    """Measure pixel Action-Leakage Jacobian norms ||db_t/do|| and ||db_t/da||."""
    obs = te_data["obs"][:n_samples].detach().clone().requires_grad_(True)
    a = te_data["a"][:n_samples].detach().clone().requires_grad_(True)
    B, T = obs.shape[0], obs.shape[1]
    y = enc(obs.reshape(B * T, 3, 32, 32)).reshape(B, T, -1)
    b = belief(y, a) if belief is not None else y
    scalar = b[:, t_eval].pow(2).sum()
    g_obs, g_a = torch.autograd.grad(scalar, [obs, a], allow_unused=True)
    norm_obs = float(g_obs.norm().item()) if g_obs is not None else 0.0
    norm_a = float(g_a.norm().item()) if g_a is not None else 0.0
    ratio = float(norm_obs / (norm_a + 1e-8)) if belief is not None else None
    return norm_obs, norm_a, ratio


def evaluate_visual_model(
    method: str,
    enc: nn.Module,
    belief: nn.Module | None,
    pred: nn.Module,
    arena: VisualHiddenPhysicsArena,
    tr_data: dict[str, torch.Tensor],
    te_data: dict[str, torch.Tensor],
    *,
    H: int = 4,
    t_eval: int = 13,
    eval_seed: int = 777,
    return_episode_preds: list[int] | None = None,
):
    enc.eval()
    if belief is not None:
        belief.eval()
    pred.eval()

    with torch.no_grad():
        def encode_all(data: dict[str, torch.Tensor]):
            obs, a = data["obs"], data["a"]
            B, T = obs.shape[0], obs.shape[1]
            y_chunks = []
            for i in range(0, B, 128):
                o_c = obs[i : i + 128]
                b_c = o_c.shape[0]
                y_c = enc(o_c.reshape(b_c * T, 3, 32, 32)).reshape(b_c, T, -1)
                y_chunks.append(y_c)
            y_all = torch.cat(y_chunks, dim=0)
            b_all = belief(y_all, a) if belief is not None else y_all
            return y_all, b_all

        y_tr, b_tr = encode_all(tr_data)
        y_te, b_te = encode_all(te_data)

        Z_tr, Z_te = b_tr[:, t_eval], b_te[:, t_eval]
        s_tr, s_te = tr_data["s"][:, t_eval], te_data["s"][:, t_eval]
        w_tr, w_te = tr_data["w"], te_data["w"]
        u_tr, u_te = tr_data["u"], te_data["u"]
        d_tr, d_te = tr_data["d"][:, t_eval], te_data["d"][:, t_eval]
        ap_tr, ap_te = tr_data["a"][:, t_eval - 1], te_data["a"][:, t_eval - 1]

        vis_tr = s_tr[:, 0].abs() > (arena.cfg.pillar_half_w + 0.04)
        vis_te = s_te[:, 0].abs() > (arena.cfg.pillar_half_w + 0.04)
        occ_te = s_te[:, 0].abs() < (arena.cfg.pillar_half_w - 0.02)

        # Single linear probe fitted on ALL frames, evaluated separately on visible & occluded!
        W_s_all = fit_ridge(Z_tr, s_tr)
        r2_s_vis = eval_ridge_with_W(Z_te[vis_te], s_te[vis_te], W_s_all)
        r2_s_occ = eval_ridge_with_W(Z_te[occ_te], s_te[occ_te], W_s_all)
        r2_w_lin = ridge_r2(Z_tr, w_tr, Z_te, w_te)
        r2_u_lin = ridge_r2(Z_tr, u_tr, Z_te, u_te)
        r2_d_lin = ridge_r2(Z_tr, d_tr, Z_te, d_te)
        r2_a_lin = ridge_r2(Z_tr, ap_tr, Z_te, ap_te)

        # Optional per-timestep trajectory predictions for selected held-out episodes
        ep_preds = None
        if return_episode_preds is not None:
            idx = torch.tensor(return_episode_preds, device=DEVICE, dtype=torch.long)
            B_sel, T_sel, D_sel = len(return_episode_preds), b_te.shape[1], b_te.shape[2]
            Z_sel = b_te[idx].reshape(B_sel * T_sel, D_sel).cpu().double()
            Z_sel_a = torch.cat([Z_sel, torch.ones(B_sel * T_sel, 1, dtype=torch.double)], dim=1)
            ep_preds = (Z_sel_a @ W_s_all).float().reshape(B_sel, T_sel, 2).numpy()

        # Decoder W_dec trained ONLY on visible frames for 4-step rollout & MPC
        if method == "bace_jepa":
            W_dec = fit_ridge(y_tr[vis_tr, t_eval], s_tr[vis_tr])
            b_hat = b_te[:, t_eval]
            for k in range(H):
                b_hat, y_hat = pred.step(b_hat, te_data["a"][:, t_eval + k])
            z_end = y_hat
        else:
            W_dec = fit_ridge(b_tr[vis_tr, t_eval], s_tr[vis_tr])
            z_hat = b_te[:, t_eval]
            for k in range(H):
                z_hat = pred(z_hat, te_data["a"][:, t_eval + k])
            z_end = z_hat

        z_end_d = torch.cat([z_end.cpu().double(), torch.ones(z_end.shape[0], 1, dtype=torch.double)], dim=1)
        s_pred_H = (z_end_d @ W_dec).float()
        s_true_H = te_data["s"][:, t_eval + H].cpu()
        rollout_r2 = float(
            1.0
            - (s_true_H - s_pred_H).pow(2).sum().item()
            / ((s_true_H - s_true_H.mean(0, keepdim=True)).pow(2).sum().item() + 1e-12)
        )

    r2_w_mlp = mlp_r2(Z_tr, w_tr, Z_te, w_te, steps=200, seed=eval_seed)
    r2_u_mlp = mlp_r2(Z_tr, u_tr, Z_te, u_te, steps=200, seed=eval_seed + 1)

    jac_obs, jac_act, jac_ratio = compute_pixel_jacobian(enc, belief, te_data, t_eval=t_eval)

    # ------------------------------------------------------------------
    # Closed-Loop Visual CEM MPC: Cross Opaque Pillar under Unknown (w, u)
    # ------------------------------------------------------------------
    W_f = W_dec[:-1].float().to(DEVICE)
    b_f = W_dec[-1].float().to(DEVICE)

    set_seed(eval_seed)
    B_mpc = 64
    c = arena.cfg
    w_mpc = torch.empty(B_mpc, 2, device=DEVICE).uniform_(-c.wind_max, c.wind_max)
    u_mpc = torch.empty(B_mpc, 1, device=DEVICE).uniform_(c.gain_min, c.gain_max)
    s_cur = torch.stack([
        torch.empty(B_mpc, device=DEVICE).uniform_(-0.75, -0.45),
        torch.empty(B_mpc, device=DEVICE).uniform_(-0.55, 0.55),
    ], dim=-1)
    goal = torch.stack([
        torch.empty(B_mpc, device=DEVICE).uniform_(0.45, 0.75),
        torch.empty(B_mpc, device=DEVICE).uniform_(-0.55, 0.55),
    ], dim=-1)
    d_cur = torch.empty(B_mpc, 2, device=DEVICE).uniform_(-0.7, 0.7)
    d_vel = torch.randn(B_mpc, 2, device=DEVICE) * 0.08
    phi_cur = torch.empty(B_mpc, 1, device=DEVICE).uniform_(0.0, 2.0 * math.pi)

    obs_hist = []
    act_hist = []

    with torch.no_grad():
        # 6 exploration steps so recurrent belief infers invisible (w, u) from pixels
        for _ in range(6):
            obs_t = arena.render(s_cur.unsqueeze(1), d_cur.unsqueeze(1), phi_cur.unsqueeze(1))[:, 0]
            obs_hist.append(obs_t)
            a_exp = torch.empty(B_mpc, 2, device=DEVICE).uniform_(-1.0, 1.0)
            act_hist.append(a_exp)
            s_cur = arena.step_physics(s_cur, a_exp, w_mpc, u_mpc)
            d_vel = 0.92 * d_vel + 0.03 * torch.randn_like(d_vel)
            d_cur = (d_cur + d_vel).clamp(-0.78, 0.78)
            phi_cur = phi_cur + 0.12

        # 12 closed-loop visual CEM MPC steps across the opaque pillar
        H_cem, N_cand, N_elite, N_it = 5, 96, 16, 3
        for _ in range(12):
            obs_t = arena.render(s_cur.unsqueeze(1), d_cur.unsqueeze(1), phi_cur.unsqueeze(1))[:, 0]
            obs_hist.append(obs_t)
            if belief is not None:
                o_seq = torch.stack(obs_hist, dim=1)
                L = o_seq.shape[1]
                y_seq = enc(o_seq.reshape(B_mpc * L, 3, 32, 32)).reshape(B_mpc, L, -1)
                a_pad = torch.stack(act_hist + [torch.zeros(B_mpc, 2, device=DEVICE)], dim=1)
                z_now = belief(y_seq, a_pad)[:, -1]
            else:
                z_now = enc(obs_t)

            mean = torch.zeros(B_mpc, H_cem, 2, device=DEVICE)
            std = torch.ones(B_mpc, H_cem, 2, device=DEVICE) * 0.7
            g_exp = goal.unsqueeze(1).expand(B_mpc, N_cand, 2).reshape(B_mpc * N_cand, 2)
            for _it in range(N_it):
                eps = torch.randn(B_mpc, N_cand, H_cem, 2, device=DEVICE)
                cand_a = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.0, 1.0)
                z_r = z_now.unsqueeze(1).expand(B_mpc, N_cand, -1).reshape(B_mpc * N_cand, -1)
                cost = torch.zeros(B_mpc * N_cand, device=DEVICE)
                for k in range(H_cem):
                    ak = cand_a[:, :, k].reshape(B_mpc * N_cand, 2)
                    if method == "bace_jepa":
                        z_r, y_k = pred.step(z_r, ak)
                        s_k = y_k @ W_f + b_f
                    else:
                        z_r = pred(z_r, ak)
                        s_k = z_r @ W_f + b_f
                    w_k = 1.0 if k == H_cem - 1 else 0.25
                    cost = cost + w_k * (s_k - g_exp).pow(2).sum(-1)
                cost = cost.view(B_mpc, N_cand)
                elite_idx = cost.topk(N_elite, dim=1, largest=False).indices
                elites = torch.gather(
                    cand_a, 1, elite_idx.unsqueeze(-1).unsqueeze(-1).expand(B_mpc, N_elite, H_cem, 2)
                )
                mean = elites.mean(dim=1)
                std = elites.std(dim=1).clamp(min=0.1)

            a_exec = mean[:, 0].clamp(-1.0, 1.0)
            act_hist.append(a_exec)
            s_cur = arena.step_physics(s_cur, a_exec, w_mpc, u_mpc)
            d_vel = 0.92 * d_vel + 0.03 * torch.randn_like(d_vel)
            d_cur = (d_cur + d_vel).clamp(-0.78, 0.78)
            phi_cur = phi_cur + 0.12

        final_dist = (s_cur - goal).norm(dim=-1)
        mpc_dist = float(final_dist.mean().item())
        mpc_succ = float((final_dist < 0.20).float().mean().item() * 100.0)

    metrics = {
        "r2_s_vis": r2_s_vis,
        "r2_s_occ": r2_s_occ,
        "r2_w_lin": r2_w_lin,
        "r2_w_mlp": r2_w_mlp,
        "r2_u_lin": r2_u_lin,
        "r2_u_mlp": r2_u_mlp,
        "r2_d_lin": r2_d_lin,
        "r2_a_lin": r2_a_lin,
        "jac_obs": jac_obs,
        "jac_act": jac_act,
        "jac_ratio": jac_ratio,
        "rollout_r2": rollout_r2,
        "mpc_dist": mpc_dist,
        "mpc_succ": mpc_succ,
    }
    return metrics, ep_preds


def select_pillar_crossing_episodes(te_data: dict[str, torch.Tensor], pillar_half_w: float, n_select: int = 3) -> list[int]:
    """Select held-out episodes where the agent enters, stays behind, and exits the opaque pillar."""
    s_x = te_data["s"][:, :, 0].cpu().numpy()  # (B, T)
    candidates = []
    for i in range(s_x.shape[0]):
        occ = np.abs(s_x[i, 5:16]) < (pillar_half_w - 0.02)
        vis_before = np.any(np.abs(s_x[i, :6]) > (pillar_half_w + 0.08))
        vis_after = np.any(np.abs(s_x[i, 12:]) > (pillar_half_w + 0.08))
        # Prefer episodes that cross from one side to the other with >= 3 occluded steps
        crossed = (np.min(s_x[i, 4:17]) < -pillar_half_w - 0.08) and (np.max(s_x[i, 4:17]) > pillar_half_w + 0.08)
        n_occ = int(occ.sum())
        if n_occ >= 3 and vis_before and vis_after:
            candidates.append((int(crossed), n_occ, i))
    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
    selected = [c[2] for c in candidates[:n_select]]
    while len(selected) < n_select:
        selected.append(len(selected))
    return selected


def summarize_seeds(seed_metrics: list[dict], metric_keys: list[str]) -> dict[str, dict[str, float | None]]:
    out = {}
    for k in metric_keys:
        vals = [m[k] for m in seed_metrics if m[k] is not None]
        if not vals:
            out[k] = {"mean": None, "std": None}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            out[k] = {"mean": mean, "std": std}
    return out


def welch_p_values(
    bace_seeds: list[dict],
    base_seeds: list[dict],
    metric_keys: list[str],
) -> dict[str, float | None]:
    pvals = {}
    for k in metric_keys:
        a = [m[k] for m in bace_seeds if m[k] is not None]
        b = [m[k] for m in base_seeds if m[k] is not None]
        if len(a) < 2 or len(b) < 2:
            pvals[k] = None
        else:
            _, p = stats.ttest_ind(a, b, equal_var=False)
            pvals[k] = float(p) if not math.isnan(p) else None
    return pvals


def main():
    parser = argparse.ArgumentParser(description="Experiment 2: 3-Seed 32x32 RGB Visual POMDP Arena")
    parser.add_argument("--steps", type=int, default=1600, help="Training steps per method per seed")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--n-neg", type=int, default=31, help="Counterfactual negative count K")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial Adam learning rate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    parser.add_argument(
        "--out-json",
        type=str,
        default="/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2_visual_pomdp.json",
    )
    parser.add_argument(
        "--out-npz",
        type=str,
        default="/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2_visual_pomdp_episodes.npz",
    )
    args = parser.parse_args()

    t_start = time.time()
    print(f"Running Experiment 2 (32x32 RGB Visual POMDP Arena) on {DEVICE}")
    print(f"Config: steps={args.steps}, batch_size={args.batch_size}, n_neg={args.n_neg}, lr={args.lr}, seeds={args.seeds}")

    cfg = VisualPOMDPConfig()
    arena = VisualHiddenPhysicsArena(cfg, device=DEVICE)

    set_seed(2026)
    tr_data = collect_eval_dataset(arena, n_eps=768)
    te_data = collect_eval_dataset(arena, n_eps=512)
    vis_ep_indices = select_pillar_crossing_episodes(te_data, cfg.pillar_half_w, n_select=3)
    print(f"Selected held-out pillar-crossing episode indices for figure: {vis_ep_indices}")

    methods = [
        ("RNN-LeWM (SIGReg)", "rnn_lewm"),
        ("Naive-Rec-ACE", "naive_rec_ace"),
        ("Memless-ACE", "memless_ace"),
        ("BACE-JEPA (Ours)", "bace_jepa"),
    ]
    metric_keys = [
        "r2_s_vis",
        "r2_s_occ",
        "r2_w_lin",
        "r2_w_mlp",
        "r2_u_lin",
        "r2_u_mlp",
        "r2_d_lin",
        "r2_a_lin",
        "jac_obs",
        "jac_act",
        "jac_ratio",
        "rollout_r2",
        "mpc_dist",
        "mpc_succ",
    ]

    raw_results: dict[str, dict] = {
        m: {"label": label, "per_seed": {}, "train_per_seed": {}} for label, m in methods
    }
    npz_payload: dict[str, np.ndarray] = {
        "episode_indices": np.asarray(vis_ep_indices, dtype=np.int64),
        "pillar_half_w": np.asarray(cfg.pillar_half_w, dtype=np.float32),
        "frames": te_data["obs"][vis_ep_indices].cpu().permute(0, 1, 3, 4, 2).numpy().astype(np.float32),
        "s_true": te_data["s"][vis_ep_indices].cpu().numpy().astype(np.float32),
        "d_true": te_data["d"][vis_ep_indices].cpu().numpy().astype(np.float32),
        "w_true": te_data["w"][vis_ep_indices].cpu().numpy().astype(np.float32),
        "u_true": te_data["u"][vis_ep_indices].cpu().numpy().astype(np.float32),
    }

    for seed in args.seeds:
        print(f"\n--- Seed {seed} ---")
        for label, m in methods:
            enc, bel, prd, train_met = train_visual_model(
                m,
                arena,
                steps=args.steps,
                batch_size=args.batch_size,
                n_neg=args.n_neg,
                lr=args.lr,
                seed=seed,
            )
            ep_idx_arg = vis_ep_indices if seed == args.seeds[0] else None
            eval_met, ep_preds = evaluate_visual_model(
                m,
                enc,
                bel,
                prd,
                arena,
                tr_data,
                te_data,
                eval_seed=777 + seed,
                return_episode_preds=ep_idx_arg,
            )
            raw_results[m]["per_seed"][str(seed)] = eval_met
            raw_results[m]["train_per_seed"][str(seed)] = train_met
            if ep_preds is not None:
                npz_payload[f"s_pred_{m}"] = ep_preds.astype(np.float32)

            jr_str = f"{eval_met['jac_ratio']:7.3f}" if eval_met["jac_ratio"] is not None else "    inf"
            print(
                f"  {label:<18} | vis={eval_met['r2_s_vis']:6.3f} | occ={eval_met['r2_s_occ']:6.3f} | "
                f"w={eval_met['r2_w_lin']:5.2f}/{eval_met['r2_w_mlp']:5.2f} | "
                f"u={eval_met['r2_u_lin']:5.2f}/{eval_met['r2_u_mlp']:5.2f} | "
                f"d={eval_met['r2_d_lin']:6.3f} | a={eval_met['r2_a_lin']:5.2f} | "
                f"jac={jr_str} | 4st={eval_met['rollout_r2']:6.3f} | "
                f"MPC={eval_met['mpc_dist']:.3f} ({eval_met['mpc_succ']:5.1f}%) | {train_met['train_s']}s",
                flush=True,
            )

    summary = {}
    for label, m in methods:
        seed_list = [raw_results[m]["per_seed"][str(s)] for s in args.seeds]
        summary[m] = summarize_seeds(seed_list, metric_keys)

    bace_list = [raw_results["bace_jepa"]["per_seed"][str(s)] for s in args.seeds]
    memless_list = [raw_results["memless_ace"]["per_seed"][str(s)] for s in args.seeds]
    naive_list = [raw_results["naive_rec_ace"]["per_seed"][str(s)] for s in args.seeds]
    lewm_list = [raw_results["rnn_lewm"]["per_seed"][str(s)] for s in args.seeds]

    p_vs_memless = welch_p_values(bace_list, memless_list, metric_keys)
    p_vs_naive = welch_p_values(bace_list, naive_list, metric_keys)
    p_vs_lewm = welch_p_values(bace_list, lewm_list, metric_keys)

    print("\n" + "=" * 136)
    print(f"  EXPERIMENT 2 SUMMARY ({len(args.seeds)} seeds: {args.seeds}, {args.steps} steps, mean +/- std, ddof=1)")
    print("=" * 136)
    for label, m in methods:
        sm = summary[m]
        def fmt(k: str, d: int = 3) -> str:
            v = sm[k]
            if v["mean"] is None:
                return "N/A"
            return f"{v['mean']:.{d}f}±{v['std']:.{d}f}"
        print(
            f"{label:<18} | s_vis={fmt('r2_s_vis')} | s_occ={fmt('r2_s_occ')} | "
            f"w_lin={fmt('r2_w_lin')} w_mlp={fmt('r2_w_mlp')} | "
            f"u_lin={fmt('r2_u_lin')} u_mlp={fmt('r2_u_mlp')} | "
            f"d={fmt('r2_d_lin')} | a={fmt('r2_a_lin', 2)} | "
            f"jac={fmt('jac_ratio', 3)} | 4st={fmt('rollout_r2')} | "
            f"MPC_d={fmt('mpc_dist')} Succ={fmt('mpc_succ', 1)}%"
        )
    print("-" * 136)
    print("Welch p-values (BACE-JEPA vs Memless-ACE):")
    for k in ["r2_s_vis", "r2_s_occ", "r2_w_lin", "r2_w_mlp", "r2_u_lin", "r2_u_mlp", "r2_d_lin", "rollout_r2", "mpc_dist", "mpc_succ"]:
        p = p_vs_memless[k]
        print(f"  {k:<12}: p = {p:.3e}" if p is not None else f"  {k:<12}: N/A")

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)

    payload = {
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "n_neg": args.n_neg,
            "lr": args.lr,
            "seeds": args.seeds,
            "device": str(DEVICE),
            "arena": cfg.__dict__,
            "total_runtime_s": round(time.time() - t_start, 1),
        },
        "methods": raw_results,
        "summary": summary,
        "welch_p_bace_vs_memless": p_vs_memless,
        "welch_p_bace_vs_naive": p_vs_naive,
        "welch_p_bace_vs_lewm": p_vs_lewm,
    }
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    np.savez_compressed(args.out_npz, **npz_payload)

    print(f"\nSaved JSON results to {args.out_json}")
    print(f"Saved held-out episode trajectories to {args.out_npz}")
    print(f"Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

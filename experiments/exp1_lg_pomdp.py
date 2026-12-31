"""
Experiment 1 for BACE-JEPA:
3-Seed Exact POMDP Theory Verification, Identifiability Boundary, & Geometric-Trap Ablations.

Sub-Experiments (all 3 seeds: [0, 1, 2], 100% matched steps and model capacity):
  1A: Hidden Continuous Actuator Gain (u ~ U[0.3, 2.0]^2 + 95%-variance Slow Distractor)
  1B: Zero-Mean Hidden Wind (w ~ U[-1.5, 1.5]^2 + Slow Distractor)
  1C: Theorem 2 Identifiability Boundary (Sign-Flip u in {-1, +1}^2, E[df/da] = 0)
  1D: Spatial Pillar Occlusion (|s^c_0| < 0.6) + Hidden Gain + Slow Distractor
  1E: 5-Variant Geometric-Trap Ablations on 1A

Saves all raw multi-seed results, mean +/- std (ddof=1), and Welch t-test p-values to:
  /Users/michiel/Developer/play/jepa/bace-jepa/results/exp1_lg_pomdp.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure bace_jepa is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bace_jepa import bace_jepa_loss, freeze_params, scale_hyperparams

DEVICE = torch.device("cpu")
SEEDS = [0, 1, 2]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Controlled Linear-Gaussian / Hidden-Physics POMDP Environment
# ---------------------------------------------------------------------------
@dataclass
class POMDPConfig:
    d_c: int = 2
    d_d: int = 6
    d_obs: int = 16
    T: int = 24
    alpha_c: float = 0.85
    alpha_d: float = 0.99
    sigma_c: float = 0.03
    sigma_d: float = 0.15
    d_scale: float = 3.0       # >95% observation variance from slow distractor
    mode: str = "gain"         # "gain", "wind", "sign"
    occ_mode: str = "none"     # "none", "spatial"
    pillar_half_width: float = 0.6


class HiddenPhysicsPOMDP:
    def __init__(self, cfg: POMDPConfig, env_seed: int = 0):
        self.cfg = cfg
        g = torch.Generator().manual_seed(env_seed)
        has_m = cfg.occ_mode != "none"
        in_dim = cfg.d_c + cfg.d_d + (1 if has_m else 0)
        A = torch.randn(cfg.d_obs, in_dim, generator=g)
        Q, _ = torch.linalg.qr(A)
        self.W = Q[:, :in_dim].T.contiguous()  # (in_dim, d_obs)

    @torch.no_grad()
    def sample_batch(self, B: int) -> dict[str, torch.Tensor]:
        c = self.cfg
        T = c.T
        if c.mode == "gain":
            u = torch.empty(B, c.d_c).uniform_(0.3, 2.0)
        elif c.mode == "wind":
            u = torch.empty(B, c.d_c).uniform_(-1.5, 1.5)
        elif c.mode == "sign":
            u = torch.randint(0, 2, (B, c.d_c)).float() * 2.0 - 1.0
        else:
            raise ValueError(f"Unknown mode: {c.mode}")

        s = torch.zeros(B, T, c.d_c)
        d = torch.zeros(B, T, c.d_d)
        a = torch.randn(B, T, c.d_c).clamp(-2.5, 2.5)
        s[:, 0] = torch.randn(B, c.d_c) * 0.5
        d[:, 0] = torch.randn(B, c.d_d) * 1.5

        for t in range(T - 1):
            if c.mode == "wind":
                s[:, t + 1] = c.alpha_c * s[:, t] + a[:, t] + u + c.sigma_c * torch.randn(B, c.d_c)
            else:
                s[:, t + 1] = c.alpha_c * s[:, t] + u * a[:, t] + c.sigma_c * torch.randn(B, c.d_c)
            d[:, t + 1] = c.alpha_d * d[:, t] + c.sigma_d * torch.randn(B, c.d_d)

        m = torch.zeros(B, T, 1)
        if c.occ_mode == "spatial":
            m = (s[:, :, 0:1].abs() < c.pillar_half_width).float()
            m[:, 0, :] = 0.0  # Keep t=0 visible

        has_m = c.occ_mode != "none"
        s_vis = s * (1.0 - m) if has_m else s
        if has_m:
            raw = torch.cat([s_vis, c.d_scale * d, m], dim=-1)
        else:
            raw = torch.cat([s_vis, c.d_scale * d], dim=-1)
        obs = raw @ self.W  # (B, T, d_obs)
        return {"obs": obs, "a": a, "s": s, "d": d, "u": u, "m": m}


# ---------------------------------------------------------------------------
# Probes (Linear Ridge & 2-Layer MLP)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_ridge(X_tr: torch.Tensor, Y_tr: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    X_tr = X_tr.double()
    Y_tr = Y_tr.double()
    Xa = torch.cat([X_tr, torch.ones(X_tr.shape[0], 1, dtype=torch.double)], dim=1)
    reg = lam * torch.eye(Xa.shape[1], dtype=torch.double)
    reg[-1, -1] = 0.0
    return torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y_tr)


@torch.no_grad()
def ridge_r2(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 1e-2
) -> float:
    W = fit_ridge(X_tr, Y_tr, lam=lam)
    Xt = torch.cat([X_te.double(), torch.ones(X_te.shape[0], 1, dtype=torch.double)], dim=1)
    pred = Xt @ W
    Y_te_d = Y_te.double()
    ss_res = (Y_te_d - pred).pow(2).sum().item()
    ss_tot = (Y_te_d - Y_te_d.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def mlp_r2(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, steps: int = 250
) -> float:
    X_tr = X_tr.detach().float()
    Y_tr = Y_tr.detach().float()
    X_te = X_te.detach().float()
    Y_te = Y_te.detach().float()
    mu = X_tr.mean(0, keepdim=True)
    std = X_tr.std(0, keepdim=True).clamp(min=1e-4)
    X_tr_n = (X_tr - mu) / std
    X_te_n = (X_te - mu) / std

    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, Y_tr.shape[1]),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(net(X_tr_n), Y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = net(X_te_n)
        ss_res = (Y_te - pred).pow(2).sum().item()
        ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return float(1.0 - ss_res / (ss_tot + 1e-12))


# ---------------------------------------------------------------------------
# Matched-Capacity Model Architectures
# ---------------------------------------------------------------------------
class ObsEncoder(nn.Module):
    def __init__(self, d_obs: int, d_y: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_obs, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, d_y),
        )

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        return self.net(o)


class LinearObsEncoder(nn.Module):
    def __init__(self, d_obs: int, d_y: int):
        super().__init__()
        self.lin = nn.Linear(d_obs, d_y)

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        return self.lin(o)


class BeliefEncoder(nn.Module):
    """Causal GRU mapping (y_{0:t}, a_{0:t-1}) -> b_t (or full sequence b_{0:T-1})."""

    def __init__(self, d_y: int, d_a: int, d_b: int, d_hid: int = 64):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_hid, batch_first=True)
        self.proj = nn.Linear(d_hid, d_b)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        """Maps y_seq (B, L, d_y) and a_seq (B, L or L-1, d_a) -> b_seq (B, L, d_b)."""
        B, L, _ = y_seq.shape
        d_a = a_seq.shape[-1]
        a_prev = torch.zeros(B, L, d_a, device=y_seq.device, dtype=y_seq.dtype)
        if L > 1:
            a_prev[:, 1:] = a_seq[:, : L - 1]
        inp = torch.cat([y_seq, a_prev], dim=-1)
        h, _ = self.gru(inp)
        return self.proj(h)

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        """BACE-JEPA API: maps (y_{0:t}, a_{0:t-1}) -> b_t of shape (B, d_b)."""
        return self.forward_seq(y_hist, a_hist)[:, -1]


class ResidualPredictor(nn.Module):
    def __init__(self, d_z: int, d_a: int, d_hid: int = 64):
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


class ObsReadout(nn.Module):
    def __init__(self, d_b: int, d_y: int, d_hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_b, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_y),
        )

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        return self.net(b)


def sigreg_cov_loss(z: torch.Tensor) -> torch.Tensor:
    """Isotropic covariance regularizer (SIGReg / VICReg): Cov(z) -> I."""
    B, D = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(B - 1, 1)
    eye = torch.eye(D, device=z.device)
    return (cov - eye).pow(2).mean()


# ---------------------------------------------------------------------------
# Unified Training Routine
# ---------------------------------------------------------------------------
def train_model(
    method: str,
    env: HiddenPhysicsPOMDP,
    *,
    seed: int,
    steps: int = 1000,
    batch_size: int = 96,
    H: int = 4,
    d_y: int = 8,
    d_b: int = 16,
    n_neg: int = 31,
    sigma_y: float = 0.08,
    sigma_b: float = 0.08,
    beta_y: float | None = None,
    beta_b: float | None = None,
    lam_anc: float = 0.05,
    no_gate: bool = False,
    detach_y_in_gru: bool = False,
    y_space_rollout: bool = False,
    enc_type: str = "mlp",
    lr: float = 3e-3,
):
    set_seed(seed)
    c = env.cfg

    if enc_type == "mlp":
        enc: nn.Module = ObsEncoder(c.d_obs, d_y).to(DEVICE)
    elif enc_type == "linear":
        enc = LinearObsEncoder(c.d_obs, d_y).to(DEVICE)
    else:
        raise ValueError(enc_type)

    belief: BeliefEncoder | None = None
    readout: nn.Module | None = None

    if method == "memless_ace":
        pred: nn.Module = ResidualPredictor(d_y, c.d_c).to(DEVICE)
        params = list(enc.parameters()) + list(pred.parameters())
    elif method in ("rnn_lewm", "naive_rec_ace"):
        belief = BeliefEncoder(d_y, c.d_c, d_b).to(DEVICE)
        pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters())
    elif method == "bace_jepa":
        belief = BeliefEncoder(d_y, c.d_c, d_b).to(DEVICE)
        if y_space_rollout:
            readout = nn.Linear(d_b, d_y).to(DEVICE)
            pred = ResidualPredictor(d_y, c.d_c).to(DEVICE)
        else:
            pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
            readout = ObsReadout(d_b, d_y).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(readout.parameters())
    else:
        raise ValueError(method)

    opt = torch.optim.Adam(params, lr=lr)

    tau_y_def, beta_y_def = scale_hyperparams(d_y)
    tau_b_def, beta_b_def = scale_hyperparams(d_b)
    beta_y_use = beta_y_def if beta_y is None else beta_y
    beta_b_use = beta_b_def if beta_b is None else beta_b

    last_metrics: dict[str, float] = {}
    cf_tail: list[float] = []

    for step in range(steps):
        batch = env.sample_batch(batch_size)
        obs = batch["obs"].to(DEVICE)
        a_seq = batch["a"].to(DEVICE)
        B, T, _ = obs.shape
        t0 = int(torch.randint(8, T - H, (1,)).item())

        if method == "bace_jepa" and not y_space_rollout:
            x_sub = obs[:, : t0 + H + 1]
            a_sub = a_seq[:, : t0 + H]
            belief_fn = (
                (lambda yh, ah: belief(yh.detach(), ah)) if detach_y_in_gru else belief
            )
            loss, met = bace_jepa_loss(
                obs_enc=enc,
                belief_enc=belief_fn,
                dyn_pred=pred,
                obs_readout=readout,
                x_seq=x_sub,
                a_seq=a_sub,
                t_anchor=t0,
                n_neg=n_neg,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                beta_y=beta_y_use,
                beta_b=beta_b_use,
                lam_anc=lam_anc,
                gate_slope=1.0 if no_gate else 20.0,
                gate_center=100.0 if no_gate else 0.90,
            )
            last_metrics = {k: float(v.item()) for k, v in met.items()}
            if step >= steps - 50:
                cf_tail.append(last_metrics["loss_cf"])

        elif method == "bace_jepa" and y_space_rollout:
            # Trap 1 ablation: project b_0 -> y_0, then roll out purely in y-space
            y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, d_y)
            y_in = y_all.detach() if detach_y_in_gru else y_all
            b_0 = belief(y_in[:, : t0 + 1], a_seq[:, :t0])
            b_0_tilde = b_0 + sigma_b * torch.randn_like(b_0) if sigma_b > 0 else b_0
            y_fut = y_all[:, t0 + 1 : t0 + H + 1]
            y_fut_tilde = y_fut + sigma_y * torch.randn_like(y_fut) if sigma_y > 0 else y_fut
            a_win = a_seq[:, t0 : t0 + H]

            y_hat = readout(b_0_tilde.detach())
            loss_pred = obs.new_zeros(())
            for k in range(H):
                y_hat = pred(y_hat, a_win[:, k])
                loss_pred = loss_pred + (y_hat - y_fut[:, k].detach()).pow(2).sum(-1).mean() / H

            with freeze_params(pred, readout):
                offset = torch.randint(1, B, (B, n_neg), device=DEVICE)
                neg_idx = (torch.arange(B, device=DEVICE).unsqueeze(1) + offset) % B
                a_all = torch.cat([a_win.unsqueeze(1), a_win[neg_idx]], dim=1)
                y_r = readout(b_0_tilde).unsqueeze(1).expand(B, 1 + n_neg, d_y)
                loss_cf = obs.new_zeros(())
                loss_anc = obs.new_zeros(())
                tgt = torch.zeros(B, dtype=torch.long, device=DEVICE)
                for k in range(H):
                    y_r = pred(
                        y_r.reshape(B * (1 + n_neg), d_y),
                        a_all[:, :, k].reshape(B * (1 + n_neg), -1),
                    ).reshape(B, 1 + n_neg, d_y)
                    err = -(y_r - y_fut_tilde[:, k : k + 1]).pow(2).sum(-1) / tau_y_def
                    loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                    loss_anc = loss_anc + (y_r[:, 0] - y_fut[:, k]).pow(2).sum(-1).mean() / H

            g = (
                obs.new_ones(())
                if no_gate
                else torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
            )
            rate_y = y_fut.pow(2).sum(-1).mean()
            rate_b = b_0.pow(2).sum(-1).mean()
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + g * (beta_y_use * rate_y + beta_b_use * rate_b)
            last_metrics = {
                "loss_pred": float(loss_pred.item()),
                "loss_cf": float(loss_cf.item()),
                "gate": float(g.item()),
            }
            if step >= steps - 50:
                cf_tail.append(last_metrics["loss_cf"])

        elif method == "rnn_lewm":
            y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, d_y)
            b_all = belief.forward_seq(y_all, a_seq)
            b_hat = b_all[:, t0]
            loss_pred = obs.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_seq[:, t0 + k])
                loss_pred = loss_pred + (b_hat - b_all[:, t0 + k + 1].detach()).pow(2).sum(-1).mean() / H
            loss_reg = sigreg_cov_loss(b_all[:, t0 : t0 + H + 1].reshape(-1, d_b))
            loss = loss_pred + 2.0 * loss_reg
            last_metrics = {"loss_pred": float(loss_pred.item()), "loss_reg": float(loss_reg.item())}

        elif method == "naive_rec_ace":
            y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, d_y)
            b_all = belief.forward_seq(y_all, a_seq)
            b_win = b_all[:, t0 : t0 + H + 1]
            a_win = a_seq[:, t0 : t0 + H]
            b_tilde = b_win + sigma_b * torch.randn_like(b_win)

            b_hat = b_tilde[:, 0].detach()
            loss_pred = obs.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_win[:, k])
                loss_pred = loss_pred + (b_hat - b_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H

            with freeze_params(pred):
                offset = torch.randint(1, B, (B, n_neg), device=DEVICE)
                neg_idx = (torch.arange(B, device=DEVICE).unsqueeze(1) + offset) % B
                a_all = torch.cat([a_win.unsqueeze(1), a_win[neg_idx]], dim=1)
                b_r = b_tilde[:, 0:1].expand(B, 1 + n_neg, d_b)
                loss_cf = obs.new_zeros(())
                loss_anc = obs.new_zeros(())
                tgt = torch.zeros(B, dtype=torch.long, device=DEVICE)
                for k in range(H):
                    b_r = pred(
                        b_r.reshape(B * (1 + n_neg), d_b),
                        a_all[:, :, k].reshape(B * (1 + n_neg), -1),
                    ).reshape(B, 1 + n_neg, d_b)
                    err = -(b_r - b_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau_b_def
                    loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                    loss_anc = loss_anc + (b_r[:, 0] - b_win[:, k + 1]).pow(2).sum(-1).mean() / H

            g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
            rate = b_win[:, 0].pow(2).sum(-1).mean()
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta_b_use * g) * rate
            last_metrics = {
                "loss_pred": float(loss_pred.item()),
                "loss_cf": float(loss_cf.item()),
                "gate": float(g.item()),
            }

        elif method == "memless_ace":
            y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, d_y)
            y_win = y_all[:, t0 : t0 + H + 1]
            a_win = a_seq[:, t0 : t0 + H]
            y_tilde = y_win + sigma_y * torch.randn_like(y_win)

            y_hat = y_tilde[:, 0].detach()
            loss_pred = obs.new_zeros(())
            for k in range(H):
                y_hat = pred(y_hat, a_win[:, k])
                loss_pred = loss_pred + (y_hat - y_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H

            with freeze_params(pred):
                offset = torch.randint(1, B, (B, n_neg), device=DEVICE)
                neg_idx = (torch.arange(B, device=DEVICE).unsqueeze(1) + offset) % B
                a_all = torch.cat([a_win.unsqueeze(1), a_win[neg_idx]], dim=1)
                y_r = y_tilde[:, 0:1].expand(B, 1 + n_neg, d_y)
                loss_cf = obs.new_zeros(())
                loss_anc = obs.new_zeros(())
                tgt = torch.zeros(B, dtype=torch.long, device=DEVICE)
                for k in range(H):
                    y_r = pred(
                        y_r.reshape(B * (1 + n_neg), d_y),
                        a_all[:, :, k].reshape(B * (1 + n_neg), -1),
                    ).reshape(B, 1 + n_neg, d_y)
                    err = -(y_r - y_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau_y_def
                    loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                    loss_anc = loss_anc + (y_r[:, 0] - y_win[:, k + 1]).pow(2).sum(-1).mean() / H

            g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
            rate = y_win[:, 0].pow(2).sum(-1).mean()
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta_y_use * g) * rate
            last_metrics = {
                "loss_pred": float(loss_pred.item()),
                "loss_cf": float(loss_cf.item()),
                "gate": float(g.item()),
            }

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    if cf_tail:
        last_metrics["loss_cf_mean50"] = float(np.mean(cf_tail))
    last_metrics["log_1_plus_K"] = float(math.log(1 + n_neg))
    return enc, belief, pred, readout, last_metrics


# ---------------------------------------------------------------------------
# Evaluation Suite
# ---------------------------------------------------------------------------
def measure_jacobian_ratio(
    enc: nn.Module, belief: BeliefEncoder | None, env: HiddenPhysicsPOMDP, t_eval: int = 16
) -> tuple[float, float, float | None]:
    """Measure ||db_t/do||, ||db_t/da||, and ratio ||db/do|| / ||db/da||."""
    set_seed(99)
    batch = env.sample_batch(64)
    obs = batch["obs"].clone().requires_grad_(True)
    a = batch["a"].clone().requires_grad_(True)
    B, T, _ = obs.shape
    y = enc(obs.reshape(B * T, -1)).reshape(B, T, -1)
    b = belief.forward_seq(y, a) if belief is not None else y
    scalar = b[:, t_eval].pow(2).sum()
    g_obs, g_a = torch.autograd.grad(scalar, [obs, a], allow_unused=True)
    norm_obs = float(g_obs.norm().item()) if g_obs is not None else 0.0
    norm_a = float(g_a.norm().item()) if g_a is not None else 0.0
    ratio = None if belief is None else float(norm_obs / (norm_a + 1e-8))
    return norm_obs, norm_a, ratio


def evaluate_model(
    method: str,
    enc: nn.Module,
    belief: BeliefEncoder | None,
    pred: nn.Module,
    readout: nn.Module | None,
    env: HiddenPhysicsPOMDP,
    train_metrics: dict[str, float],
    *,
    H: int = 4,
    y_space_rollout: bool = False,
    t_eval: int = 16,
    n_train: int = 1536,
    n_test: int = 768,
) -> dict[str, float | None]:
    enc.eval()
    if belief is not None:
        belief.eval()
    pred.eval()
    if readout is not None:
        readout.eval()

    set_seed(1234)
    tr = env.sample_batch(n_train)
    te = env.sample_batch(n_test)

    with torch.no_grad():
        def encode_batch(batch):
            obs = batch["obs"]
            a = batch["a"]
            B, T, _ = obs.shape
            y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, -1)
            b_all = belief.forward_seq(y_all, a) if belief is not None else y_all
            return y_all, b_all

        y_tr, b_tr = encode_batch(tr)
        y_te, b_te = encode_batch(te)

        Z_tr, Z_te = b_tr[:, t_eval], b_te[:, t_eval]
        s_tr, s_te = tr["s"][:, t_eval], te["s"][:, t_eval]
        u_tr, u_te = tr["u"], te["u"]
        d_tr, d_te = tr["d"][:, t_eval], te["d"][:, t_eval]
        ap_tr, ap_te = tr["a"][:, t_eval - 1], te["a"][:, t_eval - 1]

        r2_s = ridge_r2(Z_tr, s_tr, Z_te, s_te)
        r2_u_lin = ridge_r2(Z_tr, u_tr, Z_te, u_te)
        r2_d = ridge_r2(Z_tr, d_tr, Z_te, d_te)
        r2_a_prev = ridge_r2(Z_tr, ap_tr, Z_te, ap_te)

        # Even-parity |s^c| probes (for 1C Theorem 2 verification)
        r2_abs_s_b = ridge_r2(Z_tr, s_tr.abs(), Z_te, s_te.abs())
        r2_abs_s_y = ridge_r2(y_tr[:, t_eval], s_tr.abs(), y_te[:, t_eval], s_te.abs())

        # Spatial occlusion breakdown (1D)
        if env.cfg.occ_mode == "spatial":
            occ_tr = tr["m"][:, t_eval, 0] > 0.5
            occ_te = te["m"][:, t_eval, 0] > 0.5
            vis_tr = ~occ_tr
            vis_te = ~occ_te
            r2_s_occ = ridge_r2(Z_tr[occ_tr], s_tr[occ_tr], Z_te[occ_te], s_te[occ_te])
            r2_s_vis = ridge_r2(Z_tr[vis_tr], s_tr[vis_tr], Z_te[vis_te], s_te[vis_te])
        else:
            r2_s_occ = r2_s
            r2_s_vis = r2_s

        # 4-step open-loop rollout R2 in true s^c_{t_eval + H} space
        vis_dec_mask = tr["m"][:, 12, 0] < 0.5 if env.cfg.occ_mode == "spatial" else torch.ones(n_train, dtype=torch.bool)
        if method == "bace_jepa":
            W_dec = fit_ridge(y_tr[vis_dec_mask, 12], tr["s"][vis_dec_mask, 12])
            if y_space_rollout:
                y_hat = readout(b_te[:, t_eval])
                for k in range(H):
                    y_hat = pred(y_hat, te["a"][:, t_eval + k])
            else:
                b_hat = b_te[:, t_eval]
                for k in range(H):
                    b_hat = pred(b_hat, te["a"][:, t_eval + k])
                    y_hat = readout(b_hat)
            s_pred_H = (
                torch.cat([y_hat.double(), torch.ones(y_hat.shape[0], 1, dtype=torch.double)], dim=1) @ W_dec
            ).float()
        else:
            W_dec = fit_ridge(b_tr[vis_dec_mask, 12], tr["s"][vis_dec_mask, 12])
            z_hat = b_te[:, t_eval]
            for k in range(H):
                z_hat = pred(z_hat, te["a"][:, t_eval + k])
            s_pred_H = (
                torch.cat([z_hat.double(), torch.ones(z_hat.shape[0], 1, dtype=torch.double)], dim=1) @ W_dec
            ).float()

        s_true_H = te["s"][:, t_eval + H]
        rollout_r2 = float(
            1.0
            - (s_true_H - s_pred_H).pow(2).sum().item()
            / ((s_true_H - s_true_H.mean(0, keepdim=True)).pow(2).sum().item() + 1e-12)
        )

    # Nonlinear MLP probe for hidden parameter u / w
    set_seed(5678)
    r2_u_mlp = mlp_r2(Z_tr, u_tr, Z_te, u_te, steps=250)

    # Action-Leakage Jacobian ratio
    jac_obs, jac_act, jac_ratio = measure_jacobian_ratio(enc, belief, env, t_eval=t_eval)

    # 1-step Adaptive Goal-Reaching Control (target s* = 0)
    B_ctrl = 256
    s_now = te["s"][:B_ctrl, t_eval]
    u_now = te["u"][:B_ctrl]
    b_now = b_te[:B_ctrl, t_eval]
    W_f, b_f = W_dec[:-1].float(), W_dec[-1].float()

    a_opt = torch.zeros(B_ctrl, env.cfg.d_c, requires_grad=True)
    opt_a = torch.optim.Adam([a_opt], lr=0.2)
    for _ in range(40):
        opt_a.zero_grad()
        if method == "bace_jepa":
            if y_space_rollout:
                y_1 = pred(readout(b_now), a_opt)
            else:
                y_1 = readout(pred(b_now, a_opt))
            s_hat_1 = y_1 @ W_f + b_f
        else:
            z_1 = pred(b_now, a_opt)
            s_hat_1 = z_1 @ W_f + b_f
        s_hat_1.pow(2).sum(-1).mean().backward()
        opt_a.step()

    with torch.no_grad():
        a_chosen = a_opt.detach().clamp(-5.0, 5.0)
        if env.cfg.mode == "wind":
            s_next = env.cfg.alpha_c * s_now + a_chosen + u_now
            zero_ctrl_err = float((env.cfg.alpha_c * s_now + u_now).pow(2).sum(-1).mean().item())
        else:
            s_next = env.cfg.alpha_c * s_now + u_now * a_chosen
            zero_ctrl_err = float((env.cfg.alpha_c * s_now).pow(2).sum(-1).mean().item())
        ctrl_err = float(s_next.pow(2).sum(-1).mean().item())

    out: dict[str, float | None] = {
        "r2_s": r2_s,
        "r2_s_occ": r2_s_occ,
        "r2_s_vis": r2_s_vis,
        "r2_u_lin": r2_u_lin,
        "r2_u_mlp": r2_u_mlp,
        "r2_d": r2_d,
        "r2_a_prev": r2_a_prev,
        "r2_abs_s_b": r2_abs_s_b,
        "r2_abs_s_y": r2_abs_s_y,
        "jac_obs": jac_obs,
        "jac_act": jac_act,
        "jac_ratio": jac_ratio,
        "rollout_r2": rollout_r2,
        "ctrl_err": ctrl_err,
        "zero_ctrl_err": zero_ctrl_err,
    }
    for k in ("loss_cf", "loss_cf_mean50", "log_1_plus_K", "gate"):
        if k in train_metrics:
            out[k] = float(train_metrics[k])
    return out


# ---------------------------------------------------------------------------
# Aggregation & Welch t-test Statistics
# ---------------------------------------------------------------------------
def aggregate_seeds(seed_results: list[dict[str, float | None]], metrics: list[str]) -> dict[str, dict]:
    agg: dict[str, dict] = {}
    for m in metrics:
        vals = [r[m] for r in seed_results if r.get(m) is not None]
        if not vals:
            agg[m] = {"mean": None, "std": None, "raw": []}
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        agg[m] = {"mean": mean_v, "std": std_v, "raw": [float(x) for x in arr]}
    return agg


def welch_p_value(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if np.allclose(arr_a, arr_a[0]) and np.allclose(arr_b, arr_b[0]):
        return 1.0 if np.isclose(arr_a[0], arr_b[0]) else 0.0
    _, p = stats.ttest_ind(arr_a, arr_b, equal_var=False)
    if not np.isfinite(p):
        return 1.0
    return float(p)


def compute_welch_vs_ref(
    summary: dict[str, dict[str, dict]], ref_name: str, metrics: list[str]
) -> dict[str, dict[str, float | None]]:
    pvals: dict[str, dict[str, float | None]] = {}
    ref = summary[ref_name]
    for name, agg in summary.items():
        if name == ref_name:
            continue
        pvals[name] = {}
        for m in metrics:
            pvals[name][m] = welch_p_value(ref[m]["raw"], agg[m]["raw"])
    return pvals


def fmt_ms(d: dict, decimals: int = 3) -> str:
    if d["mean"] is None:
        return "N/A"
    return f"{d['mean']:.{decimals}f}±{d['std']:.{decimals}f}"


def print_summary_table(title: str, summary: dict[str, dict[str, dict]], cols: list[tuple[str, str, int]]):
    print(f"\n{'=' * 120}")
    print(f"  {title}")
    print(f"{'=' * 120}")
    hdr = f"{'Method':<34}" + "".join(f" | {label:>{max(len(label), 13)}}" for _, label, _ in cols)
    print(hdr)
    print("-" * len(hdr))
    for name, agg in summary.items():
        row = f"{name:<34}"
        for key, label, dec in cols:
            w = max(len(label), 13)
            row += f" | {fmt_ms(agg[key], dec):>{w}}"
        print(row)


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    STEPS = 1000
    BATCH_SIZE = 96
    N_NEG = 31

    all_results: dict = {
        "meta": {
            "seeds": SEEDS,
            "steps": STEPS,
            "batch_size": BATCH_SIZE,
            "n_neg": N_NEG,
            "H": 4,
            "d_y": 8,
            "d_b": 16,
            "lr": 3e-3,
            "log_1_plus_K": float(math.log(1 + N_NEG)),
        },
        "experiments": {},
    }

    four_methods = [
        ("RNN-LeWM (SIGReg)", "rnn_lewm", {}),
        ("Naive-Rec-ACE", "naive_rec_ace", {}),
        ("Memless-ACE", "memless_ace", {}),
        ("BACE-JEPA", "bace_jepa", {}),
    ]

    # =======================================================================
    # 1A: Hidden Continuous Actuator Gain (u ~ U[0.3, 2.0]^2 + Slow Distractor)
    # =======================================================================
    print("\n[1A] Running Hidden Continuous Actuator Gain (3 seeds x 4 methods)...", flush=True)
    env_1a = HiddenPhysicsPOMDP(POMDPConfig(mode="gain", occ_mode="none"), env_seed=10)
    metrics_1a = ["r2_s", "r2_u_lin", "r2_u_mlp", "r2_d", "r2_a_prev", "jac_ratio", "rollout_r2", "ctrl_err"]
    raw_1a: dict[str, list[dict]] = {}
    for label, m_key, kw in four_methods:
        raw_1a[label] = []
        for s in SEEDS:
            enc, bel, prd, rdt, met = train_model(
                m_key, env_1a, seed=s, steps=STEPS, batch_size=BATCH_SIZE, n_neg=N_NEG, **kw
            )
            res = evaluate_model(m_key, enc, bel, prd, rdt, env_1a, met)
            raw_1a[label].append(res)
    sum_1a = {label: aggregate_seeds(raw_1a[label], metrics_1a) for label, _, _ in four_methods}
    p_1a = compute_welch_vs_ref(sum_1a, "BACE-JEPA", metrics_1a)
    all_results["experiments"]["1A_hidden_gain"] = {
        "raw": raw_1a,
        "summary": sum_1a,
        "welch_p_vs_bace_jepa": p_1a,
    }
    print_summary_table(
        "1A: Hidden Continuous Actuator Gain u ~ U[0.3, 2.0]^2 + Slow Distractor (3 seeds)",
        sum_1a,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("r2_a_prev", "R2(a_t-1)", 3),
            ("jac_ratio", "||db/do||/||db/da||", 2),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # =======================================================================
    # 1B: Zero-Mean Hidden Wind (w ~ U[-1.5, 1.5]^2 + Slow Distractor)
    # =======================================================================
    print("\n[1B] Running Zero-Mean Hidden Wind (3 seeds x 4 methods)...", flush=True)
    env_1b = HiddenPhysicsPOMDP(POMDPConfig(mode="wind", occ_mode="none"), env_seed=31)
    metrics_1b = ["r2_s", "r2_u_lin", "r2_u_mlp", "r2_d", "rollout_r2", "ctrl_err"]
    raw_1b: dict[str, list[dict]] = {}
    for label, m_key, kw in four_methods:
        raw_1b[label] = []
        for s in SEEDS:
            enc, bel, prd, rdt, met = train_model(
                m_key, env_1b, seed=s, steps=STEPS, batch_size=BATCH_SIZE, n_neg=N_NEG, **kw
            )
            res = evaluate_model(m_key, enc, bel, prd, rdt, env_1b, met)
            raw_1b[label].append(res)
    sum_1b = {label: aggregate_seeds(raw_1b[label], metrics_1b) for label, _, _ in four_methods}
    p_1b = compute_welch_vs_ref(sum_1b, "BACE-JEPA", metrics_1b)
    all_results["experiments"]["1B_hidden_wind"] = {
        "raw": raw_1b,
        "summary": sum_1b,
        "welch_p_vs_bace_jepa": p_1b,
    }
    print_summary_table(
        "1B: Zero-Mean Hidden Wind w ~ U[-1.5, 1.5]^2 + Slow Distractor (3 seeds)",
        sum_1b,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(w)_lin", 3),
            ("r2_u_mlp", "R2(w)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # =======================================================================
    # 1C: Theorem 2 Identifiability Boundary (Sign-Flip u in {-1, +1}^2)
    # =======================================================================
    print("\n[1C] Running Theorem 2 Identifiability Boundary (Sign-Flip, 3 seeds x 2 encoders)...", flush=True)
    env_1c = HiddenPhysicsPOMDP(POMDPConfig(mode="sign", occ_mode="none"), env_seed=30)
    methods_1c = [
        ("BACE-JEPA (Pure Linear Enc)", "bace_jepa", {"enc_type": "linear"}),
        ("BACE-JEPA (MLP Enc)", "bace_jepa", {"enc_type": "mlp"}),
    ]
    metrics_1c = ["loss_cf_mean50", "r2_s", "r2_abs_s_y", "r2_abs_s_b", "r2_u_lin", "r2_u_mlp", "r2_d"]
    raw_1c: dict[str, list[dict]] = {}
    for label, m_key, kw in methods_1c:
        raw_1c[label] = []
        for s in SEEDS:
            enc, bel, prd, rdt, met = train_model(
                m_key, env_1c, seed=s, steps=STEPS, batch_size=BATCH_SIZE, n_neg=N_NEG, **kw
            )
            res = evaluate_model(m_key, enc, bel, prd, rdt, env_1c, met)
            raw_1c[label].append(res)
    sum_1c = {label: aggregate_seeds(raw_1c[label], metrics_1c) for label, _, _ in methods_1c}
    p_1c = compute_welch_vs_ref(sum_1c, "BACE-JEPA (Pure Linear Enc)", metrics_1c)
    all_results["experiments"]["1C_identifiability_boundary"] = {
        "log_1_plus_K": float(math.log(1 + N_NEG)),
        "raw": raw_1c,
        "summary": sum_1c,
        "welch_p_linear_vs_mlp": p_1c,
    }
    print_summary_table(
        f"1C: Theorem 2 Sign-Flip Boundary u in {{-1,+1}}^2 [ln(1+K) = {math.log(1 + N_NEG):.3f}] (3 seeds)",
        sum_1c,
        [
            ("loss_cf_mean50", "L_CF(last50)", 3),
            ("r2_s", "R2(s^c)", 3),
            ("r2_abs_s_y", "R2(|s^c|)_y", 3),
            ("r2_abs_s_b", "R2(|s^c|)_b", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
        ],
    )

    # =======================================================================
    # 1D: Spatial Pillar Occlusion (|s^c_0| < 0.6) + Hidden Gain + Slow Distractor
    # =======================================================================
    print("\n[1D] Running Spatial Pillar Occlusion (3 seeds x 4 methods)...", flush=True)
    env_1d = HiddenPhysicsPOMDP(POMDPConfig(mode="gain", occ_mode="spatial", pillar_half_width=0.6), env_seed=21)
    metrics_1d = ["r2_s_occ", "r2_s_vis", "r2_u_lin", "r2_u_mlp", "r2_d", "rollout_r2", "ctrl_err"]
    raw_1d: dict[str, list[dict]] = {}
    for label, m_key, kw in four_methods:
        raw_1d[label] = []
        for s in SEEDS:
            enc, bel, prd, rdt, met = train_model(
                m_key, env_1d, seed=s, steps=STEPS, batch_size=BATCH_SIZE, n_neg=N_NEG, **kw
            )
            res = evaluate_model(m_key, enc, bel, prd, rdt, env_1d, met)
            raw_1d[label].append(res)
    sum_1d = {label: aggregate_seeds(raw_1d[label], metrics_1d) for label, _, _ in four_methods}
    p_1d = compute_welch_vs_ref(sum_1d, "BACE-JEPA", metrics_1d)
    all_results["experiments"]["1D_spatial_occlusion"] = {
        "raw": raw_1d,
        "summary": sum_1d,
        "welch_p_vs_bace_jepa": p_1d,
    }
    print_summary_table(
        "1D: Spatial Pillar Occlusion (|s^c_0| < 0.6) + Hidden Gain + Slow Distractor (3 seeds)",
        sum_1d,
        [
            ("r2_s_occ", "R2(s^c_occ)", 3),
            ("r2_s_vis", "R2(s^c_vis)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # =======================================================================
    # 1E: 5-Variant Geometric-Trap Ablations on 1A (3 seeds)
    # =======================================================================
    print("\n[1E] Running 5-Variant Geometric-Trap Ablations on 1A (3 seeds x 5 ablations)...", flush=True)
    ablations_1e = [
        ("w/ y-space rollout (Trap 1)", {"y_space_rollout": True}),
        ("w/o Belief IB (beta_b=0, sigma_b=0)", {"beta_b": 0.0, "sigma_b": 0.0}),
        ("w/o Self-Gating (g=1)", {"no_gate": True}),
        ("w/o Positive Anchor (lam_anc=0)", {"lam_anc": 0.0}),
        ("w/ sg(y) into GRU", {"detach_y_in_gru": True}),
    ]
    raw_1e: dict[str, list[dict]] = {"BACE-JEPA (Full)": raw_1a["BACE-JEPA"]}
    for label, kw in ablations_1e:
        raw_1e[label] = []
        for s in SEEDS:
            enc, bel, prd, rdt, met = train_model(
                "bace_jepa", env_1a, seed=s, steps=STEPS, batch_size=BATCH_SIZE, n_neg=N_NEG, **kw
            )
            res = evaluate_model(
                "bace_jepa",
                enc,
                bel,
                prd,
                rdt,
                env_1a,
                met,
                y_space_rollout=kw.get("y_space_rollout", False),
            )
            raw_1e[label].append(res)
    sum_1e = {label: aggregate_seeds(raw_1e[label], metrics_1a) for label in raw_1e}
    p_1e = compute_welch_vs_ref(sum_1e, "BACE-JEPA (Full)", metrics_1a)
    all_results["experiments"]["1E_ablations"] = {
        "raw": raw_1e,
        "summary": sum_1e,
        "welch_p_vs_full": p_1e,
    }
    print_summary_table(
        "1E: 5-Variant Geometric-Trap Ablations on 1A (3 seeds)",
        sum_1e,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("r2_a_prev", "R2(a_t-1)", 3),
            ("jac_ratio", "||db/do||/||db/da||", 2),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    elapsed = time.time() - t_start
    all_results["meta"]["elapsed_seconds"] = float(elapsed)

    out_path = REPO_ROOT / "results" / "exp1_lg_pomdp.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, allow_nan=False)

    print(f"\nSaved all results to {out_path} (total runtime: {elapsed:.1f}s)")


if __name__ == "__main__":
    main()

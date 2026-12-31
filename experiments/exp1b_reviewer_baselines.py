"""
Experiment 1B for BACE-JEPA:
Reviewer-Proof Killer Baselines, Online In-Context System-ID Curve,
Clean Zero-Mean Wind Fix (1B-Clean), and 1D Occlusion Control Split.

Matches the exact 1A / 1B / 1D setup from exp1_lg_pomdp.py:
  - 3 seeds: [0, 1, 2]
  - 1000 training steps, batch_size=96, n_neg=31, H=4, d_y=8, d_b=16, lr=3e-3
  - Parallelized across CPU workers (torch.set_num_threads(1)) for <60s total runtime.

Saves all raw multi-seed results, mean +/- std (ddof=1), and Welch t-test p-values to:
  /Users/michiel/Developer/play/jepa/bace-jepa/results/exp1b_reviewer_baselines.json
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bace_jepa import bace_jepa_loss, freeze_params, scale_hyperparams

DEVICE = torch.device("cpu")
SEEDS = [0, 1, 2]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Environment (exact match to exp1_lg_pomdp.py + wind_scale support)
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
    d_scale: float = 3.0
    wind_scale: float = 1.0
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
        self.W = Q[:, :in_dim].T.contiguous()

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
                s[:, t + 1] = c.alpha_c * s[:, t] + a[:, t] + c.wind_scale * u + c.sigma_c * torch.randn(B, c.d_c)
            else:
                s[:, t + 1] = c.alpha_c * s[:, t] + u * a[:, t] + c.sigma_c * torch.randn(B, c.d_c)
            d[:, t + 1] = c.alpha_d * d[:, t] + c.sigma_d * torch.randn(B, c.d_d)

        m = torch.zeros(B, T, 1)
        if c.occ_mode == "spatial":
            m = (s[:, :, 0:1].abs() < c.pillar_half_width).float()
            m[:, 0, :] = 0.0

        has_m = c.occ_mode != "none"
        s_vis = s * (1.0 - m) if has_m else s
        if has_m:
            raw = torch.cat([s_vis, c.d_scale * d, m], dim=-1)
        else:
            raw = torch.cat([s_vis, c.d_scale * d], dim=-1)
        obs = raw @ self.W
        return {"obs": obs, "a": a, "s": s, "d": d, "u": u, "m": m}


# ---------------------------------------------------------------------------
# Probes (exact match to exp1_lg_pomdp.py)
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
# Architectures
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


class BeliefEncoder(nn.Module):
    """Causal GRU mapping (y_{0:t}, a_{0:t-1}) -> b_t."""

    def __init__(self, d_y: int, d_a: int, d_b: int, d_hid: int = 64):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_hid, batch_first=True)
        self.proj = nn.Linear(d_hid, d_b)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_seq.shape
        d_a = a_seq.shape[-1]
        a_prev = torch.zeros(B, L, d_a, device=y_seq.device, dtype=y_seq.dtype)
        if L > 1:
            a_prev[:, 1:] = a_seq[:, : L - 1]
        inp = torch.cat([y_seq, a_prev], dim=-1)
        h, _ = self.gru(inp)
        return self.proj(h)

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(y_hist, a_hist)[:, -1]


class ObsOnlyBeliefEncoder(nn.Module):
    """Causal GRU over y_{0:t} WITHOUT past actions a_{0:t-1}."""

    def __init__(self, d_y: int, d_b: int, d_hid: int = 64):
        super().__init__()
        self.gru = nn.GRU(d_y, d_hid, batch_first=True)
        self.proj = nn.Linear(d_hid, d_b)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor | None = None) -> torch.Tensor:
        h, _ = self.gru(y_seq)
        return self.proj(h)

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_seq(y_hist)[:, -1]


class FrameStackEncoder(nn.Module):
    """Memoryless MLP stacking K past observations (o_{t-K+1:t}) and K-1 past actions (a_{t-K+1:t-1})."""

    def __init__(self, d_obs: int, d_a: int, d_b: int, K: int = 4, d_hid: int = 64):
        super().__init__()
        self.K = K
        self.d_obs = d_obs
        self.d_a = d_a
        in_dim = K * d_obs + (K - 1) * d_a
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_b),
        )

    def _build_window(self, obs_seq: torch.Tensor, a_seq: torch.Tensor, t: int) -> torch.Tensor:
        B = obs_seq.shape[0]
        K = self.K
        o_chunks = []
        for offset in range(K - 1, -1, -1):
            idx = t - offset
            if idx >= 0:
                o_chunks.append(obs_seq[:, idx])
            else:
                o_chunks.append(torch.zeros(B, self.d_obs, device=obs_seq.device, dtype=obs_seq.dtype))
        a_chunks = []
        for offset in range(K - 1, 0, -1):
            idx = t - offset
            if idx >= 0:
                a_chunks.append(a_seq[:, idx])
            else:
                a_chunks.append(torch.zeros(B, self.d_a, device=obs_seq.device, dtype=obs_seq.dtype))
        return torch.cat(o_chunks + a_chunks, dim=-1)

    def forward_at(self, obs_seq: torch.Tensor, a_seq: torch.Tensor, t: int) -> torch.Tensor:
        return self.net(self._build_window(obs_seq, a_seq, t))

    def forward_seq(self, obs_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = obs_seq.shape
        windows = torch.stack([self._build_window(obs_seq, a_seq, t) for t in range(T)], dim=1)
        return self.net(windows.reshape(B * T, -1)).reshape(B, T, -1)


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


class InverseDynamicsHead(nn.Module):
    """Separate inverse-dynamics head predicting a_{t+k} from (b_t, y_{t+k+1}, step_onehot(k))."""

    def __init__(self, d_b: int, d_y: int, H: int, d_a: int, d_hid: int = 64):
        super().__init__()
        self.H = H
        self.net = nn.Sequential(
            nn.Linear(d_b + d_y + H, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_a),
        )

    def forward(self, b: torch.Tensor, y_fut_k: torch.Tensor, k: int) -> torch.Tensor:
        e_k = torch.zeros(b.shape[0], self.H, device=b.device, dtype=b.dtype)
        e_k[:, k] = 1.0
        return self.net(torch.cat([b, y_fut_k, e_k], dim=-1))


class ObsDecoder(nn.Module):
    """Observation reconstruction decoder D(b_t) -> o_t for Obs-Recon RSSM."""

    def __init__(self, d_b: int, d_obs: int, d_hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_b, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_obs),
        )

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        return self.net(b)


def sigreg_cov_loss(z: torch.Tensor) -> torch.Tensor:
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
    lam_anc: float = 0.05,
    lr: float = 3e-3,
):
    set_seed(seed)
    c = env.cfg

    enc: nn.Module = ObsEncoder(c.d_obs, d_y).to(DEVICE)
    belief: nn.Module | None = None
    readout: nn.Module | None = None
    extra: nn.Module | None = None  # inv_head or obs_dec

    if method == "bace_jepa":
        belief = BeliefEncoder(d_y, c.d_c, d_b).to(DEVICE)
        pred: nn.Module = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        readout = ObsReadout(d_b, d_y).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(readout.parameters())
    elif method == "obs_only_rnn_bace":
        belief = ObsOnlyBeliefEncoder(d_y, d_b).to(DEVICE)
        pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        readout = ObsReadout(d_b, d_y).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(readout.parameters())
    elif method == "framestack_ace":
        belief = FrameStackEncoder(c.d_obs, c.d_c, d_b, K=4).to(DEVICE)
        pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        readout = ObsReadout(d_b, d_y).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(readout.parameters())
    elif method == "asym_rec_actionnce":
        belief = BeliefEncoder(d_y, c.d_c, d_b).to(DEVICE)
        pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        readout = ObsReadout(d_b, d_y).to(DEVICE)
        extra = InverseDynamicsHead(d_b, d_y, H, c.d_c).to(DEVICE)
        params = (
            list(enc.parameters())
            + list(belief.parameters())
            + list(pred.parameters())
            + list(readout.parameters())
            + list(extra.parameters())
        )
    elif method == "obs_recon_rssm":
        belief = BeliefEncoder(d_y, c.d_c, d_b).to(DEVICE)
        pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        extra = ObsDecoder(d_b, c.d_obs).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(extra.parameters())
    elif method == "rnn_lewm":
        belief = BeliefEncoder(d_y, c.d_c, d_b).to(DEVICE)
        pred = ResidualPredictor(d_b, c.d_c).to(DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters())
    elif method == "memless_ace":
        pred = ResidualPredictor(d_y, c.d_c).to(DEVICE)
        params = list(enc.parameters()) + list(pred.parameters())
    else:
        raise ValueError(f"Unknown method: {method}")

    opt = torch.optim.Adam(params, lr=lr)
    tau_y_def, beta_y_def = scale_hyperparams(d_y)
    _, beta_b_def = scale_hyperparams(d_b)

    for _ in range(steps):
        batch = env.sample_batch(batch_size)
        obs = batch["obs"].to(DEVICE)
        a_seq = batch["a"].to(DEVICE)
        B, T, _ = obs.shape
        t0 = int(torch.randint(8, T - H, (1,)).item())

        if method in ("bace_jepa", "obs_only_rnn_bace"):
            x_sub = obs[:, : t0 + H + 1]
            a_sub = a_seq[:, : t0 + H]
            loss, _ = bace_jepa_loss(
                obs_enc=enc,
                belief_enc=belief,
                dyn_pred=pred,
                obs_readout=readout,
                x_seq=x_sub,
                a_seq=a_sub,
                t_anchor=t0,
                n_neg=n_neg,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                beta_y=beta_y_def,
                beta_b=beta_b_def,
                lam_anc=lam_anc,
            )

        elif method == "framestack_ace":
            x_sub = obs[:, : t0 + H + 1]
            a_sub = a_seq[:, : t0 + H]
            loss, _ = bace_jepa_loss(
                obs_enc=enc,
                belief_enc=lambda _yh, ah: belief.forward_at(x_sub[:, : t0 + 1], ah, t0),
                dyn_pred=pred,
                obs_readout=readout,
                x_seq=x_sub,
                a_seq=a_sub,
                t_anchor=t0,
                n_neg=n_neg,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                beta_y=beta_y_def,
                beta_b=beta_b_def,
                lam_anc=lam_anc,
            )

        elif method == "asym_rec_actionnce":
            x_sub = obs[:, : t0 + H + 1]
            a_sub = a_seq[:, : t0 + H]
            y_all = enc(x_sub.flatten(0, 1)).reshape(B, t0 + H + 1, d_y)
            y_hist = y_all[:, : t0 + 1]
            a_hist = a_sub[:, :t0]
            y_fut = y_all[:, t0 + 1 :]
            a_fut = a_sub[:, t0:]

            b_t = belief(y_hist, a_hist)
            y_fut_tilde = y_fut + sigma_y * torch.randn_like(y_fut)
            b_tilde = b_t + sigma_b * torch.randn_like(b_t)

            # Separate forward world model on detached latents
            b_hat = b_tilde.detach()
            loss_pred = y_all.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_fut[:, k])
                y_hat = readout(b_hat)
                loss_pred = loss_pred + (y_hat - y_fut[:, k].detach()).pow(2).sum(-1).mean() / H

            # Separate inverse-dynamics head predicting a_{t+k} from (b_t, y_{t+k+1}) via ActionNCE
            offset = torch.randint(1, B, (B, n_neg), device=DEVICE)
            neg_idx = (torch.arange(B, device=DEVICE).unsqueeze(1) + offset) % B
            a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)  # (B, 1+K, H, d_a)
            tgt = torch.zeros(B, dtype=torch.long, device=DEVICE)
            tau_a = 0.25
            loss_cf = y_all.new_zeros(())
            loss_anc = y_all.new_zeros(())
            for k in range(H):
                a_hat = extra(b_tilde, y_fut_tilde[:, k], k)  # (B, d_a)
                err = -(a_hat.unsqueeze(1) - a_all[:, :, k]).pow(2).sum(-1) / tau_a
                loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
                loss_anc = loss_anc + (a_hat - a_fut[:, k]).pow(2).sum(-1).mean() / H

            g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
            rate_y = y_all.pow(2).sum(-1).mean()
            rate_b = b_t.pow(2).sum(-1).mean()
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + g * (beta_y_def * rate_y + beta_b_def * rate_b)

        elif method == "obs_recon_rssm":
            y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, d_y)
            b_all = belief.forward_seq(y_all, a_seq)
            b_win = b_all[:, t0 : t0 + H + 1]
            o_win = obs[:, t0 : t0 + H + 1]
            loss_rec = (extra(b_win) - o_win).pow(2).sum(-1).mean()

            b_hat = b_all[:, t0]
            loss_lat = obs.new_zeros(())
            loss_obs_pred = obs.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_seq[:, t0 + k])
                loss_lat = loss_lat + (b_hat - b_all[:, t0 + k + 1].detach()).pow(2).sum(-1).mean() / H
                loss_obs_pred = loss_obs_pred + (extra(b_hat) - obs[:, t0 + k + 1]).pow(2).sum(-1).mean() / H
            loss = loss_rec + loss_lat + loss_obs_pred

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
            loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta_y_def * g) * rate

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    return enc, belief, pred, readout


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
def encode_sequence(method: str, enc: nn.Module, belief: nn.Module | None, batch: dict[str, torch.Tensor]):
    obs = batch["obs"]
    a = batch["a"]
    B, T, _ = obs.shape
    y_all = enc(obs.reshape(B * T, -1)).reshape(B, T, -1)
    if method == "framestack_ace":
        b_all = belief.forward_seq(obs, a)
    elif belief is not None:
        b_all = belief.forward_seq(y_all, a)
    else:
        b_all = y_all
    return y_all, b_all


def run_1step_control(
    uses_readout: bool,
    pred: nn.Module,
    readout: nn.Module | None,
    W_dec: torch.Tensor,
    b_now: torch.Tensor,
    s_now: torch.Tensor,
    u_now: torch.Tensor,
    env: HiddenPhysicsPOMDP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns per-sample squared control error (B,) and zero-action error (B,)."""
    W_f, b_f = W_dec[:-1].float(), W_dec[-1].float()
    a_opt = torch.zeros(b_now.shape[0], env.cfg.d_c, requires_grad=True)
    opt_a = torch.optim.Adam([a_opt], lr=0.2)
    for _ in range(40):
        opt_a.zero_grad()
        if uses_readout:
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
            s_next = env.cfg.alpha_c * s_now + a_chosen + env.cfg.wind_scale * u_now
            zero_err = (env.cfg.alpha_c * s_now + env.cfg.wind_scale * u_now).pow(2).sum(-1)
        else:
            s_next = env.cfg.alpha_c * s_now + u_now * a_chosen
            zero_err = (env.cfg.alpha_c * s_now).pow(2).sum(-1)
        ctrl_err_vec = s_next.pow(2).sum(-1)
    return ctrl_err_vec, zero_err


def evaluate_model(
    method: str,
    enc: nn.Module,
    belief: nn.Module | None,
    pred: nn.Module,
    readout: nn.Module | None,
    env: HiddenPhysicsPOMDP,
    *,
    H: int = 4,
    t_eval: int = 16,
    n_train: int = 1536,
    n_test: int = 768,
    eval_in_context_curve: bool = False,
) -> dict:
    enc.eval()
    if belief is not None:
        belief.eval()
    pred.eval()
    if readout is not None:
        readout.eval()

    set_seed(1234)
    tr = env.sample_batch(n_train)
    te = env.sample_batch(n_test)

    uses_readout = readout is not None

    with torch.no_grad():
        y_tr, b_tr = encode_sequence(method, enc, belief, tr)
        y_te, b_te = encode_sequence(method, enc, belief, te)

        Z_tr, Z_te = b_tr[:, t_eval], b_te[:, t_eval]
        s_tr, s_te = tr["s"][:, t_eval], te["s"][:, t_eval]
        u_tr, u_te = tr["u"], te["u"]
        d_tr, d_te = tr["d"][:, t_eval], te["d"][:, t_eval]

        r2_s = ridge_r2(Z_tr, s_tr, Z_te, s_te)
        r2_u_lin = ridge_r2(Z_tr, u_tr, Z_te, u_te)
        r2_d = ridge_r2(Z_tr, d_tr, Z_te, d_te)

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

        vis_dec_mask = (
            tr["m"][:, 12, 0] < 0.5
            if env.cfg.occ_mode == "spatial"
            else torch.ones(n_train, dtype=torch.bool)
        )
        if uses_readout:
            W_dec = fit_ridge(y_tr[vis_dec_mask, 12], tr["s"][vis_dec_mask, 12])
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

    set_seed(5678)
    r2_u_mlp = mlp_r2(Z_tr, u_tr, Z_te, u_te, steps=250)

    # Control evaluation (use all n_test=768 for spatial occlusion split; 256 otherwise matching exp1)
    B_ctrl = n_test if env.cfg.occ_mode == "spatial" else 256
    ctrl_vec, zero_vec = run_1step_control(
        uses_readout,
        pred,
        readout,
        W_dec,
        b_te[:B_ctrl, t_eval],
        te["s"][:B_ctrl, t_eval],
        te["u"][:B_ctrl],
        env,
    )
    ctrl_err = float(ctrl_vec.mean().item())
    zero_ctrl_err = float(zero_vec.mean().item())

    out: dict = {
        "r2_s": r2_s,
        "r2_s_occ": r2_s_occ,
        "r2_s_vis": r2_s_vis,
        "r2_u_lin": r2_u_lin,
        "r2_u_mlp": r2_u_mlp,
        "r2_d": r2_d,
        "rollout_r2": rollout_r2,
        "ctrl_err": ctrl_err,
        "zero_ctrl_err": zero_ctrl_err,
    }

    if env.cfg.occ_mode == "spatial":
        occ_mask = te["m"][:B_ctrl, t_eval, 0] > 0.5
        vis_mask = ~occ_mask
        out["ctrl_err_occ"] = float(ctrl_vec[occ_mask].mean().item())
        out["ctrl_err_vis"] = float(ctrl_vec[vis_mask].mean().item())
        out["zero_ctrl_err_occ"] = float(zero_vec[occ_mask].mean().item())
        out["zero_ctrl_err_vis"] = float(zero_vec[vis_mask].mean().item())
        out["n_occ"] = int(occ_mask.sum().item())
        out["n_vis"] = int(vis_mask.sum().item())

    if eval_in_context_curve:
        t_list = [0, 1, 2, 4, 8, 12, 16]
        curve: dict[str, dict[str, float]] = {}
        for t in t_list:
            Zt_tr, Zt_te = b_tr[:, t], b_te[:, t]
            st_tr, st_te = tr["s"][:, t], te["s"][:, t]
            r2_s_t = ridge_r2(Zt_tr, st_tr, Zt_te, st_te)
            r2_u_lin_t = ridge_r2(Zt_tr, u_tr, Zt_te, u_te)
            set_seed(5678 + t)
            r2_u_mlp_t = mlp_r2(Zt_tr, u_tr, Zt_te, u_te, steps=250)
            c_vec_t, z_vec_t = run_1step_control(
                uses_readout,
                pred,
                readout,
                W_dec,
                b_te[:256, t],
                te["s"][:256, t],
                te["u"][:256],
                env,
            )
            ce_t = float(c_vec_t.mean().item())
            ze_t = float(z_vec_t.mean().item())
            curve[str(t)] = {
                "r2_u_lin": r2_u_lin_t,
                "r2_u_mlp": r2_u_mlp_t,
                "r2_s": r2_s_t,
                "ctrl_err": ce_t,
                "zero_ctrl_err": ze_t,
                "ctrl_err_norm": float(ce_t / (ze_t + 1e-12)),
            }
        out["in_context_curve"] = curve

    return out


# ---------------------------------------------------------------------------
# Worker Function for Parallel Execution
# ---------------------------------------------------------------------------
def _run_job(job: dict) -> tuple[str, str, int, dict]:
    torch.set_num_threads(1)
    exp_key = job["exp_key"]
    label = job["label"]
    method = job["method"]
    seed = job["seed"]
    cfg = POMDPConfig(**job["cfg"])
    env = HiddenPhysicsPOMDP(cfg, env_seed=job["env_seed"])

    enc, bel, prd, rdt = train_model(
        method,
        env,
        seed=seed,
        steps=job["steps"],
        batch_size=job["batch_size"],
        n_neg=job["n_neg"],
    )
    res = evaluate_model(
        method,
        enc,
        bel,
        prd,
        rdt,
        env,
        eval_in_context_curve=job.get("eval_in_context_curve", False),
    )
    return exp_key, label, seed, res


# ---------------------------------------------------------------------------
# Aggregation & Pretty-Printing
# ---------------------------------------------------------------------------
def aggregate_seeds(seed_results: list[dict], metrics: list[str]) -> dict[str, dict]:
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
    print(f"\n{'=' * 116}")
    print(f"  {title}")
    print(f"{'=' * 116}")
    hdr = f"{'Method':<30}" + "".join(f" | {label:>{max(len(label), 13)}}" for _, label, _ in cols)
    print(hdr)
    print("-" * len(hdr))
    for name, agg in summary.items():
        row = f"{name:<30}"
        for key, label, dec in cols:
            w = max(len(label), 13)
            row += f" | {fmt_ms(agg[key], dec):>{w}}"
        print(row)


def main():
    t_start = time.time()
    STEPS = 1000
    BATCH_SIZE = 96
    N_NEG = 31

    cfg_1a = dict(mode="gain", occ_mode="none")
    cfg_1b_clean = dict(mode="wind", occ_mode="none", alpha_c=0.5, wind_scale=0.5, d_scale=5.0)
    cfg_1d = dict(mode="gain", occ_mode="spatial", pillar_half_width=0.6)

    # Diagnostic check for 1B-Clean single-frame leakage
    set_seed(1234)
    env_1b_diag = HiddenPhysicsPOMDP(POMDPConfig(**cfg_1b_clean), env_seed=31)
    tr_d = env_1b_diag.sample_batch(1536)
    te_d = env_1b_diag.sample_batch(768)
    diag_r2_w_from_s = ridge_r2(tr_d["s"][:, 16], tr_d["u"], te_d["s"][:, 16], te_d["u"])
    diag_r2_w_from_o = ridge_r2(tr_d["obs"][:, 16], tr_d["u"], te_d["obs"][:, 16], te_d["u"])
    print(
        f"[Diagnostic 1B-Clean] Single-frame leakage: R2(w | s_16) = {diag_r2_w_from_s:.3f}, "
        f"R2(w | o_16) = {diag_r2_w_from_o:.3f}",
        flush=True,
    )

    jobs: list[dict] = []

    # 1. Killer Baselines on 1A (+ BACE-JEPA with in-context curve)
    methods_1a = [
        ("Obs-Only RNN-BACE", "obs_only_rnn_bace", False),
        ("Asym-Rec-ActionNCE", "asym_rec_actionnce", False),
        ("FrameStack-ACE (Asym K=4)", "framestack_ace", False),
        ("Obs-Recon RSSM", "obs_recon_rssm", False),
        ("BACE-JEPA", "bace_jepa", True),
    ]
    for label, m_key, do_curve in methods_1a:
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "1A_killer_baselines",
                    "label": label,
                    "method": m_key,
                    "seed": s,
                    "cfg": cfg_1a,
                    "env_seed": 10,
                    "steps": STEPS,
                    "batch_size": BATCH_SIZE,
                    "n_neg": N_NEG,
                    "eval_in_context_curve": do_curve,
                }
            )

    # 3. Clean Zero-Mean Wind Fix (1B-Clean)
    methods_1b = [
        ("RNN-LeWM (SIGReg)", "rnn_lewm"),
        ("Memless-ACE", "memless_ace"),
        ("BACE-JEPA", "bace_jepa"),
    ]
    for label, m_key in methods_1b:
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "1B_clean_wind",
                    "label": label,
                    "method": m_key,
                    "seed": s,
                    "cfg": cfg_1b_clean,
                    "env_seed": 31,
                    "steps": STEPS,
                    "batch_size": BATCH_SIZE,
                    "n_neg": N_NEG,
                }
            )

    # 4. 1D Occlusion Control Split
    methods_1d = [
        ("Memless-ACE", "memless_ace"),
        ("BACE-JEPA", "bace_jepa"),
    ]
    for label, m_key in methods_1d:
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "1D_occlusion_control_split",
                    "label": label,
                    "method": m_key,
                    "seed": s,
                    "cfg": cfg_1d,
                    "env_seed": 21,
                    "steps": STEPS,
                    "batch_size": BATCH_SIZE,
                    "n_neg": N_NEG,
                }
            )

    max_workers = min(os.cpu_count() or 4, len(jobs))
    print(f"Dispatching {len(jobs)} training+eval jobs across {max_workers} CPU workers...", flush=True)

    # Submit heaviest jobs first for optimal load balancing
    heavy_order = {
        "bace_jepa": 0,
        "obs_only_rnn_bace": 1,
        "framestack_ace": 2,
        "memless_ace": 3,
        "asym_rec_actionnce": 4,
        "obs_recon_rssm": 5,
        "rnn_lewm": 6,
    }
    jobs_sorted = sorted(jobs, key=lambda j: heavy_order.get(j["method"], 99))

    results_by_exp: dict[str, dict[str, dict[int, dict]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for exp_key, label, seed, res in pool.map(_run_job, jobs_sorted):
            results_by_exp.setdefault(exp_key, {}).setdefault(label, {})[seed] = res

    # Order seed lists [0, 1, 2]
    def collect_ordered(exp_key: str, labels: list[str]) -> dict[str, list[dict]]:
        return {lbl: [results_by_exp[exp_key][lbl][s] for s in SEEDS] for lbl in labels}

    # --- 1. Killer Baselines on 1A ---
    labels_1a = [x[0] for x in methods_1a]
    raw_1a = collect_ordered("1A_killer_baselines", labels_1a)
    metrics_1a = ["r2_s", "r2_u_lin", "r2_u_mlp", "r2_d", "rollout_r2", "ctrl_err"]
    sum_1a = {lbl: aggregate_seeds(raw_1a[lbl], metrics_1a) for lbl in labels_1a}
    p_1a = compute_welch_vs_ref(sum_1a, "BACE-JEPA", metrics_1a)
    print_summary_table(
        "Exp 1B-1: Killer Baselines on 1A (Hidden Gain u ~ U[0.3, 2.0]^2 + 95% Slow Distractor, 3 seeds)",
        sum_1a,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # --- 2. Online In-Context System-ID Curve on 1A ---
    t_list = [0, 1, 2, 4, 8, 12, 16]
    curve_metrics = ["r2_u_lin", "r2_u_mlp", "r2_s", "ctrl_err", "zero_ctrl_err", "ctrl_err_norm"]
    raw_curve: dict[str, list[dict]] = {}
    sum_curve: dict[str, dict[str, dict]] = {}
    for t in t_list:
        tk = f"t={t}"
        raw_curve[tk] = [r["in_context_curve"][str(t)] for r in raw_1a["BACE-JEPA"]]
        sum_curve[tk] = aggregate_seeds(raw_curve[tk], curve_metrics)
    print_summary_table(
        "Exp 1B-2: Online In-Context System-ID Curve on 1A (Trained BACE-JEPA, 3 seeds)",
        sum_curve,
        [
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_s", "R2(s^c)", 3),
            ("ctrl_err", "CtrlErr", 3),
            ("ctrl_err_norm", "CtrlErr/Zero", 3),
        ],
    )

    # --- 3. Clean Zero-Mean Wind Fix (1B-Clean) ---
    labels_1b = [x[0] for x in methods_1b]
    raw_1b = collect_ordered("1B_clean_wind", labels_1b)
    metrics_1b = ["r2_s", "r2_u_lin", "r2_u_mlp", "r2_d", "rollout_r2", "ctrl_err"]
    sum_1b = {lbl: aggregate_seeds(raw_1b[lbl], metrics_1b) for lbl in labels_1b}
    p_1b = compute_welch_vs_ref(sum_1b, "BACE-JEPA", metrics_1b)
    print_summary_table(
        "Exp 1B-3: Clean Zero-Mean Wind (s_{t+1}=0.5 s_t + a_t + 0.5 w, d_scale=5.0, 3 seeds)",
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

    # --- 4. 1D Occlusion Control Split ---
    labels_1d = [x[0] for x in methods_1d]
    raw_1d = collect_ordered("1D_occlusion_control_split", labels_1d)
    metrics_1d = [
        "r2_s_occ",
        "r2_s_vis",
        "r2_u_lin",
        "r2_u_mlp",
        "r2_d",
        "rollout_r2",
        "ctrl_err_occ",
        "ctrl_err_vis",
        "ctrl_err",
    ]
    sum_1d = {lbl: aggregate_seeds(raw_1d[lbl], metrics_1d) for lbl in labels_1d}
    p_1d = compute_welch_vs_ref(sum_1d, "BACE-JEPA", metrics_1d)
    print_summary_table(
        "Exp 1B-4: 1D Occlusion Control Split (Occluded |s^c_0|<0.6 vs Visible, 3 seeds)",
        sum_1d,
        [
            ("r2_s_occ", "R2(s^c_occ)", 3),
            ("r2_s_vis", "R2(s^c_vis)", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("ctrl_err_occ", "CtrlErr_occ", 3),
            ("ctrl_err_vis", "CtrlErr_vis", 3),
            ("ctrl_err", "CtrlErr_all", 3),
        ],
    )

    elapsed = time.time() - t_start
    all_results = {
        "meta": {
            "seeds": SEEDS,
            "steps": STEPS,
            "batch_size": BATCH_SIZE,
            "n_neg": N_NEG,
            "H": 4,
            "d_y": 8,
            "d_b": 16,
            "lr": 3e-3,
            "elapsed_seconds": float(elapsed),
        },
        "experiments": {
            "1A_killer_baselines": {
                "raw": {lbl: [{k: v for k, v in r.items() if k != "in_context_curve"} for r in raw_1a[lbl]] for lbl in labels_1a},
                "summary": sum_1a,
                "welch_p_vs_bace_jepa": p_1a,
            },
            "1A_online_in_context_curve": {
                "t_list": t_list,
                "raw": raw_curve,
                "summary": sum_curve,
            },
            "1B_clean_wind": {
                "config": cfg_1b_clean,
                "diagnostic_single_frame_leakage": {
                    "r2_w_given_s16": diag_r2_w_from_s,
                    "r2_w_given_o16": diag_r2_w_from_o,
                },
                "raw": raw_1b,
                "summary": sum_1b,
                "welch_p_vs_bace_jepa": p_1b,
            },
            "1D_occlusion_control_split": {
                "raw": raw_1d,
                "summary": sum_1d,
                "welch_p_vs_bace_jepa": p_1d,
            },
        },
    }

    out_path = REPO_ROOT / "results" / "exp1b_reviewer_baselines.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, allow_nan=False)

    print(f"\nSaved all results to {out_path} (total runtime: {elapsed:.1f}s)")


if __name__ == "__main__":
    main()

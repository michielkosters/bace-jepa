"""
Experiment 5 for BACE-JEPA:
Reviewer-Response Experiments (3 Seeds Each, CPU-Parallelized):
  5A: 95% Closed-Loop Policy-Confounded POMDP + Conditional Behavior Prior q_omega(a | sg(b_t))
  5B: Architecture & Horizon Scaling (2-Layer Causal Transformer Belief + Horizons H in {4, 8, 12})
  5C: Heteroscedastic Target Uncertainty sigma_phi^2(b_hat_{t+k}) under i.i.d. Stochastic Dropout (p_occ = 0.25)

Saves all raw 3-seed results, mean +/- std (ddof=1), and Welch t-test p-values to:
  /Users/michiel/Developer/play/jepa/bace-jepa/results/exp5_policy_transformer_hetero.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
# Controlled Hidden-Gain POMDP Environment (matches Exp 1A + extensions)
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
    policy_mode: str = "iid"       # "iid" or "closed_loop"
    occ_mode: str = "none"         # "none" or "random"
    p_occ: float = 0.25


class HiddenGainPOMDP:
    def __init__(self, cfg: POMDPConfig, env_seed: int = 10):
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
        u = torch.empty(B, c.d_c).uniform_(0.3, 2.0)

        s = torch.zeros(B, T, c.d_c)
        d = torch.zeros(B, T, c.d_d)
        a = torch.zeros(B, T, c.d_c)
        s[:, 0] = torch.randn(B, c.d_c) * 0.5
        d[:, 0] = torch.randn(B, c.d_d) * 1.5

        if c.policy_mode == "iid":
            a = torch.randn(B, T, c.d_c).clamp(-2.5, 2.5)
            for t in range(T - 1):
                s[:, t + 1] = c.alpha_c * s[:, t] + u * a[:, t] + c.sigma_c * torch.randn(B, c.d_c)
                d[:, t + 1] = c.alpha_d * d[:, t] + c.sigma_d * torch.randn(B, c.d_d)
        elif c.policy_mode == "closed_loop":
            for t in range(T - 1):
                a[:, t] = (-0.6 * (s[:, t] / u) + 0.25 * torch.randn(B, c.d_c)).clamp(-2.5, 2.5)
                s[:, t + 1] = c.alpha_c * s[:, t] + u * a[:, t] + c.sigma_c * torch.randn(B, c.d_c)
                d[:, t + 1] = c.alpha_d * d[:, t] + c.sigma_d * torch.randn(B, c.d_d)
            a[:, T - 1] = (-0.6 * (s[:, T - 1] / u) + 0.25 * torch.randn(B, c.d_c)).clamp(-2.5, 2.5)
        else:
            raise ValueError(f"Unknown policy_mode: {c.policy_mode}")

        m = torch.zeros(B, T, 1)
        if c.occ_mode == "random":
            m = (torch.rand(B, T, 1) < c.p_occ).float()
            m[:, 0, :] = 0.0  # Keep t=0 visible

        has_m = c.occ_mode != "none"
        s_vis = s * (1.0 - m) if has_m else s
        if has_m:
            raw = torch.cat([s_vis, c.d_scale * d, m], dim=-1)
        else:
            raw = torch.cat([s_vis, c.d_scale * d], dim=-1)
        obs = raw @ self.W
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
# Model Architectures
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


class BeliefGRU(nn.Module):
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


class CausalTransformerBelief(nn.Module):
    """Lightweight 2-layer Causal Transformer mapping (y_{0:t}, a_{0:t-1}) -> b_t."""

    def __init__(
        self,
        d_y: int,
        d_a: int,
        d_b: int,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 96,
        max_len: int = 64,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_y + d_a, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_b)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_seq.shape
        d_a = a_seq.shape[-1]
        a_prev = torch.zeros(B, L, d_a, device=y_seq.device, dtype=y_seq.dtype)
        if L > 1:
            a_prev[:, 1:] = a_seq[:, : L - 1]
        x = self.in_proj(torch.cat([y_seq, a_prev], dim=-1)) + self.pos_emb[:, :L]
        causal_mask = torch.triu(torch.ones(L, L, device=y_seq.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=causal_mask)
        return self.out_proj(self.norm(h))

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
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


class HeteroscedasticObsReadout(nn.Module):
    """Predicts both mean y_hat and per-step scalar log-variance log sigma_phi^2(b_hat)."""

    def __init__(self, d_b: int, d_y: int, d_hid: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_b, d_hid),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(d_hid, d_y)
        self.logvar_head = nn.Linear(d_hid, 1)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)

    def forward_with_var(self, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(b)
        mean = self.mean_head(h)
        log_var = self.logvar_head(h).clamp(-2.0, 2.0)
        return mean, log_var

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        return self.mean_head(self.trunk(b))


class ConditionalBehaviorPrior(nn.Module):
    """Tiny 2-layer Gaussian MLP q_omega(a_{t:t+H-1} | sg(b_t))."""

    def __init__(self, d_b: int, H: int, d_a: int, d_hid: int = 64):
        super().__init__()
        self.H = H
        self.d_a = d_a
        self.net = nn.Sequential(
            nn.Linear(d_b, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(d_hid, H * d_a)
        self.logstd_head = nn.Linear(d_hid, H * d_a)
        nn.init.zeros_(self.logstd_head.weight)
        nn.init.zeros_(self.logstd_head.bias)

    def forward(self, b_sg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = b_sg.shape[0]
        h = self.net(b_sg)
        mu = self.mu_head(h).reshape(B, self.H, self.d_a)
        log_std = self.logstd_head(h).reshape(B, self.H, self.d_a).clamp(-3.0, 1.0)
        return mu, log_std


# ---------------------------------------------------------------------------
# Custom BACE-JEPA Loss Variants (Conditional Prior & Heteroscedastic)
# ---------------------------------------------------------------------------
def bace_jepa_cond_prior_loss(
    obs_enc: nn.Module,
    belief_enc: nn.Module,
    dyn_pred: nn.Module,
    obs_readout: nn.Module,
    behavior_prior: ConditionalBehaviorPrior,
    x_seq: torch.Tensor,
    a_seq: torch.Tensor,
    t_anchor: int,
    *,
    n_neg: int = 31,
    sigma_y: float = 0.08,
    sigma_b: float = 0.08,
    lam_anc: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    B, T = x_seq.shape[0], x_seq.shape[1]
    H = (T - 1) - t_anchor

    y_all = obs_enc(x_seq.flatten(0, 1)).reshape(B, T, -1)
    D_y = y_all.shape[-1]
    y_hist = y_all[:, : t_anchor + 1]
    a_hist = a_seq[:, :t_anchor]
    y_fut = y_all[:, t_anchor + 1 :]
    a_fut = a_seq[:, t_anchor:]

    b_t = belief_enc(y_hist, a_hist)
    D_b = b_t.shape[-1]

    tau, beta_y = scale_hyperparams(D_y)
    beta_b = 0.5 * beta_y

    y_fut_tilde = y_fut + sigma_y * torch.randn_like(y_fut)
    b_tilde = b_t + sigma_b * torch.randn_like(b_t)

    # 0. Fit conditional behavior prior q_omega(a_{t:t+H-1} | sg(b_t)) via NLL
    mu_q, logstd_q = behavior_prior(b_t.detach())
    std_q = logstd_q.exp()
    loss_q = (0.5 * (((a_fut - mu_q) / std_q).pow(2) + 2.0 * logstd_q)).sum(-1).mean()

    # 1. Unbiased belief-space forward world model on detached latents
    b_hat = b_tilde.detach()
    loss_pred = y_all.new_zeros(())
    for k in range(H):
        b_hat = dyn_pred(b_hat, a_fut[:, k])
        y_hat = obs_readout(b_hat)
        loss_pred = loss_pred + (y_hat - y_fut[:, k].detach()).pow(2).sum(-1).mean() / H

    # 2. Counterfactual InfoNCE with conditional negatives a^{(j)} ~ q_omega(. | sg(b_t))
    with freeze_params(dyn_pred, obs_readout):
        with torch.no_grad():
            eps = torch.randn(B, n_neg, H, a_fut.shape[-1], device=a_seq.device)
            a_neg = (mu_q.detach().unsqueeze(1) + std_q.detach().unsqueeze(1) * eps).clamp(-2.5, 2.5)
        a_all = torch.cat([a_fut.unsqueeze(1), a_neg], dim=1)  # (B, 1+K, H, A)
        b_r = b_tilde.unsqueeze(1).expand(B, 1 + n_neg, D_b)
        loss_cf = y_all.new_zeros(())
        loss_anc = y_all.new_zeros(())
        tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
        for k in range(H):
            b_r = dyn_pred(
                b_r.reshape(B * (1 + n_neg), D_b),
                a_all[:, :, k].reshape(B * (1 + n_neg), -1),
            ).reshape(B, 1 + n_neg, D_b)
            y_r = obs_readout(b_r.reshape(B * (1 + n_neg), D_b)).reshape(B, 1 + n_neg, D_y)
            err = -(y_r - y_fut_tilde[:, k : k + 1]).pow(2).sum(-1) / tau
            loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
            loss_anc = loss_anc + (y_r[:, 0] - y_fut[:, k]).pow(2).sum(-1).mean() / H

    g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
    rate_y = y_all.pow(2).sum(-1).mean()
    rate_b = b_t.pow(2).sum(-1).mean()
    loss_enc = loss_cf + (lam_anc * g) * loss_anc + g * (beta_y * rate_y + beta_b * rate_b)

    return loss_pred + loss_enc + loss_q, {
        "loss_pred": loss_pred.detach(),
        "loss_cf": loss_cf.detach(),
        "loss_q": loss_q.detach(),
        "gate": g.detach(),
    }


def bace_jepa_hetero_loss(
    obs_enc: nn.Module,
    belief_enc: nn.Module,
    dyn_pred: nn.Module,
    obs_readout: HeteroscedasticObsReadout,
    x_seq: torch.Tensor,
    a_seq: torch.Tensor,
    t_anchor: int,
    *,
    n_neg: int = 31,
    sigma_y: float = 0.08,
    sigma_b: float = 0.08,
    lam_anc: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    B, T = x_seq.shape[0], x_seq.shape[1]
    H = (T - 1) - t_anchor

    y_all = obs_enc(x_seq.flatten(0, 1)).reshape(B, T, -1)
    D_y = y_all.shape[-1]
    y_hist = y_all[:, : t_anchor + 1]
    a_hist = a_seq[:, :t_anchor]
    y_fut = y_all[:, t_anchor + 1 :]
    a_fut = a_seq[:, t_anchor:]

    b_t = belief_enc(y_hist, a_hist)
    D_b = b_t.shape[-1]

    tau, beta_y = scale_hyperparams(D_y)
    beta_b = 0.5 * beta_y

    y_fut_tilde = y_fut + sigma_y * torch.randn_like(y_fut)
    b_tilde = b_t + sigma_b * torch.randn_like(b_t)

    # 1. Heteroscedastic Gaussian NLL world model on detached latents
    b_hat = b_tilde.detach()
    loss_pred = y_all.new_zeros(())
    var_means = []
    for k in range(H):
        b_hat = dyn_pred(b_hat, a_fut[:, k])
        y_hat, log_var = obs_readout.forward_with_var(b_hat)
        var = log_var.exp().squeeze(-1)  # (B,)
        sq_err = (y_hat - y_fut[:, k].detach()).pow(2).sum(-1)  # (B,)
        nll = 0.5 * (sq_err / var + D_y * log_var.squeeze(-1))
        loss_pred = loss_pred + nll.mean() / H
        var_means.append(var.detach().mean())

    # 2. Heteroscedastic per-sample energy scaling inside Counterfactual InfoNCE
    with freeze_params(dyn_pred, obs_readout):
        offset = torch.randint(1, B, (B, n_neg), device=a_seq.device)
        neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
        a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)
        b_r = b_tilde.unsqueeze(1).expand(B, 1 + n_neg, D_b)
        loss_cf = y_all.new_zeros(())
        loss_anc = y_all.new_zeros(())
        tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
        for k in range(H):
            b_r = dyn_pred(
                b_r.reshape(B * (1 + n_neg), D_b),
                a_all[:, :, k].reshape(B * (1 + n_neg), -1),
            ).reshape(B, 1 + n_neg, D_b)
            y_r, lv_r = obs_readout.forward_with_var(b_r.reshape(B * (1 + n_neg), D_b))
            y_r = y_r.reshape(B, 1 + n_neg, D_y)
            var_0 = lv_r.reshape(B, 1 + n_neg, 1)[:, 0, 0].exp()  # (B,) predicted target variance
            rel_var = (var_0 / var_0.mean().detach().clamp(min=1e-4)).clamp(0.25, 4.0)  # (B,)
            err = -(y_r - y_fut_tilde[:, k : k + 1]).pow(2).sum(-1) / (tau * rel_var.unsqueeze(1))
            loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
            loss_anc = loss_anc + ((y_r[:, 0] - y_fut[:, k]).pow(2).sum(-1) / rel_var).mean() / H

    g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
    rate_y = y_all.pow(2).sum(-1).mean()
    rate_b = b_t.pow(2).sum(-1).mean()
    loss_enc = loss_cf + (lam_anc * g) * loss_anc + g * (beta_y * rate_y + beta_b * rate_b)

    return loss_pred + loss_enc, {
        "loss_pred": loss_pred.detach(),
        "loss_cf": loss_cf.detach(),
        "gate": g.detach(),
        "mean_var": torch.stack(var_means).mean(),
    }


# ---------------------------------------------------------------------------
# Unified Train + Evaluate Worker (runs in isolated process with 1 thread)
# ---------------------------------------------------------------------------
def train_and_eval_job(job: dict) -> tuple[str, str, int, dict[str, float | None]]:
    torch.set_num_threads(1)

    exp_key: str = job["exp_key"]
    label: str = job["label"]
    seed: int = job["seed"]
    method: str = job["method"]
    cfg = POMDPConfig(**job["env_cfg"])
    env_seed: int = job["env_seed"]
    H: int = job.get("H", 4)
    fixed_t_anchor: int | None = job.get("fixed_t_anchor", None)
    t_eval: int = job.get("t_eval", 16)
    belief_arch: str = job.get("belief_arch", "gru")
    steps: int = job.get("steps", 1000)
    batch_size: int = job.get("batch_size", 96)
    n_neg: int = job.get("n_neg", 31)
    d_y: int = 8
    d_b: int = 16
    sigma_y: float = 0.08
    sigma_b: float = 0.08
    lam_anc: float = 0.05
    lr: float = 3e-3

    env = HiddenGainPOMDP(cfg, env_seed=env_seed)
    set_seed(seed)

    enc = ObsEncoder(cfg.d_obs, d_y).to(DEVICE)
    belief: nn.Module | None = None
    readout: nn.Module | None = None
    behavior_prior: ConditionalBehaviorPrior | None = None

    if method == "memless_ace":
        pred: nn.Module = ResidualPredictor(d_y, cfg.d_c).to(DEVICE)
        params = list(enc.parameters()) + list(pred.parameters())
    else:
        if belief_arch == "gru":
            belief = BeliefGRU(d_y, cfg.d_c, d_b).to(DEVICE)
        elif belief_arch == "transformer":
            belief = CausalTransformerBelief(d_y, cfg.d_c, d_b).to(DEVICE)
        else:
            raise ValueError(belief_arch)

        pred = ResidualPredictor(d_b, cfg.d_c).to(DEVICE)
        if method == "bace_hetero":
            readout = HeteroscedasticObsReadout(d_b, d_y).to(DEVICE)
        else:
            readout = ObsReadout(d_b, d_y).to(DEVICE)

        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(readout.parameters())
        if method == "bace_cond_prior":
            behavior_prior = ConditionalBehaviorPrior(d_b, H, cfg.d_c).to(DEVICE)
            params += list(behavior_prior.parameters())

    opt = torch.optim.Adam(params, lr=lr)
    tau_y_def, beta_y_def = scale_hyperparams(d_y)
    beta_b_def = 0.5 * beta_y_def

    last_metrics: dict[str, float] = {}

    for _ in range(steps):
        batch = env.sample_batch(batch_size)
        obs = batch["obs"].to(DEVICE)
        a_seq = batch["a"].to(DEVICE)
        B, T, _ = obs.shape
        if fixed_t_anchor is not None:
            t0 = fixed_t_anchor
        else:
            t0 = int(torch.randint(8, T - H, (1,)).item())

        if method == "bace_jepa":
            loss, met = bace_jepa_loss(
                obs_enc=enc,
                belief_enc=belief,
                dyn_pred=pred,
                obs_readout=readout,
                x_seq=obs[:, : t0 + H + 1],
                a_seq=a_seq[:, : t0 + H],
                t_anchor=t0,
                n_neg=n_neg,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                beta_y=beta_y_def,
                beta_b=beta_b_def,
                lam_anc=lam_anc,
            )
            last_metrics = {k: float(v.item()) for k, v in met.items()}

        elif method == "bace_cond_prior":
            assert behavior_prior is not None
            loss, met = bace_jepa_cond_prior_loss(
                obs_enc=enc,
                belief_enc=belief,
                dyn_pred=pred,
                obs_readout=readout,
                behavior_prior=behavior_prior,
                x_seq=obs[:, : t0 + H + 1],
                a_seq=a_seq[:, : t0 + H],
                t_anchor=t0,
                n_neg=n_neg,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                lam_anc=lam_anc,
            )
            last_metrics = {k: float(v.item()) for k, v in met.items()}

        elif method == "bace_hetero":
            assert isinstance(readout, HeteroscedasticObsReadout)
            loss, met = bace_jepa_hetero_loss(
                obs_enc=enc,
                belief_enc=belief,
                dyn_pred=pred,
                obs_readout=readout,
                x_seq=obs[:, : t0 + H + 1],
                a_seq=a_seq[:, : t0 + H],
                t_anchor=t0,
                n_neg=n_neg,
                sigma_y=sigma_y,
                sigma_b=sigma_b,
                lam_anc=lam_anc,
            )
            last_metrics = {k: float(v.item()) for k, v in met.items()}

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
            last_metrics = {
                "loss_pred": float(loss_pred.item()),
                "loss_cf": float(loss_cf.item()),
                "gate": float(g.item()),
            }
        else:
            raise ValueError(method)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    # ----- Evaluation -----
    enc.eval()
    if belief is not None:
        belief.eval()
    pred.eval()
    if readout is not None:
        readout.eval()

    set_seed(1234)
    n_train, n_test = 1536, 768
    tr = env.sample_batch(n_train)
    te = env.sample_batch(n_test)

    with torch.no_grad():
        def encode_batch(batch_d):
            o = batch_d["obs"]
            a = batch_d["a"]
            B_, T_, _ = o.shape
            y_seq = enc(o.reshape(B_ * T_, -1)).reshape(B_, T_, -1)
            b_seq = belief.forward_seq(y_seq, a) if belief is not None else y_seq
            return y_seq, b_seq

        y_tr, b_tr = encode_batch(tr)
        y_te, b_te = encode_batch(te)

        Z_tr, Z_te = b_tr[:, t_eval], b_te[:, t_eval]
        s_tr, s_te = tr["s"][:, t_eval], te["s"][:, t_eval]
        u_tr, u_te = tr["u"], te["u"]
        d_tr, d_te = tr["d"][:, t_eval], te["d"][:, t_eval]

        r2_s = ridge_r2(Z_tr, s_tr, Z_te, s_te)
        r2_u_lin = ridge_r2(Z_tr, u_tr, Z_te, u_te)
        r2_d = ridge_r2(Z_tr, d_tr, Z_te, d_te)

        if cfg.occ_mode == "random":
            occ_tr = tr["m"][:, t_eval, 0] > 0.5
            occ_te = te["m"][:, t_eval, 0] > 0.5
            r2_s_occ = ridge_r2(Z_tr[occ_tr], s_tr[occ_tr], Z_te[occ_te], s_te[occ_te])
            r2_s_vis = ridge_r2(Z_tr[~occ_tr], s_tr[~occ_tr], Z_te[~occ_te], s_te[~occ_te])
        else:
            r2_s_occ = r2_s
            r2_s_vis = r2_s

        # H-step open-loop rollout R2 in true s^c_{t_eval + H} space
        t_dec = min(12, t_eval)
        vis_mask = tr["m"][:, t_dec, 0] < 0.5 if cfg.occ_mode != "none" else torch.ones(n_train, dtype=torch.bool)
        if method != "memless_ace":
            W_dec = fit_ridge(y_tr[vis_mask, t_dec], tr["s"][vis_mask, t_dec])
            b_hat = b_te[:, t_eval]
            for k in range(H):
                b_hat = pred(b_hat, te["a"][:, t_eval + k])
            y_hat = readout(b_hat)
            s_pred_H = (
                torch.cat([y_hat.double(), torch.ones(y_hat.shape[0], 1, dtype=torch.double)], dim=1) @ W_dec
            ).float()
        else:
            W_dec = fit_ridge(b_tr[vis_mask, t_dec], tr["s"][vis_mask, t_dec])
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

    # 1-step Adaptive Goal-Reaching Control (target s* = 0)
    B_ctrl = 256
    s_now = te["s"][:B_ctrl, t_eval]
    u_now = te["u"][:B_ctrl]
    b_now = b_te[:B_ctrl, t_eval]
    W_f, b_f = W_dec[:-1].float(), W_dec[-1].float()

    a_opt = torch.zeros(B_ctrl, cfg.d_c, requires_grad=True)
    opt_a = torch.optim.Adam([a_opt], lr=0.2)
    for _ in range(40):
        opt_a.zero_grad()
        if method != "memless_ace":
            y_1 = readout(pred(b_now, a_opt))
            s_hat_1 = y_1 @ W_f + b_f
        else:
            z_1 = pred(b_now, a_opt)
            s_hat_1 = z_1 @ W_f + b_f
        s_hat_1.pow(2).sum(-1).mean().backward()
        opt_a.step()

    with torch.no_grad():
        a_chosen = a_opt.detach().clamp(-5.0, 5.0)
        s_next = cfg.alpha_c * s_now + u_now * a_chosen
        ctrl_err = float(s_next.pow(2).sum(-1).mean().item())

    res: dict[str, float | None] = {
        "r2_s": r2_s,
        "r2_s_occ": r2_s_occ,
        "r2_s_vis": r2_s_vis,
        "r2_u_lin": r2_u_lin,
        "r2_u_mlp": r2_u_mlp,
        "r2_d": r2_d,
        "rollout_r2": rollout_r2,
        "ctrl_err": ctrl_err,
    }
    for k in ("loss_cf", "gate", "loss_q", "mean_var"):
        if k in last_metrics:
            res[k] = float(last_metrics[k])

    return exp_key, label, seed, res


# ---------------------------------------------------------------------------
# Aggregation & Formatting
# ---------------------------------------------------------------------------
def aggregate_seeds(seed_results: list[dict[str, float | None]], metrics: list[str]) -> dict[str, dict]:
    agg: dict[str, dict] = {}
    for m in metrics:
        vals = [r[m] for r in seed_results if r.get(m) is not None]
        if not vals:
            agg[m] = {"mean": None, "std": None, "raw": []}
            continue
        arr = np.asarray(vals, dtype=np.float64)
        agg[m] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "raw": [float(x) for x in arr],
        }
    return agg


def welch_p_value(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    arr_a, arr_b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.allclose(arr_a, arr_a[0]) and np.allclose(arr_b, arr_b[0]):
        return 1.0 if np.isclose(arr_a[0], arr_b[0]) else 0.0
    _, p = stats.ttest_ind(arr_a, arr_b, equal_var=False)
    return 1.0 if not np.isfinite(p) else float(p)


def fmt_ms(d: dict, decimals: int = 3) -> str:
    if d["mean"] is None:
        return "N/A"
    return f"{d['mean']:.{decimals}f}±{d['std']:.{decimals}f}"


def print_summary_table(title: str, summary: dict[str, dict[str, dict]], cols: list[tuple[str, str, int]]):
    print(f"\n{'=' * 115}")
    print(f"  {title}")
    print(f"{'=' * 115}")
    hdr = f"{'Method':<40}" + "".join(f" | {label:>{max(len(label), 12)}}" for _, label, _ in cols)
    print(hdr)
    print("-" * len(hdr))
    for name, agg in summary.items():
        row = f"{name:<40}"
        for key, label, dec in cols:
            w = max(len(label), 12)
            row += f" | {fmt_ms(agg[key], dec):>{w}}"
        print(row)


def main():
    t_start = time.time()
    jobs: list[dict] = []

    # -----------------------------------------------------------------------
    # 5A: Closed-Loop Policy-Confounded POMDP + Conditional Behavior Prior
    # -----------------------------------------------------------------------
    cfg_5a = dict(policy_mode="closed_loop", occ_mode="none", T=24)
    methods_5a = [
        ("Memless-ACE", "memless_ace"),
        ("BACE-JEPA (Marginal In-Batch Negs)", "bace_jepa"),
        ("BACE-JEPA + Cond. Prior q_omega(a|b)", "bace_cond_prior"),
    ]
    for label, m_key in methods_5a:
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "5A_closed_loop_policy",
                    "label": label,
                    "seed": s,
                    "method": m_key,
                    "env_cfg": cfg_5a,
                    "env_seed": 10,
                    "H": 4,
                    "t_eval": 16,
                }
            )

    # -----------------------------------------------------------------------
    # 5B-1: Architecture Scaling (BeliefGRU vs 2-Layer Causal Transformer)
    # -----------------------------------------------------------------------
    cfg_1a = dict(policy_mode="iid", occ_mode="none", T=24)
    for label, arch in [
        ("BACE-JEPA (BeliefGRU, H=4)", "gru"),
        ("BACE-JEPA (2L Causal Transformer, H=4)", "transformer"),
    ]:
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "5B_architecture",
                    "label": label,
                    "seed": s,
                    "method": "bace_jepa",
                    "belief_arch": arch,
                    "env_cfg": cfg_1a,
                    "env_seed": 10,
                    "H": 4,
                    "t_eval": 16,
                }
            )

    # -----------------------------------------------------------------------
    # 5B-2: Horizon Scaling H in {4, 8, 12} (T=25, t_anchor=12)
    # -----------------------------------------------------------------------
    cfg_5b_h = dict(policy_mode="iid", occ_mode="none", T=25)
    for H_val in (4, 8, 12):
        label = f"BACE-JEPA (H={H_val}, T=25, t0=12)"
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "5B_horizon_scaling",
                    "label": label,
                    "seed": s,
                    "method": "bace_jepa",
                    "belief_arch": "gru",
                    "env_cfg": cfg_5b_h,
                    "env_seed": 10,
                    "H": H_val,
                    "fixed_t_anchor": 12,
                    "t_eval": 12,
                }
            )

    # -----------------------------------------------------------------------
    # 5C: Heteroscedastic Target Uncertainty under Stochastic Dropout (p_occ=0.25)
    # -----------------------------------------------------------------------
    cfg_5c = dict(policy_mode="iid", occ_mode="random", p_occ=0.25, T=24)
    for label, m_key in [
        ("BACE-JEPA (Homoscedastic)", "bace_jepa"),
        ("BACE-JEPA + Heteroscedastic sigma^2(b)", "bace_hetero"),
    ]:
        for s in SEEDS:
            jobs.append(
                {
                    "exp_key": "5C_heteroscedastic_dropout",
                    "label": label,
                    "seed": s,
                    "method": m_key,
                    "env_cfg": cfg_5c,
                    "env_seed": 21,
                    "H": 4,
                    "t_eval": 16,
                }
            )

    max_workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 1))
    print(f"Launching {len(jobs)} jobs across {max_workers} CPU workers...", flush=True)

    raw_by_exp: dict[str, dict[str, dict[int, dict]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for exp_key, label, seed, res in ex.map(train_and_eval_job, jobs):
            raw_by_exp.setdefault(exp_key, {}).setdefault(label, {})[seed] = res

    # Order seeds [0, 1, 2] cleanly and aggregate
    all_results: dict = {
        "meta": {
            "seeds": SEEDS,
            "steps": 1000,
            "batch_size": 96,
            "n_neg": 31,
            "d_y": 8,
            "d_b": 16,
            "lr": 3e-3,
        },
        "experiments": {},
    }

    # --- 5A ---
    m_5a = ["r2_s", "r2_u_lin", "r2_u_mlp", "r2_d", "rollout_r2", "ctrl_err"]
    order_5a = [l for l, _ in methods_5a]
    raw_5a = {l: [raw_by_exp["5A_closed_loop_policy"][l][s] for s in SEEDS] for l in order_5a}
    sum_5a = {l: aggregate_seeds(raw_5a[l], m_5a) for l in order_5a}
    p_5a = {
        l: {m: welch_p_value(sum_5a[order_5a[2]][m]["raw"], sum_5a[l][m]["raw"]) for m in m_5a}
        for l in order_5a[:2]
    }
    all_results["experiments"]["5A_closed_loop_policy"] = {
        "raw": raw_5a,
        "summary": sum_5a,
        "welch_p_vs_cond_prior": p_5a,
    }
    print_summary_table(
        "5A: Closed-Loop Policy-Confounded POMDP a_t = -0.6*(s_t^c/u) + 0.25*eps (3 seeds)",
        sum_5a,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # --- 5B-1 ---
    order_5b1 = ["BACE-JEPA (BeliefGRU, H=4)", "BACE-JEPA (2L Causal Transformer, H=4)"]
    raw_5b1 = {l: [raw_by_exp["5B_architecture"][l][s] for s in SEEDS] for l in order_5b1}
    sum_5b1 = {l: aggregate_seeds(raw_5b1[l], m_5a) for l in order_5b1}
    p_5b1 = {m: welch_p_value(sum_5b1[order_5b1[0]][m]["raw"], sum_5b1[order_5b1[1]][m]["raw"]) for m in m_5a}
    all_results["experiments"]["5B_architecture"] = {
        "raw": raw_5b1,
        "summary": sum_5b1,
        "welch_p_gru_vs_transformer": p_5b1,
    }
    print_summary_table(
        "5B-1: Architecture Scaling on 1A Hidden Gain (BeliefGRU vs 2-Layer Causal Transformer, 3 seeds)",
        sum_5b1,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # --- 5B-2 ---
    order_5b2 = [f"BACE-JEPA (H={H_val}, T=25, t0=12)" for H_val in (4, 8, 12)]
    raw_5b2 = {l: [raw_by_exp["5B_horizon_scaling"][l][s] for s in SEEDS] for l in order_5b2}
    sum_5b2 = {l: aggregate_seeds(raw_5b2[l], m_5a) for l in order_5b2}
    all_results["experiments"]["5B_horizon_scaling"] = {
        "raw": raw_5b2,
        "summary": sum_5b2,
    }
    print_summary_table(
        "5B-2: Long-Horizon Rollout Scaling H in {4, 8, 12} (T=25, t_anchor=12, 3 seeds)",
        sum_5b2,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "H-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    # --- 5C ---
    m_5c = ["r2_s", "r2_s_vis", "r2_s_occ", "r2_u_lin", "r2_u_mlp", "r2_d", "rollout_r2", "ctrl_err"]
    order_5c = ["BACE-JEPA (Homoscedastic)", "BACE-JEPA + Heteroscedastic sigma^2(b)"]
    raw_5c = {l: [raw_by_exp["5C_heteroscedastic_dropout"][l][s] for s in SEEDS] for l in order_5c}
    sum_5c = {l: aggregate_seeds(raw_5c[l], m_5c) for l in order_5c}
    p_5c = {m: welch_p_value(sum_5c[order_5c[0]][m]["raw"], sum_5c[order_5c[1]][m]["raw"]) for m in m_5c}
    all_results["experiments"]["5C_heteroscedastic_dropout"] = {
        "raw": raw_5c,
        "summary": sum_5c,
        "welch_p_homo_vs_hetero": p_5c,
    }
    print_summary_table(
        "5C: Heteroscedastic Target Uncertainty under i.i.d. Stochastic Dropout (p_occ=0.25, 3 seeds)",
        sum_5c,
        [
            ("r2_s", "R2(s^c)", 3),
            ("r2_s_vis", "R2(s_vis)", 3),
            ("r2_s_occ", "R2(s_occ)", 3),
            ("r2_u_lin", "R2(u)_lin", 3),
            ("r2_u_mlp", "R2(u)_mlp", 3),
            ("r2_d", "R2(d)", 3),
            ("rollout_r2", "4-step R2", 3),
            ("ctrl_err", "CtrlErr", 3),
        ],
    )

    elapsed = time.time() - t_start
    all_results["meta"]["elapsed_seconds"] = float(elapsed)

    out_path = REPO_ROOT / "results" / "exp5_policy_transformer_hetero.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, allow_nan=False)

    print(f"\nSaved all results to {out_path} (total runtime: {elapsed:.1f}s)")


if __name__ == "__main__":
    main()

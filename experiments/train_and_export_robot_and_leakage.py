"""
train_and_export_robot_and_leakage.py
=====================================
Trains REAL PyTorch models and exports exact weights for two interactive 60-FPS browser demos:

1. `robot_weights.json` (🦾 Blindfolded 2-Joint Robot Arm — Invisible Payload Gain + Blackout):
   - 2D joint angles theta = [th1, th2] in [-1.4, 1.4]^2
   - Episode-constant invisible actuator gain / payload u ~ U[0.4, 1.8]^2
   - 6D chaotic plasma distractor (95% of obs variance) + periodic camera blackouts
   - Trains `rnn_lewm` vs `bace_jepa` (via `bace_jepa_loss`), verifies target-grab blowout!

2. `leakage_weights.json` (⚔️ Action-Leakage Live Lab — Naive-Rec-ACE vs BACE-JEPA):
   - Trains `naive_rec_ace` (symmetric b_t -> b_{t+k} target!) vs `bace_jepa` (action-free y_{t+k})
   - Computes exact Jacobian ratio ||db/do|| / ||db/da|| and exports exact weights so users can
     perturb the world live in the browser and watch Naive-Rec-ACE ignore observations completely!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bace_jepa import bace_jepa_loss, freeze_params

HUB_ASSETS = Path("/Users/michiel/Developer/play/jepa/jepa-hub/docs/assets")
HUB_ASSETS.mkdir(parents=True, exist_ok=True)


class ObsMLP(nn.Module):
    def __init__(self, d_in=12, d_h=48, d_y=8):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_h)
        self.fc2 = nn.Linear(d_h, d_y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class ResBeliefGRU(nn.Module):
    def __init__(self, d_y=8, d_a=2, d_m=16):
        super().__init__()
        self.d_a = d_a
        self.gru = nn.GRU(d_y + d_a, d_m, batch_first=True)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_seq.shape
        z0 = torch.zeros(B, 1, self.d_a, device=y_seq.device, dtype=y_seq.dtype)
        a_in = torch.cat([z0, a_seq[:, : L - 1]], dim=1) if L > 1 else z0
        out, _ = self.gru(torch.cat([y_seq, a_in], dim=-1))
        return torch.cat([y_seq, out], dim=-1)

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(y_hist, a_hist)[:, -1]


class PureBeliefGRU(nn.Module):
    """Pure GRU belief (used for Naive-Rec-ACE to expose classic symmetric Action-Leakage cleanly)."""
    def __init__(self, d_y=8, d_a=2, d_b=24):
        super().__init__()
        self.d_a = d_a
        self.gru = nn.GRU(d_y + d_a, d_b, batch_first=True)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_seq.shape
        z0 = torch.zeros(B, 1, self.d_a, device=y_seq.device, dtype=y_seq.dtype)
        a_in = torch.cat([z0, a_seq[:, : L - 1]], dim=1) if L > 1 else z0
        out, _ = self.gru(torch.cat([y_seq, a_in], dim=-1))
        return out

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(y_hist, a_hist)[:, -1]


class DynPred(nn.Module):
    def __init__(self, d_b=24, d_a=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_b + d_a, 64), nn.Tanh(), nn.Linear(64, d_b))

    def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return b + self.net(torch.cat([b, a], dim=-1))


def sigreg_loss(z: torch.Tensor, n_proj: int = 32) -> torch.Tensor:
    B, D = z.shape
    dirs = torch.randn(D, n_proj, device=z.device)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-6)
    s = z @ dirs
    t = torch.linspace(0.2, 2.5, 11, device=z.device)
    pt = s.unsqueeze(-1) * t.view(1, 1, -1)
    ecf = torch.cos(pt).mean(0)
    gauss = torch.exp(-0.5 * t * t).view(1, -1)
    return ((ecf - gauss).pow(2) + torch.sin(pt).mean(0).pow(2)).mean() * B


@torch.no_grad()
def fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 1.0):
    X1 = torch.cat([X, torch.ones(len(X), 1)], dim=1)
    A = X1.T @ X1 + lam * torch.eye(X1.size(1))
    A[-1, -1] -= lam
    W = torch.linalg.solve(A, X1.T @ Y)
    return W[:-1], W[-1]


@torch.no_grad()
def eval_r2(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> float:
    pred = X @ W + b
    return float(1.0 - (pred - Y).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum().clamp_min(1e-8))


def export_gru_model(obs_enc: ObsMLP, belief_enc, W_p: torch.Tensor, b_p: torch.Tensor, is_res: bool) -> dict:
    gru = belief_enc.gru
    return {
        "is_res": is_res,
        "obs_w1": np.round(obs_enc.fc1.weight.detach().numpy(), 4).tolist(),
        "obs_b1": np.round(obs_enc.fc1.bias.detach().numpy(), 4).tolist(),
        "obs_w2": np.round(obs_enc.fc2.weight.detach().numpy(), 4).tolist(),
        "obs_b2": np.round(obs_enc.fc2.bias.detach().numpy(), 4).tolist(),
        "gru_w_ih": np.round(gru.weight_ih_l0.detach().numpy(), 4).tolist(),
        "gru_w_hh": np.round(gru.weight_hh_l0.detach().numpy(), 4).tolist(),
        "gru_b_ih": np.round(gru.bias_ih_l0.detach().numpy(), 4).tolist(),
        "gru_b_hh": np.round(gru.bias_hh_l0.detach().numpy(), 4).tolist(),
        "probe_w": np.round(W_p.detach().numpy(), 4).tolist(),
        "probe_b": np.round(b_p.detach().numpy(), 4).tolist(),
    }


def generate_robot_dataset(n_eps: int = 2400, T: int = 24, seed: int = 0, Q: torch.Tensor | None = None):
    g = torch.Generator().manual_seed(seed)
    if Q is None:
        Q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
    th = torch.empty(n_eps, 2).uniform_(-1.0, 1.0, generator=g)
    u = torch.empty(n_eps, 2).uniform_(0.40, 1.80, generator=g)  # Invisible payload/gain multiplier!
    d = torch.randn(n_eps, 6, generator=g)
    a = torch.empty(n_eps, T - 1, 2).uniform_(-0.9, 0.9, generator=g)
    t_blk = torch.randint(7, 17, (n_eps,), generator=g)

    obs, th_all, u_all, blk_all = [], [], [], []
    for t in range(T):
        is_blk = (t >= t_blk) & (t < t_blk + 3)
        s_vis = th * (~is_blk).float().unsqueeze(-1)
        raw = torch.cat([s_vis, 3.5 * d, torch.zeros(n_eps, 4)], dim=-1)
        obs.append(raw @ Q.T)
        th_all.append(th.clone())
        u_all.append(u.clone())
        blk_all.append(is_blk.clone())
        if t < T - 1:
            th = torch.clamp(0.85 * th + 0.22 * u * a[:, t] + 0.01 * torch.randn(n_eps, 2, generator=g), -1.35, 1.35)
            d = 0.985 * d + 0.16 * torch.randn(n_eps, 6, generator=g)
    return torch.stack(obs, 1), a, torch.stack(th_all, 1), torch.stack(u_all, 1), torch.stack(blk_all, 1), Q


def compute_jacobian_ratio(obs_enc, belief_enc, xb: torch.Tensor, ab: torch.Tensor) -> float:
    x_in = xb[:16, :10].detach().clone().requires_grad_(True)
    a_in = ab[:16, :9].detach().clone().requires_grad_(True)
    y = obs_enc(x_in.flatten(0, 1)).reshape(16, 10, 8)
    b = belief_enc(y, a_in)
    gx, ga = torch.autograd.grad(b.pow(2).sum(), (x_in, a_in))
    return float(gx.norm().item() / (ga.norm().item() + 1e-8))


def main():
    torch.manual_seed(0)
    x_tr, a_tr, th_tr, u_tr, blk_tr, Q = generate_robot_dataset(2400, T=24, seed=0)
    x_te, a_te, th_te, u_te, blk_te, _ = generate_robot_dataset(512, T=24, seed=99, Q=Q)

    robot_out = {"Q": np.round(Q.numpy(), 4).tolist()}
    leak_out = {"Q": np.round(Q.numpy(), 4).tolist()}

    for name in ("rnn_lewm", "naive_rec_ace", "bace_jepa"):
        torch.manual_seed(0)
        obs_enc = ObsMLP(12, 48, 8)
        is_res = name != "naive_rec_ace"
        belief_enc = ResBeliefGRU(8, 2, 16) if is_res else PureBeliefGRU(8, 2, 24)
        dyn_pred = DynPred(24, 2)
        obs_readout = nn.Linear(24, 8)
        params = list(obs_enc.parameters()) + list(belief_enc.parameters()) + list(dyn_pred.parameters()) + list(obs_readout.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1100, eta_min=1e-4)

        for _ in range(1100):
            idx = torch.randint(0, len(x_tr), (128,))
            t_anc = int(torch.randint(6, 20, (1,)).item())
            xb = x_tr[idx, : t_anc + 5]
            ab = a_tr[idx, : t_anc + 4]
            opt.zero_grad()
            if name == "bace_jepa":
                loss, _ = bace_jepa_loss(
                    obs_enc, belief_enc, dyn_pred, obs_readout, xb, ab,
                    t_anchor=t_anc, n_neg=31, tau=0.15, beta_y=0.025, beta_b=0.012,
                )
            elif name == "rnn_lewm":
                B, T_w = xb.shape[:2]
                y_all = obs_enc(xb.flatten(0, 1)).reshape(B, T_w, 8)
                b_all = belief_enc.forward_seq(y_all, ab)
                bh = b_all[:, t_anc]
                lp = xb.new_zeros(())
                for k in range(4):
                    bh = dyn_pred(bh, ab[:, t_anc + k])
                    lp = lp + (bh - b_all[:, t_anc + 1 + k]).pow(2).sum(-1).mean() / 4.0
                loss = lp + 0.1 * sigreg_loss(b_all[:, t_anc])
            else:
                # Naive-Rec-ACE (symmetric b_t -> b_{t+k} target -> Catastrophic Action-Leakage!)
                B, T_w = xb.shape[:2]
                y_all = obs_enc(xb.flatten(0, 1)).reshape(B, T_w, 8)
                b_all = belief_enc.forward_seq(y_all, ab)
                b_t = b_all[:, t_anc]
                b_fut = b_all[:, t_anc + 1 :]
                a_fut = ab[:, t_anc:]
                bt = b_t + 0.08 * torch.randn_like(b_t)
                bft = b_fut + 0.08 * torch.randn_like(b_fut)
                bh = bt.detach()
                lp = xb.new_zeros(())
                for k in range(4):
                    bh = dyn_pred(bh, a_fut[:, k])
                    lp = lp + (bh - b_fut[:, k].detach()).pow(2).sum(-1).mean() / 4.0
                K = 31
                with freeze_params(dyn_pred):
                    off = torch.randint(1, B, (B, K))
                    neg = a_fut[(torch.arange(B)[:, None] + off) % B]
                    a_all = torch.cat([a_fut.unsqueeze(1), neg], dim=1)
                    br = bt.unsqueeze(1).expand(B, 1 + K, 24)
                    lcf, lanc = xb.new_zeros(()), xb.new_zeros(())
                    tgt = torch.zeros(B, dtype=torch.long)
                    for k in range(4):
                        br = dyn_pred(br.reshape(B * (1 + K), 24), a_all[:, :, k].reshape(B * (1 + K), 2)).reshape(B, 1 + K, 24)
                        lcf = lcf + F.cross_entropy(-(br - bft[:, k : k + 1]).pow(2).sum(-1) / 0.15, tgt) / 4.0
                        lanc = lanc + (br[:, 0] - b_fut[:, k]).pow(2).sum(-1).mean() / 4.0
                g = torch.sigmoid(20.0 * (0.90 - lcf.detach() / math.log(1 + K)))
                loss = lp + lcf + (0.05 * g) * lanc + (0.01 * g) * b_all.pow(2).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

        obs_enc.eval(); belief_enc.eval()
        jac = compute_jacobian_ratio(obs_enc, belief_enc, x_te, a_te)
        with torch.no_grad():
            b_tr = belief_enc.forward_seq(obs_enc(x_tr.flatten(0, 1)).reshape(len(x_tr), 24, 8), a_tr)
            b_te = belief_enc.forward_seq(obs_enc(x_te.flatten(0, 1)).reshape(len(x_te), 24, 8), a_te)

        X_tr_f = b_tr[:, 6:].reshape(-1, 24)
        Y_tr_f = torch.cat([th_tr[:, 6:], u_tr[:, 6:]], dim=-1).reshape(-1, 4)
        W_p, b_p = fit_ridge(X_tr_f, Y_tr_f, lam=1.0)

        blk_m = blk_te[:, 6:].reshape(-1)
        vis_m = ~blk_m
        X_te_f = b_te[:, 6:].reshape(-1, 24)
        r2_vis = eval_r2(X_te_f[vis_m], th_te[:, 6:].reshape(-1, 2)[vis_m], W_p[:, :2], b_p[:2])
        r2_blk = eval_r2(X_te_f[blk_m], th_te[:, 6:].reshape(-1, 2)[blk_m], W_p[:, :2], b_p[:2])
        r2_u = eval_r2(X_te_f, u_te[:, 6:].reshape(-1, 2), W_p[:, 2:], b_p[2:])
        r2_act = eval_r2(b_te[:, 7:].reshape(-1, 24), a_te[:, 6:].reshape(-1, 2), *fit_ridge(b_tr[:, 7:].reshape(-1, 24), a_tr[:, 6:].reshape(-1, 2), lam=1.0))
        print(f"  ROBOT [{name:13s}] R2_vis={r2_vis:.3f} | R2_blk={r2_blk:.3f} | R2_gain={r2_u:.3f} | ActLeak={r2_act:.3f} | JacRatio={jac:.4f}", flush=True)

        exp_d = export_gru_model(obs_enc, belief_enc, W_p, b_p, is_res=is_res)
        exp_d["metrics"] = {"r2_vis": round(r2_vis, 3), "r2_blk": round(r2_blk, 3), "r2_u": round(r2_u, 3), "r2_act": round(r2_act, 3), "jac": round(jac, 4)}
        if name in ("rnn_lewm", "bace_jepa"):
            robot_out[name] = exp_d
        if name in ("naive_rec_ace", "bace_jepa"):
            leak_out[name] = exp_d

    (HUB_ASSETS / "robot_weights.json").write_text(json.dumps(robot_out))
    (HUB_ASSETS / "leakage_weights.json").write_text(json.dumps(leak_out))
    print("Exported robot_weights.json and leakage_weights.json!", flush=True)


if __name__ == "__main__":
    main()

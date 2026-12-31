"""
train_and_export_asteroids_game.py
==================================
Trains REAL PyTorch `LeWM (SIGReg)`, `Action-NCE (InvDyn)`, and `ACE-JEPA (Ours, ace_jepa_loss)`
on a 2D Tier-2 Exogenous Hazard Arena (Player Ship + Killer Asteroid that perturbs the ship
on proximity/contact + 6D Giant Plasma Nebula Distractor dominating 95% of observation variance).

Demonstrates Paper 1's signature theorem live in the browser:
  - `LeWM (SIGReg)`     : Hypnotized by the 6D plasma distractor -> blind to ship & asteroid!
  - `Action-NCE (InvDyn)`: Recovers Tier-1 ship (~0.99), yet BLIND to Tier-2 killer asteroid!
  - `ACE-JEPA (Ours)`   : Rejects plasma distractor, recovers BOTH Tier-1 ship & Tier-2 asteroid!

Exports exact neural weights to `jepa-hub/docs/assets/asteroids_weights.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACE_ROOT = Path("/Users/michiel/Developer/play/jepa/ace-jepa")
if str(ACE_ROOT) not in sys.path:
    sys.path.insert(0, str(ACE_ROOT))

from ace_jepa import ace_jepa_loss

HUB_ASSETS = Path("/Users/michiel/Developer/play/jepa/jepa-hub/docs/assets")
HUB_ASSETS.mkdir(parents=True, exist_ok=True)


def generate_asteroid_dataset(n_eps: int = 3072, T: int = 6, seed: int = 0, Q: torch.Tensor | None = None):
    """Tier-1 ship s_c (2D), Tier-2 killer asteroid s_e (2D, perturbs ship via gravitational pull), 6D distractor d."""
    g = torch.Generator().manual_seed(seed)
    if Q is None:
        Q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
    sc = torch.empty(n_eps, 2).uniform_(-0.75, 0.75, generator=g)
    se = torch.empty(n_eps, 2).uniform_(-0.75, 0.75, generator=g)
    ve = torch.empty(n_eps, 2).uniform_(-0.14, 0.14, generator=g)
    d = torch.randn(n_eps, 6, generator=g)
    a = torch.empty(n_eps, T - 1, 2).uniform_(-1.0, 1.0, generator=g)

    obs, sc_all, se_all = [], [], []
    for t in range(T):
        raw = torch.cat([sc, se, 3.5 * d, torch.zeros(n_eps, 2)], dim=-1)
        obs.append(raw @ Q.T)
        sc_all.append(sc.clone())
        se_all.append(se.clone())
        if t < T - 1:
            # Realistic local Tier-2 asteroid hazard: knocks ship strongly when within proximity radius 0.48!
            diff = sc - se
            dist = diff.norm(dim=-1, keepdim=True).clamp_min(0.05)
            contact = torch.sigmoid(18.0 * (0.48 - dist))
            hazard_force = 0.45 * contact * (diff / dist)
            sc = torch.clamp(0.82 * sc + 0.26 * a[:, t] + hazard_force + 0.01 * torch.randn(n_eps, 2, generator=g), -0.95, 0.95)
            se = torch.clamp(0.92 * se + ve + 0.02 * torch.randn(n_eps, 2, generator=g), -0.90, 0.90)
            d = 0.985 * d + 0.15 * torch.randn(n_eps, 6, generator=g)
    return torch.stack(obs, 1), a, torch.stack(sc_all, 1), torch.stack(se_all, 1), Q


class EncMLP(nn.Module):
    def __init__(self, d_in=12, d_h=64, d_z=8):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_h)
        self.fc2 = nn.Linear(d_h, d_z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class PredMLP(nn.Module):
    def __init__(self, d_z=8, d_a=2, d_h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, d_h), nn.Tanh(), nn.Linear(d_h, d_z))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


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


def main():
    torch.manual_seed(0)
    x_tr, a_tr, sc_tr, se_tr, Q = generate_asteroid_dataset(3072, T=5, seed=0)
    x_te, a_te, sc_te, se_te, _ = generate_asteroid_dataset(512, T=5, seed=99, Q=Q)
    results = {"Q": np.round(Q.numpy(), 4).tolist()}

    for name in ("lewm", "action_nce", "ace_jepa"):
        torch.manual_seed(0)
        enc = EncMLP(12, 64, 8)
        pred = PredMLP(8, 2, 64)
        # Separate inverse-dynamics head for Action-NCE baseline
        inv_head = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 2))
        params = list(enc.parameters()) + list(pred.parameters()) + list(inv_head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1100, eta_min=1e-4)

        for _ in range(1100):
            idx = torch.randint(0, len(x_tr), (128,))
            xb, ab = x_tr[idx], a_tr[idx]
            opt.zero_grad()
            if name == "ace_jepa":
                loss, _ = ace_jepa_loss(enc, pred, xb, ab, n_neg=31, tau=0.15, beta=0.015)
            elif name == "lewm":
                z = enc(xb.flatten(0, 1)).reshape(128, 5, 8)
                zh = z[:, 0]
                lp = xb.new_zeros(())
                for k in range(4):
                    zh = pred(zh, ab[:, k])
                    lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean() / 4.0
                loss = lp + 0.1 * sigreg_loss(z[:, 0])
            else:
                # Action-NCE / Inverse-Dynamics + IB: predicts a_0 from (z_0, z_1) -> recovers Tier-1 ship, drops Tier-2 asteroid!
                z0 = enc(xb[:, 0])
                z1 = enc(xb[:, 1])
                z0t = z0 + 0.08 * torch.randn_like(z0)
                z1t = z1 + 0.08 * torch.randn_like(z1)
                a_hat = inv_head(torch.cat([z0t, z1t], dim=-1))
                loss = F.mse_loss(a_hat, ab[:, 0]) + 0.02 * (z0.pow(2).sum(-1).mean() + z1.pow(2).sum(-1).mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

        enc.eval()
        with torch.no_grad():
            Z_tr = enc(x_tr[:, 0])
            Z_te = enc(x_te[:, 0])
        Y_tr = torch.cat([sc_tr[:, 0], se_tr[:, 0]], dim=-1)
        W_p, b_p = fit_ridge(Z_tr, Y_tr, lam=1.0)
        r2_ship = eval_r2(Z_te, sc_te[:, 0], W_p[:, :2], b_p[:2])
        r2_ast = eval_r2(Z_te, se_te[:, 0], W_p[:, 2:], b_p[2:])
        print(f"  ASTEROID ARENA [{name:10s}] R2_ship (Tier 1) = {r2_ship:.3f} | R2_asteroid (Tier 2) = {r2_ast:.3f}", flush=True)
        results[name] = {
            "w1": np.round(enc.fc1.weight.detach().numpy(), 4).tolist(),
            "b1": np.round(enc.fc1.bias.detach().numpy(), 4).tolist(),
            "w2": np.round(enc.fc2.weight.detach().numpy(), 4).tolist(),
            "b2": np.round(enc.fc2.bias.detach().numpy(), 4).tolist(),
            "probe_w": np.round(W_p.detach().numpy(), 4).tolist(),
            "probe_b": np.round(b_p.detach().numpy(), 4).tolist(),
            "r2_ship": round(r2_ship, 3),
            "r2_ast": round(r2_ast, 3),
        }

    out_path = HUB_ASSETS / "asteroids_weights.json"
    out_path.write_text(json.dumps(results))
    print(f"Exported 3-way Asteroid Arena weights to {out_path} ({out_path.stat().st_size/1024:.1f} KB)!", flush=True)


if __name__ == "__main__":
    main()

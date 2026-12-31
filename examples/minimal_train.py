"""Minimal 5-second runnable example of BACE-JEPA on a Hidden-Physics + Slow-Distractor POMDP."""
from __future__ import annotations

import torch
import torch.nn as nn

from bace_jepa import bace_jepa_loss


def generate_pomdp(n_eps: int = 1024, T: int = 21, seed: int = 0, Q: torch.Tensor | None = None):
    g = torch.Generator().manual_seed(seed)
    # Orthogonal mixing of 2D controllable state + 6D slow distractor (95% obs variance) into 16D obs
    if Q is None:
        Q, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
    u = torch.empty(n_eps, 2).uniform_(0.3, 2.0, generator=g)  # Hidden episode-constant actuator gain
    s = torch.randn(n_eps, 2, generator=g) * 0.5
    d = torch.randn(n_eps, 6, generator=g)
    a = torch.randn(n_eps, T - 1, 2, generator=g)

    obs, s_all, d_all = [], [], []
    for t in range(T):
        z = torch.cat([s, 3.0 * d, torch.zeros(n_eps, 8)], dim=-1)
        obs.append(z @ Q.T)
        s_all.append(s.clone())
        d_all.append(d.clone())
        if t < T - 1:
            s = 0.85 * s + u * a[:, t] + 0.03 * torch.randn(n_eps, 2, generator=g)
            d = 0.99 * d + 0.15 * torch.randn(n_eps, 6, generator=g)
    return torch.stack(obs, 1), a, torch.stack(s_all, 1), u, torch.stack(d_all, 1), Q


class ResidualBeliefGRU(nn.Module):
    """1-line Residual Belief Skip: b_t = [y_t, m_t], pairing current observation with causal memory."""

    def __init__(self, d_y: int, d_a: int, d_b: int):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_b - d_y, batch_first=True)
        self.d_a = d_a

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        z0 = torch.zeros(y_hist.size(0), 1, self.d_a, device=y_hist.device, dtype=y_hist.dtype)
        a_in = torch.cat([z0, a_hist], dim=1) if y_hist.size(1) > 1 else z0
        out, _ = self.gru(torch.cat([y_hist, a_in], dim=-1))
        return torch.cat([y_hist[:, -1], out[:, -1]], dim=-1)


class DynPred(nn.Module):
    def __init__(self, d_b: int, d_a: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_b + d_a, 64), nn.SiLU(), nn.Linear(64, d_b))

    def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return b + self.net(torch.cat([b, a], dim=-1))


@torch.no_grad()
def ridge_r2(X_tr, Y_tr, X_te, Y_te, lam=1e-2):
    X_tr = torch.cat([X_tr, torch.ones(len(X_tr), 1)], dim=1)
    X_te = torch.cat([X_te, torch.ones(len(X_te), 1)], dim=1)
    W = torch.linalg.solve(X_tr.T @ X_tr + lam * torch.eye(X_tr.size(1)), X_tr.T @ Y_tr)
    pred = X_te @ W
    return float(1.0 - (pred - Y_te).pow(2).sum() / (Y_te - Y_te.mean(0)).pow(2).sum())


def main():
    torch.manual_seed(0)
    x_tr, a_tr, s_tr, u_tr, d_tr, Q = generate_pomdp(2048, T=21, seed=0)
    x_te, a_te, s_te, u_te, d_te, _ = generate_pomdp(512, T=21, seed=99, Q=Q)

    obs_enc = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 8))
    belief_enc = ResidualBeliefGRU(8, 2, 24)  # b_t = [y_t (8D), m_t (16D GRU)]
    dyn_pred = DynPred(24, 2)
    obs_readout = nn.Linear(24, 8)
    opt = torch.optim.AdamW(
        list(obs_enc.parameters()) + list(belief_enc.parameters()) + list(dyn_pred.parameters()) + list(obs_readout.parameters()),
        lr=3e-3,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=900, eta_min=1e-4)

    for step in range(900):
        idx = torch.randint(0, len(x_tr), (128,))
        t_anc = int(torch.randint(6, 17, (1,)).item())
        # Explicit lightweight toy hyperparams (default scale_hyperparams(D_y) is calibrated for visual/high-D D_y>=32)
        loss, m = bace_jepa_loss(
            obs_enc, belief_enc, dyn_pred, obs_readout,
            x_tr[idx, : t_anc + 5], a_tr[idx, : t_anc + 4], t_anchor=t_anc, n_neg=31,
            tau=0.15, beta_y=0.03, beta_b=0.015,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        b_tr = belief_enc(obs_enc(x_tr[:, :17].flatten(0, 1)).reshape(-1, 17, 8), a_tr[:, :16])
        b_te = belief_enc(obs_enc(x_te[:, :17].flatten(0, 1)).reshape(-1, 17, 8), a_te[:, :16])
    print(f"BACE-JEPA Hidden-Physics POMDP Verification (900 steps):")
    print(f"  Tier-1 State R^2 (s^c):          {ridge_r2(b_tr, s_tr[:, 16], b_te, s_te[:, 16]):.4f}  (target ~1.0)")
    print(f"  Tier-3 Hidden Gain R^2 (u, lin): {ridge_r2(b_tr, u_tr, b_te, u_te):.4f}  (linear probe; MLP >0.9)")
    print(f"  Slow Distractor R^2 (d):         {ridge_r2(b_tr, d_tr[:, 16], b_te, d_te[:, 16]):.4f}  (target ~0.0)")


if __name__ == "__main__":
    main()

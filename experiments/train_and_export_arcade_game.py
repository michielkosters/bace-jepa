"""
train_and_export_arcade_game.py
===============================
Trains REAL PyTorch `BACE-JEPA` (using `bace_jepa_loss`) vs `RNN-LeWM` (SIGReg) on the
Neon Highway Arcade POMDP (car position x, velocity vx, invisible crosswind w, 6D chaotic
distractor storm dominating 95% of observation variance, and opaque overpass tunnels),
verifies strong real-time tracking & hidden-wind ID, and exports the exact neural network
weights to `jepa-hub/docs/assets/game_weights.json` for 60-FPS in-browser inference!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bace_jepa import bace_jepa_loss

HUB_ASSETS = Path("/Users/michiel/Developer/play/jepa/jepa-hub/docs/assets")
HUB_ASSETS.mkdir(parents=True, exist_ok=True)


def generate_arcade_dataset(n_eps: int = 2048, T: int = 24, seed: int = 0, Q: torch.Tensor | None = None):
    g = torch.Generator().manual_seed(seed)
    # 12D mixed observation: [x, vx, 3.5 * d (6D chaotic storm), 4D zeros] @ Q.T
    if Q is None:
        Q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
    x = torch.empty(n_eps, 1).uniform_(-0.7, 0.7, generator=g)
    vx = torch.zeros(n_eps, 1)
    w = torch.empty(n_eps, 1).uniform_(-0.14, 0.14, generator=g)  # Invisible crosswind
    d = torch.randn(n_eps, 6, generator=g)
    a = torch.zeros(n_eps, T - 1, 1)
    a_prev = torch.zeros(n_eps, 1)
    for t in range(T - 1):
        a_cur = torch.clamp(0.55 * a_prev + torch.empty(n_eps, 1).uniform_(-0.85, 0.85, generator=g), -1.0, 1.0)
        a[:, t] = a_cur
        a_prev = a_cur

    # Random 3-step tunnel occlusion window per episode
    t_tun = torch.randint(7, 17, (n_eps,), generator=g)

    obs, x_all, vx_all, w_all, d_all, occ_all = [], [], [], [], [], []
    for t in range(T):
        in_tun = (t >= t_tun) & (t < t_tun + 3)
        # When inside tunnel, car position x is 100% hidden (zeroed out), while distractor storm still rages!
        s_vis = torch.cat([x, vx], dim=-1) * (~in_tun).float().unsqueeze(-1)
        raw = torch.cat([s_vis, 3.5 * d, torch.zeros(n_eps, 4)], dim=-1)
        obs.append(raw @ Q.T)
        x_all.append(x.clone())
        vx_all.append(vx.clone())
        w_all.append(w.clone())
        d_all.append(d.clone())
        occ_all.append(in_tun.clone())
        if t < T - 1:
            x_next = torch.clamp(0.82 * x + 0.28 * a[:, t] + w + 0.012 * torch.randn(n_eps, 1, generator=g), -0.92, 0.92)
            vx = x_next - x
            x = x_next
            d = 0.985 * d + 0.16 * torch.randn(n_eps, 6, generator=g)

    return (
        torch.stack(obs, 1),
        a,
        torch.stack(x_all, 1),
        torch.stack(vx_all, 1),
        torch.stack(w_all, 1),
        torch.stack(d_all, 1),
        torch.stack(occ_all, 1),
        Q,
    )


class ObsMLP(nn.Module):
    def __init__(self, d_in=12, d_h=48, d_y=8):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_h)
        self.fc2 = nn.Linear(d_h, d_y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class ResBeliefGRU(nn.Module):
    """b_t = [y_t (8D), m_t (16D GRU)] -> 24D."""
    def __init__(self, d_y=8, d_a=1, d_m=16):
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


class DynPred(nn.Module):
    def __init__(self, d_b=24, d_a=1):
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
def fit_ridge_probe(X_tr: torch.Tensor, Y_tr: torch.Tensor, lam: float = 1.0):
    X1 = torch.cat([X_tr, torch.ones(len(X_tr), 1)], dim=1)
    A = X1.T @ X1 + lam * torch.eye(X1.size(1))
    A[-1, -1] -= lam
    W = torch.linalg.solve(A, X1.T @ Y_tr)
    return W[:-1], W[-1]  # (D, out), (out,)


@torch.no_grad()
def eval_r2(X_te: torch.Tensor, Y_te: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> float:
    pred = X_te @ W + b
    return float(1.0 - (pred - Y_te).pow(2).sum() / (Y_te - Y_te.mean(0)).pow(2).sum().clamp_min(1e-8))


def export_model_dict(obs_enc: ObsMLP, belief_enc: ResBeliefGRU, W_probe: torch.Tensor, b_probe: torch.Tensor) -> dict:
    gru = belief_enc.gru
    return {
        "obs_w1": np.round(obs_enc.fc1.weight.detach().cpu().numpy(), 4).tolist(),
        "obs_b1": np.round(obs_enc.fc1.bias.detach().cpu().numpy(), 4).tolist(),
        "obs_w2": np.round(obs_enc.fc2.weight.detach().cpu().numpy(), 4).tolist(),
        "obs_b2": np.round(obs_enc.fc2.bias.detach().cpu().numpy(), 4).tolist(),
        "gru_w_ih": np.round(gru.weight_ih_l0.detach().cpu().numpy(), 4).tolist(),
        "gru_w_hh": np.round(gru.weight_hh_l0.detach().cpu().numpy(), 4).tolist(),
        "gru_b_ih": np.round(gru.bias_ih_l0.detach().cpu().numpy(), 4).tolist(),
        "gru_b_hh": np.round(gru.bias_hh_l0.detach().cpu().numpy(), 4).tolist(),
        "probe_w": np.round(W_probe.detach().cpu().numpy(), 4).tolist(),
        "probe_b": np.round(b_probe.detach().cpu().numpy(), 4).tolist(),
    }


def main():
    torch.manual_seed(0)
    x_tr, a_tr, s_tr, vx_tr, w_tr, d_tr, occ_tr, Q = generate_arcade_dataset(2048, T=24, seed=0)
    x_te, a_te, s_te, vx_te, w_te, d_te, occ_te, _ = generate_arcade_dataset(512, T=24, seed=99, Q=Q)

    results = {"Q": np.round(Q.numpy(), 4).tolist()}

    for name in ("rnn_lewm", "bace_jepa"):
        torch.manual_seed(0)
        obs_enc = ObsMLP(12, 48, 8)
        belief_enc = ResBeliefGRU(8, 1, 16)
        dyn_pred = DynPred(24, 1)
        obs_readout = nn.Linear(24, 8)
        params = list(obs_enc.parameters()) + list(belief_enc.parameters()) + list(dyn_pred.parameters()) + list(obs_readout.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1100, eta_min=1e-4)

        for step in range(1100):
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
            else:
                B, T_w = xb.shape[:2]
                y_all = obs_enc(xb.flatten(0, 1)).reshape(B, T_w, 8)
                b_all = belief_enc.forward_seq(y_all, ab)
                bh = b_all[:, t_anc]
                lp = xb.new_zeros(())
                for k in range(4):
                    bh = dyn_pred(bh, ab[:, t_anc + k])
                    lp = lp + (bh - b_all[:, t_anc + 1 + k]).pow(2).sum(-1).mean() / 4.0
                loss = lp + 0.1 * sigreg_loss(b_all[:, t_anc])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

        obs_enc.eval(); belief_enc.eval()
        with torch.no_grad():
            y_tr_all = obs_enc(x_tr.flatten(0, 1)).reshape(len(x_tr), 24, 8)
            b_tr_all = belief_enc.forward_seq(y_tr_all, a_tr)
            y_te_all = obs_enc(x_te.flatten(0, 1)).reshape(len(x_te), 24, 8)
            b_te_all = belief_enc.forward_seq(y_te_all, a_te)

        # Fit joint [x, vx, w] linear probe on t >= 6
        X_tr_f = b_tr_all[:, 6:].reshape(-1, 24)
        Y_tr_f = torch.cat([s_tr[:, 6:], vx_tr[:, 6:], w_tr[:, 6:]], dim=-1).reshape(-1, 3)
        W_p, b_p = fit_ridge_probe(X_tr_f, Y_tr_f, lam=1.0)

        occ_m = occ_te[:, 6:].reshape(-1)
        vis_m = ~occ_m
        X_te_f = b_te_all[:, 6:].reshape(-1, 24)
        Y_te_x = s_te[:, 6:].reshape(-1, 1)
        Y_te_w = w_te[:, 6:].reshape(-1, 1)
        r2_vis = eval_r2(X_te_f[vis_m], Y_te_x[vis_m], W_p[:, :1], b_p[:1])
        r2_occ = eval_r2(X_te_f[occ_m], Y_te_x[occ_m], W_p[:, :1], b_p[:1])
        r2_w = eval_r2(X_te_f, Y_te_w, W_p[:, 2:3], b_p[2:3])
        print(f"  [{name:10s}] R2_vis={r2_vis:.3f} | R2_tunnel_occ={r2_occ:.3f} | R2_wind={r2_w:.3f}", flush=True)

        results[name] = export_model_dict(obs_enc, belief_enc, W_p, b_p)
        results[f"{name}_metrics"] = {"r2_vis": round(r2_vis, 3), "r2_occ": round(r2_occ, 3), "r2_wind": round(r2_w, 3)}

    out_path = HUB_ASSETS / "game_weights.json"
    out_path.write_text(json.dumps(results))
    print(f"Exported real PyTorch weights to {out_path} ({out_path.stat().st_size/1024:.1f} KB)!", flush=True)


if __name__ == "__main__":
    main()

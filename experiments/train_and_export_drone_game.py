"""
train_and_export_drone_game.py
==============================
Trains REAL PyTorch `BACE-JEPA` (using `bace_jepa_loss`) vs `RNN-LeWM` (SIGReg) on a
2D Blindfolded Rocket Drone POMDP:
  - 2D drone position (x, y) in [-0.92, 0.92]^2 driven by 2D thrusters (ax, ay)
  - 2D strictly invisible solar wind / gravity (wx, wy) ~ U[-0.14, 0.14]^2
  - 6D high-variance chaotic plasma storm distractors (95% of obs variance)
  - Central opaque Dark Nebula cloud (|x| < 0.36 & |y| < 0.36) hiding the drone completely!

Verifies closed-loop Quantum Ring capture rate for both models (pure belief-only control,
zero ground-truth state) and exports exact neural weights to `jepa-hub/docs/assets/drone_weights.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bace_jepa import bace_jepa_loss

HUB_ASSETS = Path("/Users/michiel/Developer/play/jepa/jepa-hub/docs/assets")
HUB_ASSETS.mkdir(parents=True, exist_ok=True)


def generate_drone_dataset(n_eps: int = 2400, T: int = 24, seed: int = 0, Q: torch.Tensor | None = None):
    g = torch.Generator().manual_seed(seed)
    # 12D mixed obs: [x, y, 3.5 * d (6D plasma storm), 4D zeros] @ Q.T
    if Q is None:
        Q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
    pos = torch.empty(n_eps, 2).uniform_(-0.75, 0.75, generator=g)
    wind = torch.empty(n_eps, 2).uniform_(-0.14, 0.14, generator=g)
    d = torch.randn(n_eps, 6, generator=g)
    a = torch.zeros(n_eps, T - 1, 2)
    a_prev = torch.zeros(n_eps, 2)
    for t in range(T - 1):
        a_cur = torch.clamp(0.50 * a_prev + torch.empty(n_eps, 2).uniform_(-0.90, 0.90, generator=g), -1.0, 1.0)
        a[:, t] = a_cur
        a_prev = a_cur

    obs, p_all, w_all, occ_all = [], [], [], []
    for t in range(T):
        # Spatial opaque Dark Nebula cloud in center of 2D arena (after t>=4 so GRU has warmup)
        in_neb = (pos[:, 0].abs() < 0.36) & (pos[:, 1].abs() < 0.36) & (t >= 4)
        s_vis = pos * (~in_neb).float().unsqueeze(-1)
        raw = torch.cat([s_vis, 3.5 * d, torch.zeros(n_eps, 4)], dim=-1)
        obs.append(raw @ Q.T)
        p_all.append(pos.clone())
        w_all.append(wind.clone())
        occ_all.append(in_neb.clone())
        if t < T - 1:
            pos = torch.clamp(0.84 * pos + 0.26 * a[:, t] + wind + 0.012 * torch.randn(n_eps, 2, generator=g), -0.92, 0.92)
            d = 0.985 * d + 0.16 * torch.randn(n_eps, 6, generator=g)

    return torch.stack(obs, 1), a, torch.stack(p_all, 1), torch.stack(w_all, 1), torch.stack(occ_all, 1), Q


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
def fit_ridge_probe(X_tr: torch.Tensor, Y_tr: torch.Tensor, lam: float = 1.0):
    X1 = torch.cat([X_tr, torch.ones(len(X_tr), 1)], dim=1)
    A = X1.T @ X1 + lam * torch.eye(X1.size(1))
    A[-1, -1] -= lam
    W = torch.linalg.solve(A, X1.T @ Y_tr)
    return W[:-1], W[-1]


@torch.no_grad()
def eval_r2(X_te: torch.Tensor, Y_te: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> float:
    pred = X_te @ W + b
    return float(1.0 - (pred - Y_te).pow(2).sum() / (Y_te - Y_te.mean(0)).pow(2).sum().clamp_min(1e-8))


def export_model(obs_enc: ObsMLP, belief_enc: ResBeliefGRU, dyn_pred: DynPred, obs_readout: nn.Linear, W_p: torch.Tensor, b_p: torch.Tensor) -> dict:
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
        "dyn_w1": np.round(dyn_pred.net[0].weight.detach().cpu().numpy(), 4).tolist(),
        "dyn_b1": np.round(dyn_pred.net[0].bias.detach().cpu().numpy(), 4).tolist(),
        "dyn_w2": np.round(dyn_pred.net[2].weight.detach().cpu().numpy(), 4).tolist(),
        "dyn_b2": np.round(dyn_pred.net[2].bias.detach().cpu().numpy(), 4).tolist(),
        "ro_w": np.round(obs_readout.weight.detach().cpu().numpy(), 4).tolist(),
        "ro_b": np.round(obs_readout.bias.detach().cpu().numpy(), 4).tolist(),
        "probe_w": np.round(W_p.detach().cpu().numpy(), 4).tolist(),
        "probe_b": np.round(b_p.detach().cpu().numpy(), 4).tolist(),
    }


def main():
    torch.manual_seed(0)
    x_tr, a_tr, p_tr, w_tr, occ_tr, Q = generate_drone_dataset(2400, T=24, seed=0)
    x_te, a_te, p_te, w_te, occ_te, _ = generate_drone_dataset(512, T=24, seed=99, Q=Q)
    results = {"Q": np.round(Q.numpy(), 4).tolist()}

    for name in ("rnn_lewm", "bace_jepa"):
        torch.manual_seed(0)
        obs_enc = ObsMLP(12, 48, 8)
        belief_enc = ResBeliefGRU(8, 2, 16)
        dyn_pred = DynPred(24, 2)
        obs_readout = nn.Linear(24, 8)
        params = list(obs_enc.parameters()) + list(belief_enc.parameters()) + list(dyn_pred.parameters()) + list(obs_readout.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1200, eta_min=1e-4)

        for _ in range(1200):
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
            b_tr = belief_enc.forward_seq(obs_enc(x_tr.flatten(0, 1)).reshape(len(x_tr), 24, 8), a_tr)
            b_te = belief_enc.forward_seq(obs_enc(x_te.flatten(0, 1)).reshape(len(x_te), 24, 8), a_te)

        # Fit 4D probe: [x, y, wx, wy]
        X_tr_f = b_tr[:, 6:].reshape(-1, 24)
        Y_tr_f = torch.cat([p_tr[:, 6:], w_tr[:, 6:]], dim=-1).reshape(-1, 4)
        W_p, b_p = fit_ridge_probe(X_tr_f, Y_tr_f, lam=1.0)

        occ_m = occ_te[:, 6:].reshape(-1)
        vis_m = ~occ_m
        X_te_f = b_te[:, 6:].reshape(-1, 24)
        Y_te_p = p_te[:, 6:].reshape(-1, 2)
        Y_te_w = w_te[:, 6:].reshape(-1, 2)
        r2_vis = eval_r2(X_te_f[vis_m], Y_te_p[vis_m], W_p[:, :2], b_p[:2])
        r2_occ = eval_r2(X_te_f[occ_m], Y_te_p[occ_m], W_p[:, :2], b_p[:2])
        r2_w = eval_r2(X_te_f, Y_te_w, W_p[:, 2:], b_p[2:])
        print(f"  2D DRONE [{name:10s}] R2_vis={r2_vis:.3f} | R2_nebula={r2_occ:.3f} | R2_wind={r2_w:.3f}", flush=True)

        results[name] = export_model(obs_enc, belief_enc, dyn_pred, obs_readout, W_p, b_p)
        results[f"{name}_metrics"] = {"r2_vis": round(r2_vis, 3), "r2_occ": round(r2_occ, 3), "r2_wind": round(r2_w, 3)}

    # Quick closed-loop 2D Quantum Ring capture verification!
    Q_np = Q.numpy()
    def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    for name in ("rnn_lewm", "bace_jepa"):
        w = {k: np.array(v, dtype=np.float32) for k, v in results[name].items()}
        rng = np.random.default_rng(11)
        h = np.zeros(16, dtype=np.float32)
        pos = np.zeros(2, dtype=np.float32)
        pa = np.zeros(2, dtype=np.float32)
        d = rng.standard_normal(6).astype(np.float32) * 0.8
        wind = np.array([0.11, -0.10], dtype=np.float32)
        ring = np.array([0.10, -0.15], dtype=np.float32)  # inside Dark Nebula!
        captures = 0
        for _ in range(300):
            in_neb = abs(pos[0]) < 0.36 and abs(pos[1]) < 0.36
            d = 0.985 * d + 0.16 * rng.standard_normal(6).astype(np.float32)
            raw = np.zeros(12, dtype=np.float32)
            if not in_neb: raw[:2] = pos
            raw[2:8] = 3.5 * d
            obs = Q_np @ raw
            y = w["obs_w2"] @ np.tanh(w["obs_w1"] @ obs + w["obs_b1"]) + w["obs_b2"]
            inp = np.concatenate([y, pa]).astype(np.float32)
            gi = w["gru_w_ih"] @ inp + w["gru_b_ih"]
            gh = w["gru_w_hh"] @ h + w["gru_b_hh"]
            r = sigmoid(gi[:16] + gh[:16]); z = sigmoid(gi[16:32] + gh[16:32])
            h = (1 - z) * np.tanh(gi[32:48] + r * gh[32:48]) + z * h
            out = np.concatenate([y, h]) @ w["probe_w"] + w["probe_b"]
            ph, wh = out[:2], out[2:]
            act = np.clip((ring - 0.84 * ph - wh) / 0.26, -1.0, 1.0).astype(np.float32)
            pa = act
            pos = np.clip(0.84 * pos + 0.26 * act + wind + 0.01 * rng.standard_normal(2), -0.92, 0.92).astype(np.float32)
            if np.linalg.norm(pos - ring) < 0.16:
                captures += 1
                ring = rng.uniform(-0.72, 0.72, size=2).astype(np.float32)
        print(f"  2D QUANTUM RING CAPTURES [{name:10s}]: {captures} rings captured in 300 steps!", flush=True)

    out_path = HUB_ASSETS / "drone_weights.json"
    out_path.write_text(json.dumps(results))
    print(f"Exported 2D Drone weights to {out_path} ({out_path.stat().st_size/1024:.1f} KB)!", flush=True)


if __name__ == "__main__":
    main()

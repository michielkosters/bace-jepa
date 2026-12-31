"""
Experiment 2B: Visual Pixel-Recon RSSM Baseline & BACE-JEPA Ablations on 32x32 RGB Visual Pillar POMDP.

Matches `exp2_residual_belief_check.py` identically:
  - 32x32 RGB Visual Hidden-Physics + Opaque Pillar Occlusion + Large Distractor Arena
  - `ConvEncoder32` (d_y=12) + `ResidualBeliefGRU` (d_b=24)
  - 2200 training steps, batch_size=64, H=4, n_neg=31, lr=2e-3, CosineAnnealingLR
  - 3 seeds [0, 1, 2], eval_seed=777+seed, same 768/512 eval split (seed=2026)

Compares 3 critical baselines / ablations against `exp2_residual_belief.json` (Full BACE-JEPA):
  1. `pixel_recon_rssm` : ConvEncoder32 + ResidualBeliefGRU + ResidualPred + 3-layer ConvTranspose2d
                          pixel decoder reconstructing 32x32 RGB frame o_hat_t = D(b_t) via pixel MSE
                          (Gaussian NLL) + 4-step forward latent prediction MSE.
  2. `bace_no_gate`     : BACE-JEPA without self-gating (g == 1, always-on beta_y, beta_b, lam_anc).
  3. `bace_no_anchor`   : BACE-JEPA without positive predictive anchor (lam_anc = 0).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_visual_pomdp_3seed as e2
from bace_jepa import bace_jepa_loss, scale_hyperparams


class ResidualBeliefGRU(nn.Module):
    """b_t = [y_t, m_t] where m_t = proj(GRU(y_{<=t}, a_{<t})) in R^{d_b - d_y}."""

    def __init__(self, d_y: int, d_a: int, d_b: int, d_hid: int = 96):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_hid, batch_first=True)
        self.proj = nn.Linear(d_hid, d_b - d_y)

    def forward(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        a_prev = torch.zeros_like(a_seq)
        a_prev[:, 1:] = a_seq[:, :-1]
        h, _ = self.gru(torch.cat([y_seq, a_prev], dim=-1))
        return torch.cat([y_seq, self.proj(h)], dim=-1)


class ConvDecoder32(nn.Module):
    """Matched 3-layer ConvTranspose2d pixel decoder mirroring ConvEncoder32: R^{d_b} -> (3, 32, 32)."""

    def __init__(self, d_b: int = 24):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_b, 64),
            nn.SiLU(),
            nn.Linear(64, 64 * 4 * 4),
            nn.SiLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(24, 3, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.Sigmoid(),
        )

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        h = self.fc(b).reshape(-1, 64, 4, 4)
        return self.deconv(h)


# Patch BeliefGRU cleanly to match exp2_residual_belief_check.py
e2.BeliefGRU = ResidualBeliefGRU


def train_exp2b_method(
    method: str,
    arena: e2.VisualHiddenPhysicsArena,
    *,
    steps: int = 2200,
    batch_size: int = 64,
    H: int = 4,
    d_y: int = 12,
    d_b: int = 24,
    n_neg: int = 31,
    lr: float = 2e-3,
    seed: int = 0,
):
    e2.set_seed(seed)
    enc = e2.ConvEncoder32(d_y).to(e2.DEVICE)
    belief = ResidualBeliefGRU(d_y, 2, d_b).to(e2.DEVICE)

    if method == "pixel_recon_rssm":
        pred = e2.ResidualPred(d_b, 2).to(e2.DEVICE)
        dec = ConvDecoder32(d_b).to(e2.DEVICE)
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters()) + list(dec.parameters())
    elif method in ("bace_no_gate", "bace_no_anchor"):
        pred = e2.BeliefToObsPred(d_b, 2, d_y).to(e2.DEVICE)
        dec = None
        params = list(enc.parameters()) + list(belief.parameters()) + list(pred.parameters())
    else:
        raise ValueError(f"Unknown method: {method}")

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    tau_y, beta_y = scale_hyperparams(d_y)
    _, beta_b = scale_hyperparams(d_b)
    sigma_y, sigma_b = 0.08, 0.08
    anchors = (6, 9, 12)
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
        b_all = belief(y_all, a_seq)

        if method == "pixel_recon_rssm":
            # 1. Pixel reconstruction loss: Gaussian NLL (0.5 * sum over C,H,W) on all frames
            obs_flat = obs.reshape(B * T, 3, 32, 32)
            obs_hat = dec(b_all.reshape(B * T, d_b))
            loss_recon_mse = F.mse_loss(obs_hat, obs_flat)
            loss_recon = 0.5 * (obs_hat - obs_flat).pow(2).sum(dim=(1, 2, 3)).mean()

            # 2. 4-step forward latent dynamics prediction MSE (matching anchors)
            b_win = torch.cat([b_all[:, t0 : t0 + H + 1] for t0 in anchors], dim=0)
            a_win = torch.cat([a_seq[:, t0 : t0 + H] for t0 in anchors], dim=0)
            b_hat = b_win[:, 0]
            loss_pred = obs.new_zeros(())
            for k in range(H):
                b_hat = pred(b_hat, a_win[:, k])
                loss_pred = loss_pred + (b_hat - b_win[:, k + 1].detach()).pow(2).sum(-1).mean() / H

            loss = loss_recon + loss_pred
            last_met = {
                "loss_recon_mse": float(loss_recon_mse.item()),
                "loss_recon": float(loss_recon.item()),
                "loss_pred": float(loss_pred.item()),
                "rate_b": float(b_all.pow(2).sum(-1).mean().item()),
            }

        elif method == "bace_no_gate":
            # Ablation: g === 1 (always-on beta_y, beta_b, lam_anc, no self-gating)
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
                lam_anc=0.05,
                gate_slope=20.0,
                gate_center=100.0,  # sigmoid(20 * (100 - x)) == 1.0 identically
                ib_scale=ib_s,
            )
            last_met = {
                "loss_cf": float(met["loss_cf"].item()),
                "loss_anc": float(met["loss_anc"].item()),
                "rate_y": float(met["rate_y"].item()),
                "rate_b": float(met["rate_b"].item()),
                "gate": float(met["gate"].item()),
            }

        elif method == "bace_no_anchor":
            # Ablation: lam_anc = 0 (no positive predictive anchor)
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
                lam_anc=0.0,
                ib_scale=ib_s,
            )
            last_met = {
                "loss_cf": float(met["loss_cf"].item()),
                "loss_anc": float(met["loss_anc"].item()),
                "rate_y": float(met["rate_y"].item()),
                "rate_b": float(met["rate_b"].item()),
                "gate": float(met["gate"].item()),
            }

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()

    if e2.DEVICE.type == "mps":
        torch.mps.synchronize()
    last_met["train_s"] = round(time.time() - t0_wall, 1)
    return enc, belief, pred, last_met


def main():
    parser = argparse.ArgumentParser(description="Experiment 2B: Visual Pixel-Recon RSSM & BACE-JEPA Ablations")
    parser.add_argument("--steps", type=int, default=2200, help="Training steps per method per seed")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--n-neg", type=int, default=31, help="Counterfactual negative count K")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial Adam learning rate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    parser.add_argument(
        "--ref-json",
        type=str,
        default="/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2_residual_belief.json",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2b_visual_rssm_and_ablations.json",
    )
    args = parser.parse_args()

    t_start = time.time()
    print(f"=== Experiment 2B: Visual Pixel-Recon RSSM & BACE-JEPA Ablations ({e2.DEVICE}) ===", flush=True)
    print(f"Config: steps={args.steps}, batch_size={args.batch_size}, n_neg={args.n_neg}, lr={args.lr}, seeds={args.seeds}", flush=True)

    ref_data = json.load(open(args.ref_json))
    ref_rows = ref_data["rows"]

    cfg = e2.VisualPOMDPConfig()
    arena = e2.VisualHiddenPhysicsArena(cfg, device=e2.DEVICE)

    e2.set_seed(2026)
    tr_data = e2.collect_eval_dataset(arena, n_eps=768)
    te_data = e2.collect_eval_dataset(arena, n_eps=512)

    methods = [
        ("Pixel-Recon RSSM", "pixel_recon_rssm", "pixel_recon_rssm"),
        ("BACE-JEPA w/o Self-Gating (g=1)", "bace_no_gate", "bace_jepa"),
        ("BACE-JEPA w/o Positive Anchor (lam_anc=0)", "bace_no_anchor", "bace_jepa"),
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

    results = {
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "n_neg": args.n_neg,
            "lr": args.lr,
            "seeds": args.seeds,
            "device": str(e2.DEVICE),
            "ref_json": args.ref_json,
        },
        "ref_bace_jepa_summary": ref_data["summary"],
        "methods": {},
    }

    for label, method_key, eval_mode in methods:
        print(f"\n--- Running {label} ({method_key}) ---", flush=True)
        rows = []
        train_rows = {}
        for seed in args.seeds:
            enc, bel, prd, train_met = train_exp2b_method(
                method_key,
                arena,
                steps=args.steps,
                batch_size=args.batch_size,
                n_neg=args.n_neg,
                lr=args.lr,
                seed=seed,
            )
            eval_met, _ = e2.evaluate_visual_model(
                eval_mode,
                enc,
                bel,
                prd,
                arena,
                tr_data,
                te_data,
                eval_seed=777 + seed,
            )
            eval_met["seed"] = seed
            eval_met["train_s"] = train_met["train_s"]
            rows.append(eval_met)
            train_rows[str(seed)] = train_met
            extra = " | ".join(f"{k}={v:.4f}" for k, v in train_met.items() if k != "train_s")
            print(
                f"  Seed {seed} | vis={eval_met['r2_s_vis']:6.3f} | occ={eval_met['r2_s_occ']:6.3f} | "
                f"w={eval_met['r2_w_lin']:5.2f}/{eval_met['r2_w_mlp']:5.2f} | "
                f"d={eval_met['r2_d_lin']:6.3f} | 4st={eval_met['rollout_r2']:6.3f} | "
                f"MPC={eval_met['mpc_dist']:.3f} ({eval_met['mpc_succ']:5.1f}%) | {extra} | {train_met['train_s']}s",
                flush=True,
            )

        summary = {}
        pvals_vs_bace = {}
        print(f"\n  Summary for {label} (vs Full BACE-JEPA in exp2_residual_belief.json):", flush=True)
        for k in metric_keys:
            vals = [r[k] for r in rows if r[k] is not None]
            ref_vals = [r[k] for r in ref_rows if r[k] is not None]
            m = float(np.mean(vals))
            s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary[k] = {"mean": m, "std": s}
            if len(vals) >= 2 and len(ref_vals) >= 2:
                _, p = stats.ttest_ind(vals, ref_vals, equal_var=False)
                p_val = float(p) if not math.isnan(p) else None
            else:
                p_val = None
            pvals_vs_bace[k] = p_val
            if k in ("r2_s_vis", "r2_s_occ", "r2_w_lin", "r2_w_mlp", "r2_d_lin", "rollout_r2", "mpc_dist", "mpc_succ"):
                ref_m = float(np.mean(ref_vals))
                ref_s = float(np.std(ref_vals, ddof=1))
                p_str = f"{p_val:.4g}" if p_val is not None else "N/A"
                print(
                    f"    {k:12s}: {m:7.3f} ± {s:6.3f}  (Full BACE: {ref_m:7.3f} ± {ref_s:6.3f}, Welch p={p_str})",
                    flush=True,
                )

        results["methods"][method_key] = {
            "label": label,
            "rows": rows,
            "train_per_seed": train_rows,
            "summary": summary,
            "pvals_vs_bace": pvals_vs_bace,
        }

        # Checkpoint save after each method so partial progress is preserved
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    total_s = round(time.time() - t_start, 1)
    results["total_wall_s"] = total_s
    out_path = Path(args.out_json)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {total_s}s. Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""3-seed test of 1-line Residual Belief BACE-JEPA (b_t = [y_t, m_t]) on Exp 2 (32x32 RGB Visual Pillar POMDP)."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_visual_pomdp_3seed as e2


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


# Patch BeliefGRU cleanly
e2.BeliefGRU = ResidualBeliefGRU


def main():
    print(f"=== Exp 2 Residual-Belief BACE-JEPA (3 Seeds, 2200 steps, {e2.DEVICE}) ===", flush=True)
    base_path = Path("/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2_visual_pomdp.json")
    base = json.load(open(base_path))

    cfg = e2.VisualPOMDPConfig()
    arena = e2.VisualHiddenPhysicsArena(cfg, device=e2.DEVICE)
    e2.set_seed(2026)
    tr_data = e2.collect_eval_dataset(arena, n_eps=768)
    te_data = e2.collect_eval_dataset(arena, n_eps=512)
    vis_ep_indices = e2.select_pillar_crossing_episodes(te_data, cfg.pillar_half_w, n_select=3)

    rows = []
    ep_preds_s0 = None
    for seed in [0, 1, 2]:
        enc, bel, prd, train_met = e2.train_visual_model(
            "bace_jepa", arena, steps=2200, batch_size=64, n_neg=31, lr=2e-3, seed=seed,
        )
        ep_idx_arg = vis_ep_indices if seed == 0 else None
        eval_met, ep_preds = e2.evaluate_visual_model(
            "bace_jepa", enc, bel, prd, arena, tr_data, te_data, eval_seed=777 + seed, return_episode_preds=ep_idx_arg,
        )
        if ep_preds is not None:
            ep_preds_s0 = ep_preds.astype(np.float32)
        eval_met["seed"] = seed
        eval_met["train_s"] = train_met["train_s"]
        rows.append(eval_met)
        print(
            f"  Seed {seed} | vis={eval_met['r2_s_vis']:6.3f} | occ={eval_met['r2_s_occ']:6.3f} | "
            f"w={eval_met['r2_w_lin']:5.2f}/{eval_met['r2_w_mlp']:5.2f} | "
            f"u={eval_met['r2_u_lin']:5.2f}/{eval_met['r2_u_mlp']:5.2f} | "
            f"d={eval_met['r2_d_lin']:6.3f} | a={eval_met['r2_a_lin']:5.2f} | "
            f"jac={eval_met['jac_ratio']:6.2f} | 4st={eval_met['rollout_r2']:6.3f} | "
            f"MPC={eval_met['mpc_dist']:.3f} ({eval_met['mpc_succ']:5.1f}%) | {train_met['train_s']}s",
            flush=True,
        )

    keys = ["r2_s_vis", "r2_s_occ", "r2_w_lin", "r2_w_mlp", "r2_u_lin", "r2_u_mlp", "r2_d_lin", "r2_a_lin", "jac_ratio", "rollout_r2", "mpc_dist", "mpc_succ"]
    summary = {}
    pvals_vs_mem = {}
    print("\n=== SUMMARY (Residual-Belief BACE-JEPA, 3 seeds, 2200 steps) ===", flush=True)
    for k in keys:
        vals = [r[k] for r in rows]
        m, s = float(np.mean(vals)), float(np.std(vals, ddof=1))
        summary[k] = {"mean": m, "std": s}
        mem_vals = [base["methods"]["memless_ace"]["per_seed"][str(sd)][k] for sd in [0, 1, 2]]
        if None not in mem_vals:
            _, p_mem = stats.ttest_ind(vals, mem_vals, equal_var=False)
            pvals_vs_mem[k] = float(p_mem)
            print(f"  {k:12s}: {m:7.3f} ± {s:6.3f}  (vs Memless-ACE: {np.mean(mem_vals):7.3f} ± {np.std(mem_vals, ddof=1):6.3f}, p={p_mem:.4g})", flush=True)
        else:
            print(f"  {k:12s}: {m:7.3f} ± {s:6.3f}", flush=True)

    out_path = Path("/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2_residual_belief.json")
    with open(out_path, "w") as f:
        json.dump({"rows": rows, "summary": summary, "pvals_vs_memless": pvals_vs_mem}, f, indent=2)
    if ep_preds_s0 is not None:
        np.save(Path("/Users/michiel/Developer/play/jepa/bace-jepa/results/exp2_res_bace_ep_preds.npy"), ep_preds_s0)
    print("Saved to", out_path, flush=True)


if __name__ == "__main__":
    main()

"""3-seed test of Residual Belief BACE-JEPA (b_t = [y_t, GRU(y_{<=t}, a_{<t})]) on Real-World DROID."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp4_droid_temporal_3seed as e4
from bace_jepa import bace_jepa_loss


class ResidualBeliefGRU(nn.Module):
    """b_t = [y_t, m_t] where m_t = GRU(y_{0:t}, a_{0:t-1}) in R^{d_b - d_y}."""
    def __init__(self, d_y: int, act_dim: int, d_b: int):
        super().__init__()
        self.d_y = d_y
        self.d_m = d_b - d_y
        self.act_dim = act_dim
        self.gru = nn.GRU(d_y + act_dim, self.d_m, batch_first=True)

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_hist.shape
        zero_a = torch.zeros(B, 1, self.act_dim, device=y_hist.device, dtype=y_hist.dtype)
        a_in = torch.cat([zero_a, a_hist], dim=1) if L > 1 else zero_a
        out, _ = self.gru(torch.cat([y_hist, a_in], dim=-1))
        return torch.cat([y_hist[:, -1], out[:, -1]], dim=-1)


# Patch DROIDTemporalModel to use ResidualBeliefGRU for bace_jepa
orig_init = e4.DROIDTemporalModel.__init__


def res_init(self, family: str, act_dim: int, d_y: int = 32, d_b: int = 64, n_neg: int = 63):
    orig_init(self, family, act_dim, d_y=d_y, d_b=d_b, n_neg=n_neg)
    if family == "bace_jepa":
        self.belief_enc = ResidualBeliefGRU(d_y, act_dim, d_b)


e4.DROIDTemporalModel.__init__ = res_init


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _, ep_list = e4.load_real_droid_episodes(max_episodes=100, stride=5, img_size=112)
    tr_eps, te_eps = [], []
    for e in ep_list:
        T = len(e["obs"])
        if T < 12:
            continue
        cut = max(8, int(0.75 * T))
        if T - cut < 4:
            continue
        tr_eps.append({"ep_id": e["ep_id"], "obs": e["obs"][:cut], "state": e["state"][:cut], "action": e["action"][:cut]})
        te_eps.append({"ep_id": e["ep_id"], "obs": e["obs"][cut:], "state": e["state"][cut:], "action": e["action"][cut:]})

    act_cat = np.concatenate([e["action"] for e in tr_eps], axis=0)
    act_mean, act_std = act_cat.mean(0), act_cat.std(0) + 1e-5
    tr_acts = [((e["action"] - act_mean) / act_std).clip(-3.0, 3.0).astype(np.float32) for e in tr_eps]
    te_acts = [((e["action"] - act_mean) / act_std).clip(-3.0, 3.0).astype(np.float32) for e in te_eps]
    tr_states = [e["state"] for e in tr_eps]
    te_states = [e["state"] for e in te_eps]
    act_dim = int(act_cat.shape[-1])

    extractor = e4.FrozenDINOv2Extractor(device)
    tr_toks = e4.extract_episode_tokens(extractor, tr_eps, device)
    te_toks = e4.extract_episode_tokens(extractor, te_eps, device)
    black_tok = extractor(torch.zeros(1, 3, 112, 112, dtype=torch.uint8, device=device)).half().cpu()
    del extractor
    if device.type == "mps":
        torch.mps.empty_cache()

    L, H, epochs, bs = 6, 3, 35, 128
    tok_flat, act_flat, win_tok_idx, win_act_idx = e4.build_gpu_window_cache(tr_toks, tr_acts, L + H, device)

    out = {"4a_clean": [], "4b_occluded": []}
    for reg, occ in [("4a_clean", False), ("4b_occluded", True)]:
        print(f"\n=== Residual-Belief BACE-JEPA ({reg}) ===", flush=True)
        for seed in [0, 1, 2]:
            model, t_sec = e4.train_one_model(
                "bace_jepa", seed, tok_flat, act_flat, win_tok_idx, win_act_idx,
                black_tok, act_dim, device, L=L, H=H, epochs=epochs, bs=bs, train_occlusion=occ,
            )
            if not occ:
                pr = e4.eval_clean_probes(model, tr_toks, tr_acts, tr_states, te_toks, te_acts, te_states, device, L=L)
                cf = e4.eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H)
                row = {"seed": seed, **pr, "cf_rank1": cf, "train_sec": round(t_sec, 1)}
            else:
                pr = e4.eval_occluded_probes(model, tr_toks, tr_acts, tr_states, te_toks, te_acts, te_states, black_tok, device, L=L)
                cf_occ = e4.eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H, black_tok=black_tok, occ_len=2)
                cf_occ3 = e4.eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H, black_tok=black_tok, occ_len=3)
                cf_vis = e4.eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H)
                row = {"seed": seed, **pr, "occ_cf_rank1": cf_occ, "occ3_cf_rank1": cf_occ3, "vis_cf_rank1": cf_vis, "train_sec": round(t_sec, 1)}
            out[reg].append(row)
            print(f"  seed={seed}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items() if k not in ("seed", "train_sec")), flush=True)

        print(f"--- SUMMARY {reg} ---", flush=True)
        for k in out[reg][0]:
            if k in ("seed", "train_sec"):
                continue
            vals = [r[k] for r in out[reg]]
            print(f"  {k:18s}: {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}", flush=True)

    p_out = Path("/Users/michiel/Developer/play/jepa/bace-jepa/results/exp4_residual_belief_droid.json")
    with open(p_out, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved to", p_out, flush=True)


if __name__ == "__main__":
    main()

"""Fast 3-seed verification of 1-line ACE+BACE (t_anchor in {0, L-1}) on Real-World DROID."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp4_droid_temporal_3seed as e4
from bace_jepa import bace_jepa_loss

orig_compute = e4.DROIDTemporalModel.compute_loss


def hybrid_compute(self, tok_seq: torch.Tensor, a_seq: torch.Tensor, t_anchor: int) -> torch.Tensor:
    if self.family == "bace_jepa":
        lb, _ = bace_jepa_loss(
            self.obs_enc, self.belief_enc, self.dyn_pred, self.obs_readout,
            tok_seq, a_seq, t_anchor=t_anchor, n_neg=self.n_neg,
        )
        l0, _ = bace_jepa_loss(
            self.obs_enc, self.belief_enc, self.dyn_pred, self.obs_readout,
            tok_seq[:, t_anchor:], a_seq[:, t_anchor:], t_anchor=0, n_neg=self.n_neg,
        )
        return 0.5 * (lb + l0)
    return orig_compute(self, tok_seq, a_seq, t_anchor)


e4.DROIDTemporalModel.compute_loss = hybrid_compute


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
        print(f"\n=== ACE+BACE Hybrid ({reg}) ===", flush=True)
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
            print(f"  {k:16s}: {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}", flush=True)

    p_out = Path("/Users/michiel/Developer/play/jepa/bace-jepa/results/exp4_ace_bace_hybrid.json")
    with open(p_out, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved to", p_out, flush=True)


if __name__ == "__main__":
    main()

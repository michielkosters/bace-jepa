"""
bace-jepa/experiments/exp4_droid_temporal_3seed.py
==================================================
Experiment 4: 3-Seed Official Real-World DROID (lerobot/droid_100, 98 Cluttered Labs/Kitchens)
with Frozen DINOv2-Small ViT (112x112, 8x8=64 patches, D_y=32, D_b=64):
  - Regime 4A: Clean Real-World DROID (Zero Synthetic Overlays — Natural Arm Self-Occlusion & Temporal Dynamics)
  - Regime 4B: Occluded Real-World DROID (Realistic 3-Frame Temporary Visual Blackout at Evaluation Anchor t)

100% Matched Architecture (Frozen DINOv2-Small + 6-Query PatchAttentionReadout + BeliefGRU + MLPPred),
Matched 75%/25% Camera-Consistent Temporal Split per Episode, 3 Seeds ([0, 1, 2]):
  1. DINO-RNN-LeWM (SIGReg)
  2. DINO-Naive-Rec-ACE (b_t -> b_{t+k}, suffers Action-Leakage)
  3. DINO-Memless-ACE (exact ACE-JEPA, memoryless)
  4. DINO-BACE-JEPA (Ours, b_t -> y_{t+k})

Saves:
  - /Users/michiel/Developer/play/jepa/bace-jepa/results/exp4_droid_temporal.json
  - /Users/michiel/Developer/play/jepa/bace-jepa/results/exp4_droid_hero_attns.npz
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.stats import ttest_ind

from bace_jepa import bace_jepa_loss, freeze_params, scale_hyperparams


# ---------------------------------------------------------------------------
# Frozen DINOv2-Small Feature Extractor (112x112 -> 8x8 = 64 patch tokens)
# ---------------------------------------------------------------------------
class FrozenDINOv2Extractor(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        local_repo = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
        if local_repo.exists():
            self.backbone = torch.hub.load(str(local_repo), "dinov2_vits14", source="local", verbose=False).to(device)
        else:
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = (x_u8.float() / 255.0 - self.mean) / self.std
        feats = self.backbone.forward_features(x)["x_norm_patchtokens"]
        return feats.float()


# ---------------------------------------------------------------------------
# Data Loading: Official lerobot/droid_100 (98 Cluttered Labs/Kitchens)
# ---------------------------------------------------------------------------
def load_real_droid_episodes(max_episodes: int = 100, stride: int = 5, img_size: int = 112):
    repo_id = "lerobot/droid_100"
    print(f"Loading official {repo_id} parquet + exterior camera MP4...", flush=True)
    pq_path = hf_hub_download(repo_id=repo_id, filename="data/chunk-000/file-000.parquet", repo_type="dataset")
    mp4_path = hf_hub_download(
        repo_id=repo_id,
        filename="videos/observation.images.exterior_image_1_left/chunk-000/file-000.mp4",
        repo_type="dataset",
    )

    tbl = pq.read_table(pq_path)
    ep_ids = tbl["episode_index"].to_numpy()
    frame_ids = tbl["frame_index"].to_numpy()
    states_col = tbl["observation.state"].to_pylist()
    actions_col = tbl["action"].to_pylist()
    n_total = len(ep_ids)
    print(f"  Parquet loaded: {n_total} frames across {len(np.unique(ep_ids))} episodes.", flush=True)

    cap = cv2.VideoCapture(mp4_path)
    episodes: dict[int, dict[str, list]] = {}
    row_idx = 0
    while row_idx < n_total:
        ok, bgr = cap.read()
        if not ok:
            break
        ep = int(ep_ids[row_idx])
        fi = int(frame_ids[row_idx])
        if ep < max_episodes and (fi % stride == 0):
            rgb = cv2.cvtColor(cv2.resize(bgr, (img_size, img_size)), cv2.COLOR_BGR2RGB)
            buf = episodes.setdefault(ep, {"imgs": [], "states": [], "actions": []})
            buf["imgs"].append(rgb.transpose(2, 0, 1))
            buf["states"].append(np.asarray(states_col[row_idx], dtype=np.float32).ravel())
            buf["actions"].append(np.asarray(actions_col[row_idx], dtype=np.float32).ravel())
        row_idx += 1
        if ep >= max_episodes:
            break
    cap.release()

    ep_list = []
    for ep in sorted(episodes.keys()):
        b = episodes[ep]
        if len(b["imgs"]) >= 12:
            ep_list.append({
                "ep_id": ep,
                "obs": np.stack(b["imgs"], axis=0),
                "state": np.stack(b["states"], axis=0),
                "action": np.stack(b["actions"], axis=0),
            })
    print(f"  Collected {len(ep_list)} real-world DROID episodes (frames={sum(len(e['obs']) for e in ep_list)}).", flush=True)
    return repo_id, ep_list


@torch.no_grad()
def extract_episode_tokens(
    extractor: FrozenDINOv2Extractor, ep_list: list[dict], device: torch.device, bs: int = 128
) -> list[torch.Tensor]:
    toks = []
    for e in ep_list:
        obs = e["obs"]
        outs = []
        for i in range(0, len(obs), bs):
            xb = torch.from_numpy(obs[i : i + bs]).to(device)
            outs.append(extractor(xb).half().cpu())
        toks.append(torch.cat(outs, dim=0))  # (T, 64, 384) fp16 on CPU
    return toks


# ---------------------------------------------------------------------------
# Matched Modules (PatchAttentionReadout, BeliefGRU, MLPPred)
# ---------------------------------------------------------------------------
class PatchAttentionReadout(nn.Module):
    def __init__(self, out_dim: int = 32, n_queries: int = 6, d_in: int = 384, d_h: int = 96):
        super().__init__()
        g = torch.linspace(-1.0, 1.0, 8)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("pos", torch.stack([gx, gy], dim=-1).reshape(1, 64, 2))
        self.proj = nn.Linear(d_in + 2, d_h)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_h) * 0.05)
        self.head = nn.Sequential(nn.Linear(n_queries * (d_h + 2), 128), nn.GELU(), nn.Linear(128, out_dim))
        self.scale = d_h ** -0.5

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        pos = self.pos.expand(B, -1, -1)
        h = F.gelu(self.proj(torch.cat([tokens, pos], dim=-1)))
        q = self.queries.expand(B, -1, -1)
        attn = F.softmax((q @ h.transpose(-1, -2)) * self.scale, dim=-1)
        pooled = attn @ h
        coords = attn @ pos
        return self.head(torch.cat([pooled, coords], dim=-1).flatten(1))

    @torch.no_grad()
    def get_attn_8x8(self, tokens: torch.Tensor) -> np.ndarray:
        B = tokens.shape[0]
        pos = self.pos.expand(B, -1, -1)
        h = F.gelu(self.proj(torch.cat([tokens, pos], dim=-1)))
        q = self.queries.expand(B, -1, -1)
        attn = F.softmax((q @ h.transpose(-1, -2)) * self.scale, dim=-1)
        return attn.mean(dim=1).view(B, 8, 8).cpu().numpy()


class BeliefGRU(nn.Module):
    def __init__(self, d_y: int = 32, d_a: int = 7, d_b: int = 64):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_b, batch_first=True)
        self.out_proj = nn.Linear(d_b, d_b)
        self.d_a = d_a
        self.d_b = d_b

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        """Causal belief sequence (B, L, D_b) from y_seq (B, L, D_y) and a_seq (B, L-1, A)."""
        B, L, _ = y_seq.shape
        z0 = torch.zeros(B, 1, self.d_a, device=y_seq.device, dtype=y_seq.dtype)
        a_in = torch.cat([z0, a_seq[:, : L - 1]], dim=1) if L > 1 else z0
        out, _ = self.gru(torch.cat([y_seq, a_in], dim=-1))
        return self.out_proj(out)

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(y_hist, a_hist)[:, -1]


class MLPPred(nn.Module):
    def __init__(self, d_z: int, d_a: int = 7, h: int = 192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d_z))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


def sigreg_loss(z: torch.Tensor, num_slices: int = 32) -> torch.Tensor:
    B, D = z.shape
    proj = torch.randn(D, num_slices, device=z.device)
    proj = proj / (proj.norm(dim=0, keepdim=True) + 1e-8)
    s = z @ proj
    t = torch.linspace(-2.5, 2.5, 17, device=z.device)
    phi_emp = torch.exp(1j * s.unsqueeze(-1) * t).mean(dim=0)
    phi_gauss = torch.exp(-0.5 * t ** 2)
    return ((phi_emp.real - phi_gauss) ** 2 + phi_emp.imag ** 2).mean()


# ---------------------------------------------------------------------------
# Unified Temporal Real-Robot Model (4 Families, 100% Matched Architecture)
# ---------------------------------------------------------------------------
class DROIDTemporalModel(nn.Module):
    def __init__(
        self,
        family: str,
        act_dim: int,
        d_y: int = 32,
        d_b: int = 64,
        n_neg: int = 63,
    ):
        super().__init__()
        self.family = family
        self.act_dim = act_dim
        self.d_y = d_y
        self.d_b = d_b
        self.n_neg = n_neg
        self.is_recurrent = family != "memless_ace"

        self.obs_enc = PatchAttentionReadout(out_dim=d_y, n_queries=6)
        if self.is_recurrent:
            self.belief_enc = BeliefGRU(d_y=d_y, d_a=act_dim, d_b=d_b)
            self.dyn_pred = MLPPred(d_b, d_a=act_dim, h=192)
            self.obs_readout = nn.Linear(d_b, d_y)
        else:
            self.belief_enc = None
            self.dyn_pred = MLPPred(d_y, d_a=act_dim, h=192)
            self.obs_readout = None

    def encode_episode(self, toks: torch.Tensor, acts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (rep_seq, y_seq) of shapes (T, D_rep), (T, D_y) for one episode."""
        y_seq = self.obs_enc(toks)  # (T, D_y)
        if self.is_recurrent:
            b_seq = self.belief_enc.forward_seq(y_seq.unsqueeze(0), acts[:-1].unsqueeze(0))[0]
            return b_seq, y_seq
        return y_seq, y_seq

    def encode_history(self, tok_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        """Returns representation at anchor t_anchor from tok_hist (B, L, 64, 384), a_hist (B, L-1, A)."""
        if self.is_recurrent:
            B, L, N, C = tok_hist.shape
            y_hist = self.obs_enc(tok_hist.reshape(B * L, N, C)).reshape(B, L, self.d_y)
            return self.belief_enc(y_hist, a_hist)
        return self.obs_enc(tok_hist[:, -1])

    def rollout_to_obs(self, rep_t: torch.Tensor, a_cand: torch.Tensor) -> torch.Tensor:
        """Rollout rep_t (B, D_rep) over a_cand (B, M, H, A) and return predicted y_{t+H} (B, M, D_y)."""
        B, M, H, A = a_cand.shape
        D = rep_t.shape[-1]
        z = rep_t.unsqueeze(1).expand(B, M, D)
        for k in range(H):
            z = self.dyn_pred(z.reshape(B * M, D), a_cand[:, :, k].reshape(B * M, A)).reshape(B, M, D)
        if self.is_recurrent:
            return self.obs_readout(z.reshape(B * M, D)).reshape(B, M, self.d_y)
        return z

    def compute_loss(self, tok_seq: torch.Tensor, a_seq: torch.Tensor, t_anchor: int) -> torch.Tensor:
        B, T, N, C = tok_seq.shape
        H = (T - 1) - t_anchor

        # 1. BACE-JEPA (Ours): direct call to bace_jepa_loss
        if self.family == "bace_jepa":
            loss, _ = bace_jepa_loss(
                self.obs_enc,
                self.belief_enc,
                self.dyn_pred,
                self.obs_readout,
                tok_seq,
                a_seq,
                t_anchor=t_anchor,
                n_neg=self.n_neg,
            )
            return loss

        # 2. Memless-ACE (exact ACE-JEPA from paper2, memoryless at t_anchor)
        if self.family == "memless_ace":
            tok_sub = tok_seq[:, t_anchor:]  # (B, H+1, N, C)
            a_fut = a_seq[:, t_anchor:]      # (B, H, A)
            z = self.obs_enc(tok_sub.reshape(B * (H + 1), N, C)).reshape(B, H + 1, self.d_y)
            tau, beta = scale_hyperparams(self.d_y)
            zt = z + 0.08 * torch.randn_like(z)

            zh = zt[:, 0].detach()
            lp = z.new_zeros(())
            for k in range(H):
                zh = self.dyn_pred(zh, a_fut[:, k])
                lp = lp + (zh - z[:, k + 1].detach()).pow(2).sum(-1).mean() / H

            with freeze_params(self.dyn_pred):
                offset = torch.randint(1, B, (B, self.n_neg), device=a_seq.device)
                neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
                a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)
                zr = zt[:, 0].unsqueeze(1).expand(B, 1 + self.n_neg, self.d_y)
                lcf = z.new_zeros(())
                lanc = z.new_zeros(())
                tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
                for k in range(H):
                    zr = self.dyn_pred(
                        zr.reshape(B * (1 + self.n_neg), self.d_y),
                        a_all[:, :, k].reshape(B * (1 + self.n_neg), self.act_dim),
                    ).reshape(B, 1 + self.n_neg, self.d_y)
                    err = -(zr - zt[:, k + 1 : k + 2]).pow(2).sum(-1) / tau
                    lcf = lcf + F.cross_entropy(err, tgt) / H
                    lanc = lanc + (zr[:, 0] - z[:, k + 1]).pow(2).sum(-1).mean() / H

            g = torch.sigmoid(20.0 * (0.90 - lcf.detach() / math.log(1 + self.n_neg)))
            return lp + lcf + (0.05 * g) * lanc + (beta * g) * z[:, 0].pow(2).sum(-1).mean()

        # 3. RNN-LeWM (SIGReg in belief space)
        y_all = self.obs_enc(tok_seq.reshape(B * T, N, C)).reshape(B, T, self.d_y)
        b_seq = self.belief_enc.forward_seq(y_all, a_seq)  # (B, T, D_b)
        b_t = b_seq[:, t_anchor]
        b_fut = b_seq[:, t_anchor + 1 :]
        a_fut = a_seq[:, t_anchor:]

        # Detached auxiliary obs_readout for fair action-free CF-Rank@1 evaluation (zero grad to enc/belief/pred)
        loss_ro = (self.obs_readout(b_seq.detach()) - y_all.detach()).pow(2).sum(-1).mean()

        if self.family == "rnn_lewm":
            bh = b_t
            lp = y_all.new_zeros(())
            for k in range(H):
                bh = self.dyn_pred(bh, a_fut[:, k])
                lp = lp + (bh - b_fut[:, k]).pow(2).sum(-1).mean() / H
            return lp + 0.1 * sigreg_loss(b_t) + loss_ro

        # 4. Naive-Rec-ACE (b_t -> b_{t+k}, vulnerable to Action-Leakage!)
        assert self.family == "naive_rec_ace"
        tau_b, beta_b = scale_hyperparams(self.d_b)
        b_t_tilde = b_t + 0.08 * torch.randn_like(b_t)
        b_fut_tilde = b_fut + 0.08 * torch.randn_like(b_fut)

        bh = b_t_tilde.detach()
        lp = y_all.new_zeros(())
        for k in range(H):
            bh = self.dyn_pred(bh, a_fut[:, k])
            lp = lp + (bh - b_fut[:, k].detach()).pow(2).sum(-1).mean() / H

        with freeze_params(self.dyn_pred):
            offset = torch.randint(1, B, (B, self.n_neg), device=a_seq.device)
            neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
            a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)
            br = b_t_tilde.unsqueeze(1).expand(B, 1 + self.n_neg, self.d_b)
            lcf = y_all.new_zeros(())
            lanc = y_all.new_zeros(())
            tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
            for k in range(H):
                br = self.dyn_pred(
                    br.reshape(B * (1 + self.n_neg), self.d_b),
                    a_all[:, :, k].reshape(B * (1 + self.n_neg), self.act_dim),
                ).reshape(B, 1 + self.n_neg, self.d_b)
                err = -(br - b_fut_tilde[:, k : k + 1]).pow(2).sum(-1) / tau_b
                lcf = lcf + F.cross_entropy(err, tgt) / H
                lanc = lanc + (br[:, 0] - b_fut[:, k]).pow(2).sum(-1).mean() / H

        g = torch.sigmoid(20.0 * (0.90 - lcf.detach() / math.log(1 + self.n_neg)))
        return lp + lcf + (0.05 * g) * lanc + (beta_b * g) * b_t.pow(2).sum(-1).mean() + loss_ro


# ---------------------------------------------------------------------------
# Evaluation Helpers (Ridge R^2, Action-Leakage, Action-Free CF-Rank@1, Welch p)
# ---------------------------------------------------------------------------
def fit_ridge_r2(z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray, y_te: np.ndarray, lam: float = 1e-2) -> float:
    zm, zs = z_tr.mean(0, keepdims=True), z_tr.std(0, keepdims=True) + 1e-6
    Xtr = np.hstack([(z_tr - zm) / zs, np.ones((len(z_tr), 1), dtype=np.float32)])
    Xte = np.hstack([(z_te - zm) / zs, np.ones((len(z_te), 1), dtype=np.float32)])
    I = np.eye(Xtr.shape[1], dtype=np.float64)
    I[-1, -1] = 0.0
    W = np.linalg.solve(Xtr.T @ Xtr + lam * I, Xtr.T @ y_tr)
    pred = Xte @ W
    ss_res = np.sum((y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((y_te - y_te.mean(0, keepdims=True)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot))


@torch.no_grad()
def encode_episode_windowed(
    model: DROIDTemporalModel,
    toks_list: list[torch.Tensor],
    acts_list: list[np.ndarray],
    device: torch.device,
    L: int = 5,
    bs: int = 256,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Encodes every timestep t in each episode using matched causal history length <= L
    (exact match to training horizon L, preventing out-of-distribution 200-step GRU drift).
    """
    model.eval()
    if not model.is_recurrent:
        reps = []
        for tk in toks_list:
            outs = []
            for i in range(0, len(tk), bs):
                outs.append(model.obs_enc(tk[i : i + bs].to(device).float()).cpu().numpy())
            reps.append(np.concatenate(outs, axis=0))
        return reps, reps

    reps = []
    for tk, ac in zip(toks_list, acts_list):
        T = len(ac)
        ep_reps = np.zeros((T, model.d_b), dtype=np.float32)
        # Early steps t < L-1 use exact prefix 0..t
        for t in range(min(L - 1, T)):
            th = tk[: t + 1].unsqueeze(0).to(device).float()
            ah = torch.from_numpy(ac[:t]).unsqueeze(0).to(device).float()
            ep_reps[t] = model.encode_history(th, ah)[0].cpu().numpy()
        # Steps t >= L-1 use batched length-L windows [t-L+1 .. t]
        if T >= L:
            wins_t = [tk[t - L + 1 : t + 1] for t in range(L - 1, T)]
            wins_a = [ac[t - L + 1 : t] for t in range(L - 1, T)]
            outs = []
            for i in range(0, len(wins_t), bs):
                th = torch.stack(wins_t[i : i + bs], dim=0).to(device).float()
                ah = torch.from_numpy(np.stack(wins_a[i : i + bs], axis=0)).to(device).float()
                outs.append(model.encode_history(th, ah).cpu().numpy())
            ep_reps[L - 1 :] = np.concatenate(outs, axis=0)
        reps.append(ep_reps)
    return reps, reps


@torch.no_grad()
def eval_clean_probes(
    model: DROIDTemporalModel,
    tr_toks: list[torch.Tensor],
    tr_acts: list[np.ndarray],
    tr_states: list[np.ndarray],
    te_toks: list[torch.Tensor],
    te_acts: list[np.ndarray],
    te_states: list[np.ndarray],
    device: torch.device,
    L: int = 6,
    lam: float = 10.0,
) -> dict[str, float]:
    model.eval()
    z_tr_list, _ = encode_episode_windowed(model, tr_toks, tr_acts, device, L=L)
    z_te_list, _ = encode_episode_windowed(model, te_toks, te_acts, device, L=L)

    # Also encode action-free observation targets y_t for target Action-Leakage check
    y_tr_list = [model.obs_enc(tk.to(device).float()).cpu().numpy() for tk in tr_toks]
    y_te_list = [model.obs_enc(tk.to(device).float()).cpu().numpy() for tk in te_toks]

    z_tr = np.concatenate(z_tr_list, axis=0)
    z_te = np.concatenate(z_te_list, axis=0)
    y_tr = np.concatenate(y_tr_list, axis=0)
    y_te = np.concatenate(y_te_list, axis=0)
    s_tr = np.concatenate(tr_states, axis=0)
    s_te = np.concatenate(te_states, axis=0)

    arm_r2 = fit_ridge_r2(z_tr, s_tr[:, :-1], z_te, s_te[:, :-1], lam=lam)
    grip_r2 = fit_ridge_r2(z_tr, s_tr[:, -1:], z_te, s_te[:, -1:], lam=lam)
    full_r2 = fit_ridge_r2(z_tr, s_tr, z_te, s_te, lam=lam)
    obs_arm_r2 = fit_ridge_r2(y_tr, s_tr[:, :-1], y_te, s_te[:, :-1], lam=lam)

    # Action-Leakage R^2(a_{t-1}) on belief representation AND on prediction target
    a_tr_prev = np.concatenate([ac[:-1] for ac in tr_acts], axis=0)
    a_te_prev = np.concatenate([ac[:-1] for ac in te_acts], axis=0)
    belief_act_leak_r2 = fit_ridge_r2(
        np.concatenate([r[1:] for r in z_tr_list], axis=0), a_tr_prev,
        np.concatenate([r[1:] for r in z_te_list], axis=0), a_te_prev, lam=lam,
    )
    # Prediction target is y_t for BACE-JEPA & Memless-ACE, and b_t for RNN-LeWM & Naive-Rec-ACE
    if model.family in ("bace_jepa", "memless_ace"):
        target_act_leak_r2 = fit_ridge_r2(
            np.concatenate([y[1:] for y in y_tr_list], axis=0), a_tr_prev,
            np.concatenate([y[1:] for y in y_te_list], axis=0), a_te_prev, lam=lam,
        )
    else:
        target_act_leak_r2 = belief_act_leak_r2

    return {
        "arm_r2": arm_r2,
        "grip_r2": grip_r2,
        "full_r2": full_r2,
        "obs_arm_r2": obs_arm_r2,
        "target_act_leak_r2": target_act_leak_r2,
        "belief_act_leak_r2": belief_act_leak_r2,
    }


@torch.no_grad()
def eval_occluded_probes(
    model: DROIDTemporalModel,
    tr_toks: list[torch.Tensor],
    tr_acts: list[np.ndarray],
    tr_states: list[np.ndarray],
    te_toks: list[torch.Tensor],
    te_acts: list[np.ndarray],
    te_states: list[np.ndarray],
    black_tok: torch.Tensor,
    device: torch.device,
    L: int = 6,
    occ_len: int = 2,
    lam: float = 10.0,
) -> dict[str, float]:
    """
    Fits a single unified Ridge probe on the 4B training distribution (visible + occluded windows),
    then evaluates on unseen test anchors t >= L-1 under:
      - Visible: clean frames [t-L+1 .. t]
      - Occluded (occ_len=2 and occ_len=3): temporary visual blackout covering [t-occ_len+1 .. t]
        while keeping real cluttered lab frames before and after!
    """
    model.eval()
    bt_cpu = black_tok.cpu()

    def encode_windows(toks_list, acts_list, states_list, ol: int):
        hists, a_hists, s_targets = [], [], []
        for tk, ac, st in zip(toks_list, acts_list, states_list):
            T = len(ac)
            if T < L:
                continue
            for t in range(L - 1, T):
                win = tk[t - L + 1 : t + 1].clone()
                if ol > 0:
                    win[-ol:] = bt_cpu
                hists.append(win)
                a_hists.append(ac[t - L + 1 : t])
                s_targets.append(st[t])
        zs = []
        bs = 256
        for i in range(0, len(hists), bs):
            th = torch.stack(hists[i : i + bs], dim=0).to(device).float()
            ah = torch.from_numpy(np.stack(a_hists[i : i + bs], axis=0)).to(device).float()
            zs.append(model.encode_history(th, ah).cpu().numpy())
        return np.concatenate(zs, axis=0), np.stack(s_targets, axis=0)

    z_tr_vis, s_tr = encode_windows(tr_toks, tr_acts, tr_states, 0)
    z_tr_occ, _ = encode_windows(tr_toks, tr_acts, tr_states, occ_len)
    z_tr_mix = np.concatenate([z_tr_vis, z_tr_occ], axis=0)
    s_tr_mix = np.concatenate([s_tr, s_tr], axis=0)

    z_te_vis, s_te = encode_windows(te_toks, te_acts, te_states, 0)
    z_te_occ, _ = encode_windows(te_toks, te_acts, te_states, occ_len)
    z_te_occ3, _ = encode_windows(te_toks, te_acts, te_states, 3)

    return {
        "vis_arm_r2": fit_ridge_r2(z_tr_mix, s_tr_mix[:, :-1], z_te_vis, s_te[:, :-1], lam=lam),
        "vis_full_r2": fit_ridge_r2(z_tr_mix, s_tr_mix, z_te_vis, s_te, lam=lam),
        "occ_arm_r2": fit_ridge_r2(z_tr_mix, s_tr_mix[:, :-1], z_te_occ, s_te[:, :-1], lam=lam),
        "occ_full_r2": fit_ridge_r2(z_tr_mix, s_tr_mix, z_te_occ, s_te, lam=lam),
        "occ3_arm_r2": fit_ridge_r2(z_tr_mix, s_tr_mix[:, :-1], z_te_occ3, s_te[:, :-1], lam=lam),
        "occ3_full_r2": fit_ridge_r2(z_tr_mix, s_tr_mix, z_te_occ3, s_te, lam=lam),
    }


@torch.no_grad()
def eval_cf_ranking(
    model: DROIDTemporalModel,
    te_toks: list[torch.Tensor],
    te_acts: list[np.ndarray],
    device: torch.device,
    L: int = 6,
    H: int = 3,
    black_tok: torch.Tensor | None = None,
    occ_len: int = 0,
) -> float:
    """
    1-of-32 Action-Free Counterfactual Action-Ranking Top-1 Accuracy on unseen real-world test episodes.
    Always scores predicted future observation y_hat_{t+H} against true action-free y_{t+H} = obs_enc(x_{t+H}).
    If occ_len > 0, blacks out the last `occ_len` frames of history [t-occ_len+1 .. t] while keeping
    real pre-occlusion history and real post-occlusion target x_{t+H}.
    """
    model.eval()
    hists, fut_toks, fut_acts = [], [], []
    W = L + H
    bt_cpu = black_tok.cpu() if black_tok is not None else None
    for tk, ac in zip(te_toks, te_acts):
        T = len(ac)
        if T < W:
            continue
        for t0 in range(0, T - W + 1, 2):
            win = tk[t0 : t0 + L].clone()
            if occ_len > 0 and bt_cpu is not None:
                win[-occ_len:] = bt_cpu
            hists.append(win)
            fut_toks.append(tk[t0 + W - 1])  # x_{t+H}
            fut_acts.append(ac[t0 : t0 + W - 1])  # (L+H-1, A)

    if len(hists) < 32:
        return 0.0
    n_eval = min(256, len(hists))
    T_hist = torch.stack(hists[:n_eval], dim=0).to(device).float()  # (B, L, 64, 384)
    T_fut = torch.stack(fut_toks[:n_eval], dim=0).to(device).float()  # (B, 64, 384)
    A_all = torch.from_numpy(np.stack(fut_acts[:n_eval], axis=0)).to(device).float()
    a_hist = A_all[:, : L - 1]
    a_fut = A_all[:, L - 1 :]  # (B, H, A)
    B = T_hist.shape[0]

    rep_t = model.encode_history(T_hist, a_hist)  # (B, D_rep)
    y_fut_true = model.obs_enc(T_fut)             # (B, D_y), strictly action-free

    rng = torch.Generator(device=device).manual_seed(42)
    offset = torch.randint(1, B, (B, 31), generator=rng, device=device)
    neg_idx = (torch.arange(B, device=device).unsqueeze(1) + offset) % B
    a_cand = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)  # (B, 32, H, A)

    y_pred = model.rollout_to_obs(rep_t, a_cand)  # (B, 32, D_y)
    err = (y_pred - y_fut_true.unsqueeze(1)).pow(2).sum(-1)  # (B, 32)
    return float((err.argmin(dim=-1) == 0).float().mean().item())


def welch_p(a: list[float], b: list[float]) -> float:
    res = ttest_ind(a, b, equal_var=False)
    p = float(res.pvalue)
    return 1.0 if math.isnan(p) else p


def summarize_regime(models_dict: dict, metric_keys: list[str], baseline_keys: list[str]) -> dict:
    pvals = {}
    bace_rows = models_dict["bace_jepa"]["rows"]
    for bk in baseline_keys:
        base_rows = models_dict[bk]["rows"]
        pvals[f"bace_vs_{bk}"] = {
            mk: welch_p([r[mk] for r in bace_rows], [r[mk] for r in base_rows])
            for mk in metric_keys
        }
    return pvals


# ---------------------------------------------------------------------------
# Training Loop for a Regime (4A Clean or 4B Occluded) — GPU-Resident Gather
# ---------------------------------------------------------------------------
def build_gpu_window_cache(
    tr_toks: list[torch.Tensor],
    tr_acts: list[np.ndarray],
    W: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tok_flat = torch.cat(tr_toks, dim=0).to(device)  # (N_tr, 64, 384) fp16 on MPS
    act_flat = torch.from_numpy(np.concatenate(tr_acts, axis=0)).to(device)  # (N_tr, A) fp32
    tok_indices, act_indices = [], []
    offset = 0
    for ac in tr_acts:
        T = len(ac)
        for t0 in range(T - W + 1):
            tok_indices.append(list(range(offset + t0, offset + t0 + W)))
            act_indices.append(list(range(offset + t0, offset + t0 + W - 1)))
        offset += T
    win_tok_idx = torch.tensor(tok_indices, dtype=torch.long, device=device)
    win_act_idx = torch.tensor(act_indices, dtype=torch.long, device=device)
    return tok_flat, act_flat, win_tok_idx, win_act_idx


def train_one_model(
    family: str,
    seed: int,
    tok_flat: torch.Tensor,
    act_flat: torch.Tensor,
    win_tok_idx: torch.Tensor,
    win_act_idx: torch.Tensor,
    black_tok: torch.Tensor,
    act_dim: int,
    device: torch.device,
    *,
    L: int = 6,
    H: int = 3,
    epochs: int = 35,
    bs: int = 128,
    train_occlusion: bool = False,
    p_occ: float = 0.40,
) -> tuple[DROIDTemporalModel, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_anchor = L - 1
    n_win = win_tok_idx.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    model = DROIDTemporalModel(family, act_dim=act_dim, d_y=32, d_b=64, n_neg=63).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    bt_dev = black_tok.to(device).float()  # (1, 64, 384)
    t_grid = torch.arange(L + H, device=device).unsqueeze(0)  # (1, W)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    for _ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_win, generator=gen, device=device)
        for i in range(0, n_win - bs + 1, bs):
            bi = perm[i : i + bs]
            tb = tok_flat[win_tok_idx[bi]].float()  # (bs, W, 64, 384)
            ab = act_flat[win_act_idx[bi]]          # (bs, W-1, A)

            if train_occlusion:
                # Vectorized realistic 1-3 frame temporary visual blackouts in history [1..t_anchor]
                do_occ = torch.rand(bs, generator=gen, device=device) < p_occ
                occ_len = torch.randint(1, 4, (bs,), generator=gen, device=device)
                at_anchor = torch.rand(bs, generator=gen, device=device) < 0.65
                rand_end = torch.randint(2, t_anchor + 2, (bs,), generator=gen, device=device)
                end_t = torch.where(at_anchor, torch.full_like(rand_end, t_anchor + 1), rand_end)
                start_t = torch.clamp(end_t - occ_len, min=1)
                mask = do_occ.unsqueeze(1) & (t_grid >= start_t.unsqueeze(1)) & (t_grid < end_t.unsqueeze(1))
                tb = torch.where(mask[:, :, None, None], bt_dev.unsqueeze(0), tb)

            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(tb, ab, t_anchor=t_anchor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    if device.type == "mps":
        torch.mps.synchronize()
    tsec = time.perf_counter() - t0
    return model, tsec


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== EXP 4: REAL-WORLD DROID TEMPORAL & OCCLUSION BENCHMARK (3 Seeds, {device}) ===", flush=True)

    ds_name, ep_list = load_real_droid_episodes(max_episodes=100, stride=5, img_size=112)

    # Exact 75% / 25% camera-consistent temporal split per episode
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
    state_dim = int(tr_states[0].shape[-1])
    print(f"Split: {len(tr_eps)} episodes (75%/25% temporal), act_dim={act_dim}, state_dim={state_dim}", flush=True)

    # Pre-extract frozen DINOv2-Small patch tokens (112x112 -> 8x8=64 patches)
    t0_tok = time.perf_counter()
    extractor = FrozenDINOv2Extractor(device)
    tr_toks = extract_episode_tokens(extractor, tr_eps, device)
    te_toks = extract_episode_tokens(extractor, te_eps, device)
    black_img = torch.zeros(1, 3, 112, 112, dtype=torch.uint8, device=device)
    black_tok = extractor(black_img).half().cpu()  # (1, 64, 384)
    del extractor
    if device.type == "mps":
        torch.mps.empty_cache()
    tok_sec = time.perf_counter() - t0_tok
    print(f"Pre-extracted frozen DINOv2-Small tokens in {tok_sec:.1f}s!", flush=True)

    # Select 4 diverse unseen test episodes (with len >= 9) for Hero Attention Figure .npz
    long_te = [i for i, e in enumerate(te_eps) if len(e["obs"]) >= 9]
    hero_sel = [long_te[int(round(q * (len(long_te) - 1)))] for q in [0.05, 0.35, 0.65, 0.90]]
    hero_imgs_pre, hero_imgs_vis, hero_imgs_fut = [], [], []
    hero_toks_pre, hero_toks_vis = [], []
    for ei in hero_sel:
        T = len(te_eps[ei]["obs"])
        t_mid = max(5, min(T - 2, T // 2))
        hero_imgs_pre.append(te_eps[ei]["obs"][t_mid - 3])
        hero_imgs_vis.append(te_eps[ei]["obs"][t_mid])
        hero_imgs_fut.append(te_eps[ei]["obs"][t_mid + 1])
        hero_toks_pre.append(te_toks[ei][t_mid - 3])
        hero_toks_vis.append(te_toks[ei][t_mid])
    hero_npz: dict[str, np.ndarray] = {
        "ep_ids": np.array([te_eps[ei]["ep_id"] for ei in hero_sel], dtype=np.int32),
        "vis_pre_imgs": np.stack(hero_imgs_pre, axis=0),
        "vis_imgs": np.stack(hero_imgs_vis, axis=0),
        "vis_fut_imgs": np.stack(hero_imgs_fut, axis=0),
    }
    hero_toks_pre_t = torch.stack(hero_toks_pre, dim=0).to(device).float()
    hero_toks_vis_t = torch.stack(hero_toks_vis, dim=0).to(device).float()
    hero_toks_occ_t = black_tok.expand(len(hero_sel), -1, -1).to(device).float()

    results_dir = Path("/Users/michiel/Developer/play/jepa/bace-jepa/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "exp4_droid_temporal.json"
    out_npz = results_dir / "exp4_droid_hero_attns.npz"

    L, H, epochs, bs = 6, 3, 35, 128
    seeds = [0, 1, 2]
    tok_flat, act_flat, win_tok_idx, win_act_idx = build_gpu_window_cache(tr_toks, tr_acts, L + H, device)
    print(f"Cached {win_tok_idx.shape[0]} training windows on {device}!", flush=True)
    families = [
        ("rnn_lewm", "DINO-RNN-LeWM (SIGReg)"),
        ("naive_rec_ace", "DINO-Naive-Rec-ACE"),
        ("memless_ace", "DINO-Memless-ACE"),
        ("bace_jepa", "DINO-BACE-JEPA (Ours)"),
    ]

    results = {
        "dataset": ds_name,
        "n_episodes": len(tr_eps),
        "img_size": 112,
        "stride": 5,
        "d_y": 32,
        "d_b": 64,
        "history_len": L,
        "horizon": H,
        "epochs": epochs,
        "seeds": seeds,
        "token_extract_sec": round(tok_sec, 1),
        "hero_attns_npz": str(out_npz),
        "regime_4a_clean": {"models": {}, "welch_p": {}},
        "regime_4b_occluded": {"occ_len": 2, "occ3_len": 3, "train_p_occ": 0.45, "models": {}, "welch_p": {}},
    }

    # -----------------------------------------------------------------------
    # REGIME 4A: Clean Real-World DROID (Zero Synthetic Overlays)
    # -----------------------------------------------------------------------
    print("\n================ REGIME 4A: CLEAN REAL-WORLD DROID ================", flush=True)
    keys_4a = ["arm_r2", "obs_arm_r2", "grip_r2", "full_r2", "cf_rank1", "target_act_leak_r2", "belief_act_leak_r2", "train_sec"]
    for fam, label in families:
        rows = []
        for s in seeds:
            model, tsec = train_one_model(
                fam, s, tok_flat, act_flat, win_tok_idx, win_act_idx, black_tok, act_dim, device,
                L=L, H=H, epochs=epochs, bs=bs, train_occlusion=False,
            )
            probes = eval_clean_probes(model, tr_toks, tr_acts, tr_states, te_toks, te_acts, te_states, device, L=L)
            cf_rank1 = eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H, occ_len=0)
            row = {
                "seed": s,
                "arm_r2": probes["arm_r2"],
                "obs_arm_r2": probes["obs_arm_r2"],
                "grip_r2": probes["grip_r2"],
                "full_r2": probes["full_r2"],
                "cf_rank1": cf_rank1 * 100.0,
                "target_act_leak_r2": probes["target_act_leak_r2"],
                "belief_act_leak_r2": probes["belief_act_leak_r2"],
                "train_sec": round(tsec, 1),
            }
            rows.append(row)
            if s == 0:
                model.eval()
                hero_npz[f"attn_4a_vis_{fam}"] = model.obs_enc.get_attn_8x8(hero_toks_vis_t)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
            print(
                f"[4A {label} | s={s}] Arm={row['arm_r2']:.3f} (y={row['obs_arm_r2']:.3f}) Grip={row['grip_r2']:.3f} "
                f"Full={row['full_r2']:.3f} CF@1={row['cf_rank1']:.1f}% TgtLeak={row['target_act_leak_r2']:.3f} [{tsec:.1f}s]",
                flush=True,
            )
        summary = {
            k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
            for k in keys_4a
        }
        results["regime_4a_clean"]["models"][fam] = {"label": label, "rows": rows, "summary": summary}
        out_json.write_text(json.dumps(results, indent=2))
        print(
            f"==> 4A {label}: Arm={summary['arm_r2']['mean']:.3f}±{summary['arm_r2']['std']:.3f} (y={summary['obs_arm_r2']['mean']:.3f}) | "
            f"Grip={summary['grip_r2']['mean']:.3f}±{summary['grip_r2']['std']:.3f} | "
            f"Full={summary['full_r2']['mean']:.3f}±{summary['full_r2']['std']:.3f} | "
            f"CF@1={summary['cf_rank1']['mean']:.1f}±{summary['cf_rank1']['std']:.1f}% | "
            f"TgtLeak={summary['target_act_leak_r2']['mean']:.3f}±{summary['target_act_leak_r2']['std']:.3f}\n",
            flush=True,
        )

    results["regime_4a_clean"]["welch_p"] = summarize_regime(
        results["regime_4a_clean"]["models"],
        ["arm_r2", "obs_arm_r2", "grip_r2", "full_r2", "cf_rank1", "target_act_leak_r2"],
        ["rnn_lewm", "naive_rec_ace", "memless_ace"],
    )
    out_json.write_text(json.dumps(results, indent=2))

    # -----------------------------------------------------------------------
    # REGIME 4B: Occluded Real-World DROID (Temporary Visual Blackout)
    # -----------------------------------------------------------------------
    print("\n================ REGIME 4B: OCCLUDED REAL-WORLD DROID ================", flush=True)
    keys_4b = [
        "occ_arm_r2", "occ_full_r2", "occ3_arm_r2", "occ3_full_r2",
        "vis_arm_r2", "vis_full_r2", "occ_cf_rank1", "occ3_cf_rank1", "vis_cf_rank1", "train_sec",
    ]
    for fam, label in families:
        rows = []
        for s in seeds:
            model, tsec = train_one_model(
                fam, s, tok_flat, act_flat, win_tok_idx, win_act_idx, black_tok, act_dim, device,
                L=L, H=H, epochs=epochs, bs=bs, train_occlusion=True, p_occ=0.45,
            )
            probes = eval_occluded_probes(
                model, tr_toks, tr_acts, tr_states, te_toks, te_acts, te_states,
                black_tok, device, L=L, occ_len=2,
            )
            occ_cf = eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H, black_tok=black_tok, occ_len=2)
            occ3_cf = eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H, black_tok=black_tok, occ_len=3)
            vis_cf = eval_cf_ranking(model, te_toks, te_acts, device, L=L, H=H, black_tok=None, occ_len=0)
            row = {
                "seed": s,
                "occ_arm_r2": probes["occ_arm_r2"],
                "occ_full_r2": probes["occ_full_r2"],
                "occ3_arm_r2": probes["occ3_arm_r2"],
                "occ3_full_r2": probes["occ3_full_r2"],
                "vis_arm_r2": probes["vis_arm_r2"],
                "vis_full_r2": probes["vis_full_r2"],
                "occ_cf_rank1": occ_cf * 100.0,
                "occ3_cf_rank1": occ3_cf * 100.0,
                "vis_cf_rank1": vis_cf * 100.0,
                "train_sec": round(tsec, 1),
            }
            rows.append(row)
            if s == 0:
                model.eval()
                hero_npz[f"attn_4b_pre_{fam}"] = model.obs_enc.get_attn_8x8(hero_toks_pre_t)
                hero_npz[f"attn_4b_vis_{fam}"] = model.obs_enc.get_attn_8x8(hero_toks_vis_t)
                hero_npz[f"attn_4b_occ_{fam}"] = model.obs_enc.get_attn_8x8(hero_toks_occ_t)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
            print(
                f"[4B {label} | s={s}] Occ2Arm={row['occ_arm_r2']:.3f} Occ2Full={row['occ_full_r2']:.3f} "
                f"(Occ3Arm={row['occ3_arm_r2']:.3f} Occ3Full={row['occ3_full_r2']:.3f}) "
                f"VisArm={row['vis_arm_r2']:.3f} OccCF@1={row['occ_cf_rank1']:.1f}% VisCF@1={row['vis_cf_rank1']:.1f}% [{tsec:.1f}s]",
                flush=True,
            )
        summary = {
            k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
            for k in keys_4b
        }
        results["regime_4b_occluded"]["models"][fam] = {"label": label, "rows": rows, "summary": summary}
        out_json.write_text(json.dumps(results, indent=2))
        print(
            f"==> 4B {label}: Occ2Arm={summary['occ_arm_r2']['mean']:.3f}±{summary['occ_arm_r2']['std']:.3f} | "
            f"Occ2Full={summary['occ_full_r2']['mean']:.3f}±{summary['occ_full_r2']['std']:.3f} | "
            f"VisArm={summary['vis_arm_r2']['mean']:.3f}±{summary['vis_arm_r2']['std']:.3f} | "
            f"OccCF@1={summary['occ_cf_rank1']['mean']:.1f}±{summary['occ_cf_rank1']['std']:.1f}% | "
            f"VisCF@1={summary['vis_cf_rank1']['mean']:.1f}±{summary['vis_cf_rank1']['std']:.1f}%\n",
            flush=True,
        )

    results["regime_4b_occluded"]["welch_p"] = summarize_regime(
        results["regime_4b_occluded"]["models"],
        ["occ_arm_r2", "occ_full_r2", "occ3_arm_r2", "occ3_full_r2", "vis_arm_r2", "occ_cf_rank1", "vis_cf_rank1"],
        ["rnn_lewm", "naive_rec_ace", "memless_ace"],
    )
    out_json.write_text(json.dumps(results, indent=2))
    np.savez_compressed(out_npz, **hero_npz)
    print(f"Saved results -> {out_json}", flush=True)
    print(f"Saved hero attention heatmaps -> {out_npz}", flush=True)
    print("EXP 4 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()

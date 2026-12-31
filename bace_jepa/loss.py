"""
BACE-JEPA: Belief Action-Counterfactual Energy JEPA (Compact Drop-In Objective)
===============================================================================
Resolves the History-Leakage Dilemma in Partially Observable World Models (POMDPs).
One action-free observation encoder E_theta, one causal belief aggregator M_psi,
one belief-space world model P_phi = (F_phi, R_phi), and two loss terms.
Zero pixel decoders, zero system-ID labels, zero auxiliary inverse heads, zero EMA.
"""
from __future__ import annotations

import contextlib
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@contextlib.contextmanager
def freeze_params(*modules: nn.Module | Callable):
    """Temporarily disables parameter gradients while keeping input gradients intact.

    Preserves the prior ``requires_grad`` state of any already-frozen sub-modules, and safely
    ignores plain Python callables (e.g., zero-parameter slice readouts ``lambda b: b[..., :d_y]``).
    Note: mutates ``requires_grad_`` in-place (avoid BatchNorm in ``.train()`` mode
    inside frozen modules).
    """
    mods = [m for m in modules if isinstance(m, nn.Module)]
    prev = [[p.requires_grad for p in m.parameters()] for m in mods]
    try:
        for m in mods:
            for p in m.parameters():
                p.requires_grad_(False)
        yield
    finally:
        for m, reqs in zip(mods, prev):
            for p, req in zip(m.parameters(), reqs):
                p.requires_grad_(req)


def scale_hyperparams(
    d_y: int, base_d: int = 32, base_tau: float = 0.15, base_beta: float = 0.008
) -> tuple[float, float]:
    """Scale-invariant ``(tau / D_y, beta * D_y)`` scaling law for observation latent dim ``D_y``."""
    if d_y <= 0:
        raise ValueError(f"d_y must be positive, got {d_y}")
    ratio = float(d_y) / float(base_d)
    return base_tau * ratio, base_beta / ratio


def bace_jepa_loss(
    obs_enc: Callable[[torch.Tensor], torch.Tensor],
    belief_enc: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    dyn_pred: nn.Module,
    obs_readout: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    x_seq: torch.Tensor,
    a_seq: torch.Tensor,
    t_anchor: int,
    *,
    n_neg: int = 63,
    tau: float | None = None,
    sigma_y: float = 0.08,
    sigma_b: float = 0.08,
    beta_y: float | None = None,
    beta_b: float | None = None,
    lam_anc: float = 0.05,
    gate_slope: float = 20.0,
    gate_center: float = 0.90,
    ib_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Computes the BACE-JEPA training loss (``loss_pred + loss_enc``) at anchor index ``t_anchor``.

    Given a full trajectory ``x_seq`` of shape ``(B, T, ...)`` and actions ``a_seq`` of shape
    ``(B, T - 1, A)``, let ``H = T - 1 - t_anchor >= 1`` be the future rollout horizon:

      1. Encode every frame with a **memoryless, action-free** observation encoder
         ``y_t = obs_enc(x_t)`` (making Action-Leakage into targets structurally impossible).
      2. Aggregate causal history up to ``t_anchor`` via ``b_t = belief_enc(y_{0:t}, a_{0:t-1})``.
      3. Train the unbiased belief-space world model ``(dyn_pred, obs_readout)`` on detached
         latents ``(sg(b_tilde), sg(y_{t+1:t+H}))``.
      4. Train ``(obs_enc, belief_enc)`` via Counterfactual Action-Contrastive InfoNCE routed
         through frozen ``(dyn_pred, obs_readout)`` against action-free targets ``y_tilde_{t+1:t+H}``,
         paired with a smooth scale-free self-gated positive anchor and minimal-rate Gaussian IB.

    Args:
        obs_enc: Memoryless observation encoder mapping ``(N, ...) -> (N, D_y)``.
        belief_enc: Causal belief encoder mapping ``(y_hist: (B, L, D_y), a_hist: (B, L-1, A)) -> (B, D_b)``
            where ``L = t_anchor + 1``.
        dyn_pred: Belief-space transition model mapping ``(b_t, a_t) -> b_{t+1}``.
        obs_readout: Observation readout mapping ``b_{t+k} -> y_hat_{t+k}``.
        x_seq: Observation sequence of shape ``(B, T, ...)`` with ``B >= 2, T >= 2``.
        a_seq: Action sequence of shape ``(B, T - 1, A)``.
        t_anchor: Anchor timestep ``0 <= t_anchor <= T - 2`` separating history from future rollout.
        n_neg: Number of counterfactual action sequences ``K >= 1`` sampled from other batch items.
        tau: InfoNCE temperature (defaults to scale-invariant ``0.15 * D_y / 32``).
        sigma_y: Gaussian IB noise std on observation targets ``y`` (``>= 0``).
        sigma_b: Gaussian IB noise std on belief state ``b`` (``>= 0``).
        beta_y: Minimal-rate L2 penalty on ``y`` (defaults to scale-invariant ``0.008 * 32 / D_y``).
        beta_b: Minimal-rate L2 penalty on ``b`` (defaults to ``0.5 * beta_y``).
        lam_anc: Positive predictive anchor weight (``>= 0``).
        gate_slope: Steepness of the smooth sigmoid self-gate.
        gate_center: Center of the smooth sigmoid self-gate on normalized ``L_CF / ln(1 + K)``.
        ib_scale: Optional linear warmup multiplier in ``[0, 1]`` for ``(sigma_y, sigma_b)``.

    Returns:
        total_loss: Scalar tensor (``loss_pred + loss_enc``).
        metrics: Dict of detached 0-D tensors.
    """
    if x_seq.ndim < 2:
        raise ValueError(f"x_seq must have shape (B, T, ...), got {tuple(x_seq.shape)}")
    B, T = x_seq.shape[0], x_seq.shape[1]
    if B < 2:
        raise ValueError(f"Batch size B must be >= 2 for in-batch counterfactuals, got {B}")
    if T < 2:
        raise ValueError(f"Sequence length T must be >= 2, got {T}")
    if not (0 <= t_anchor <= T - 2):
        raise ValueError(f"t_anchor must be in [0, {T - 2}], got {t_anchor}")
    if a_seq.ndim < 2 or a_seq.shape[0] != B or a_seq.shape[1] != T - 1:
        raise ValueError(f"a_seq must have shape ({B}, {T - 1}, ...), got {tuple(a_seq.shape)}")
    if n_neg < 1:
        raise ValueError(f"n_neg must be >= 1, got {n_neg}")
    if sigma_y < 0.0 or sigma_b < 0.0:
        raise ValueError(f"sigma_y and sigma_b must be >= 0, got {sigma_y}, {sigma_b}")
    if lam_anc < 0.0:
        raise ValueError(f"lam_anc must be >= 0, got {lam_anc}")
    if ib_scale < 0.0:
        raise ValueError(f"ib_scale must be >= 0, got {ib_scale}")

    H = (T - 1) - t_anchor

    # 0. Memoryless, action-free observation targets + causal belief state at t_anchor
    y_all = obs_enc(x_seq.flatten(0, 1)).reshape(B, T, -1)
    D_y = y_all.shape[-1]
    y_hist = y_all[:, : t_anchor + 1]
    a_hist = a_seq[:, :t_anchor]
    y_fut = y_all[:, t_anchor + 1 :]  # (B, H, D_y), strictly action-free
    a_fut = a_seq[:, t_anchor:]       # (B, H, A)

    b_t = belief_enc(y_hist, a_hist)  # (B, D_b)
    D_b = b_t.shape[-1]

    if tau is None or beta_y is None:
        tau_s, beta_s = scale_hyperparams(D_y)
        tau = tau_s if tau is None else tau
        beta_y = beta_s if beta_y is None else beta_y
    if beta_b is None:
        beta_b = 0.5 * beta_y
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if beta_y < 0.0 or beta_b < 0.0:
        raise ValueError(f"beta_y and beta_b must be >= 0, got {beta_y}, {beta_b}")

    sy = sigma_y * ib_scale
    sb = sigma_b * ib_scale
    y_fut_tilde = y_fut + sy * torch.randn_like(y_fut) if sy > 0.0 else y_fut
    b_tilde = b_t + sb * torch.randn_like(b_t) if sb > 0.0 else b_t

    # 1. Unbiased belief-space forward world model on detached latents
    b_hat = b_tilde.detach()
    loss_pred = y_all.new_zeros(())
    for k in range(H):
        b_hat = dyn_pred(b_hat, a_fut[:, k])
        y_hat = obs_readout(b_hat)
        loss_pred = loss_pred + (y_hat - y_fut[:, k].detach()).pow(2).sum(-1).mean() / H

    # 2. Asymmetric Belief-Observation Counterfactual InfoNCE through frozen world model
    with freeze_params(dyn_pred, obs_readout):
        offset = torch.randint(1, B, (B, n_neg), device=a_seq.device)
        neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
        a_all = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)  # (B, 1+K, H, A)
        b_r = b_tilde.unsqueeze(1).expand(B, 1 + n_neg, D_b)
        loss_cf = y_all.new_zeros(())
        loss_anc = y_all.new_zeros(())
        tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
        for k in range(H):
            b_r = dyn_pred(
                b_r.reshape(B * (1 + n_neg), D_b),
                a_all[:, :, k].reshape(B * (1 + n_neg), -1),
            ).reshape(B, 1 + n_neg, D_b)
            y_r = obs_readout(b_r.reshape(B * (1 + n_neg), D_b)).reshape(B, 1 + n_neg, D_y)
            err = -(y_r - y_fut_tilde[:, k : k + 1]).pow(2).sum(-1) / tau
            loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
            loss_anc = loss_anc + (y_r[:, 0] - y_fut[:, k]).pow(2).sum(-1).mean() / H

    # Smooth scale-free self-gating (attenuates cold-start collapse)
    g = torch.sigmoid(gate_slope * (gate_center - loss_cf.detach() / math.log(1 + n_neg)))
    rate_y = y_all.pow(2).sum(-1).mean()
    rate_b = b_t.pow(2).sum(-1).mean()
    loss_enc = loss_cf + (lam_anc * g) * loss_anc + g * (beta_y * rate_y + beta_b * rate_b)

    metrics = {
        "loss_pred": loss_pred.detach(),
        "loss_cf": loss_cf.detach(),
        "loss_anc": loss_anc.detach(),
        "rate_y": rate_y.detach(),
        "rate_b": rate_b.detach(),
        "gate": g.detach(),
    }
    return loss_pred + loss_enc, metrics

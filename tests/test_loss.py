"""Unit tests for bace_jepa.loss: zero action leakage, gradient routing, scaling, and edge cases."""
import math
import pytest
import torch
import torch.nn as nn

from bace_jepa import bace_jepa_loss, freeze_params, scale_hyperparams


class ToyResidualBeliefGRU(nn.Module):
    def __init__(self, d_y: int, d_a: int, d_b: int):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_b - d_y, batch_first=True)
        self.d_a = d_a

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_hist.shape
        zero_a = torch.zeros(B, 1, self.d_a, device=y_hist.device, dtype=y_hist.dtype)
        a_in = torch.cat([zero_a, a_hist], dim=1) if L > 1 else zero_a
        out, _ = self.gru(torch.cat([y_hist, a_in], dim=-1))
        return torch.cat([y_hist[:, -1], out[:, -1]], dim=-1)


class ToyDynPred(nn.Module):
    def __init__(self, d_b: int, d_a: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_b + d_a, 32), nn.GELU(), nn.Linear(32, d_b))

    def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return b + self.net(torch.cat([b, a], dim=-1))


def make_modules(d_in=8, d_y=6, d_b=12, d_a=2):
    obs_enc = nn.Sequential(nn.Linear(d_in, 24), nn.GELU(), nn.Linear(24, d_y))
    belief_enc = ToyResidualBeliefGRU(d_y, d_a, d_b)
    dyn_pred = ToyDynPred(d_b, d_a)
    obs_readout = nn.Linear(d_b, d_y)
    return obs_enc, belief_enc, dyn_pred, obs_readout


def test_gradient_routing_and_finite_loss():
    torch.manual_seed(0)
    obs_enc, belief_enc, dyn_pred, obs_readout = make_modules()
    x_seq = torch.randn(16, 10, 8)
    a_seq = torch.randn(16, 9, 2)

    loss, metrics = bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x_seq, a_seq, t_anchor=5, n_neg=7)
    assert torch.isfinite(loss)
    loss.backward()

    for name, mod in [
        ("obs_enc", obs_enc),
        ("belief_enc", belief_enc),
        ("dyn_pred", dyn_pred),
        ("obs_readout", obs_readout),
    ]:
        grads = [p.grad for p in mod.parameters() if p.requires_grad]
        assert any(g is not None and g.abs().sum() > 0 for g in grads), f"No grad in {name}"
        assert all(p.requires_grad for p in mod.parameters()), f"freeze_params leaked on {name}"


def test_zero_action_leakage_into_targets_through_loss():
    """Verify inside bace_jepa_loss that future targets y_{t+1:t+H} have identically zero dependence on a_seq.

    When dyn_pred ignores actions (zero action weights), the counterfactual logits inside bace_jepa_loss
    must be identically constant across all K+1 candidates -> loss_cf == ln(1 + K) and d(loss_cf)/d(a_fut) == 0.
    """
    torch.manual_seed(1)
    obs_enc, belief_enc, _, obs_readout = make_modules()

    class ActionBlindDyn(nn.Module):
        def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            return b  # completely ignores a

    x_seq = torch.randn(8, 10, 8)
    a_seq = torch.randn(8, 9, 2, requires_grad=True)
    K = 5
    loss, metrics = bace_jepa_loss(
        obs_enc, belief_enc, ActionBlindDyn(), obs_readout, x_seq, a_seq, t_anchor=5, n_neg=K, sigma_y=0.0, sigma_b=0.0
    )
    assert math.isclose(metrics["loss_cf"].item(), math.log(1 + K), rel_tol=1e-5)
    grad_a = torch.autograd.grad(loss, a_seq, allow_unused=True)[0]
    # History actions a[:, :5] feed belief_enc, so they may have nonzero grad,
    # whereas future actions a[:, 5:] must have identically zero grad when dyn_pred is action-blind.
    assert grad_a is not None
    assert torch.all(grad_a[:, 5:] == 0.0)


def test_freeze_params_restores_partial_frozen_and_on_exception():
    mod = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    for p in mod[0].parameters():
        p.requires_grad_(False)
    with freeze_params(mod):
        assert all(not p.requires_grad for p in mod.parameters())
    assert all(not p.requires_grad for p in mod[0].parameters())
    assert all(p.requires_grad for p in mod[1].parameters())

    with pytest.raises(RuntimeError):
        with freeze_params(mod):
            raise RuntimeError("boom")
    assert all(not p.requires_grad for p in mod[0].parameters())
    assert all(p.requires_grad for p in mod[1].parameters())


def test_scale_hyperparams_invariance():
    tau32, beta32 = scale_hyperparams(32)
    tau128, beta128 = scale_hyperparams(128)
    assert math.isclose(tau128 / 128, tau32 / 32)
    assert math.isclose(beta128 * 128, beta32 * 32)


def test_no_grad_eval_mode_and_non_contiguous_inputs():
    torch.manual_seed(2)
    obs_enc, belief_enc, dyn_pred, obs_readout = make_modules()
    x = torch.randn(10, 8, 8).transpose(0, 1)  # (8, 10, 8), non-contiguous
    a = torch.randn(9, 8, 2).transpose(0, 1)   # (8, 9, 2), non-contiguous
    assert not x.is_contiguous() and not a.is_contiguous()
    with torch.no_grad():
        loss, metrics = bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=4, n_neg=3)
    assert torch.isfinite(loss)
    assert "loss_cf" in metrics and "gate" in metrics


def test_edge_cases_validation():
    obs_enc, belief_enc, dyn_pred, obs_readout = make_modules()
    x = torch.randn(4, 6, 8)
    a = torch.randn(4, 5, 2)
    # t_anchor = 0 (no history actions, only y_0) and H = 1 (t_anchor = T - 2) must work cleanly
    loss0, _ = bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=0, n_neg=3)
    loss_h1, _ = bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=4, n_neg=3)
    assert torch.isfinite(loss0) and torch.isfinite(loss_h1)
    # Zero-parameter callable slice readout lambda b: b[..., :d_y] must work cleanly
    loss_slice, _ = bace_jepa_loss(obs_enc, belief_enc, dyn_pred, lambda b: b[..., :6], x, a, t_anchor=2, n_neg=3)
    assert torch.isfinite(loss_slice)
    loss_slice.backward()
    # Invalid t_anchor, batch size, n_neg, tau, beta, ib_scale
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=5, n_neg=3)
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x[:1], a[:1], t_anchor=2, n_neg=3)
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=2, n_neg=0)
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=2, n_neg=3, tau=0.0)
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=2, n_neg=3, beta_y=-1e-3)
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=2, n_neg=3, beta_b=-1e-3)
    with pytest.raises(ValueError):
        bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x, a, t_anchor=2, n_neg=3, ib_scale=-0.1)

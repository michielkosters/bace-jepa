# BACE-JEPA: Resolving the History–Leakage Dilemma in Partially Observable World Models via Asymmetric Belief–Observation Counterfactual Energy

[![Project Page](https://img.shields.io/badge/Project%20Page-Live%20Demos-00bfa5.svg)](https://michielkosters.github.io/jepa/)
[![CI](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](bace_jepa/loss.py)

<p align="center">
  <a href="https://michielkosters.github.io/jepa/drone.html">
    <img src="paper/drone_ring_hunter_30fps.gif" width="96%" alt="Blindfolded 2D Rocket Drone: Real PyTorch BACE-JEPA (40 Rings) vs SOTA RNN-LeWM (1 Ring)" />
  </a>
  <br />
  <em><b>30-FPS Flagship Demo (40 vs. 1 Rings):</b> Real PyTorch-trained <b>BACE-JEPA</b> vs. SOTA <code>RNN-LeWM</code> flying blindfolded through an opaque Dark Nebula, invisible 2D solar wind (flipped mid-flight!), and plasma storms — zero pixel decoders, zero rewards, zero ground-truth state in the controller (<a href="https://michielkosters.github.io/jepa/drone.html"><b>Play Live 60-FPS Browser Game</b></a> · <a href="paper/drone_ring_hunter_30fps.mp4">1280×720 30-FPS MP4</a>).</em>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <a href="paper/mujoco_davis_demo.mp4">
        <img src="paper/mujoco_davis_demo.gif" width="100%" alt="3D MuJoCo Swimmer + Unseen DAVIS-2017 + Invisible Torque Bias 4-Way MPC Showdown (Click for HD MP4)" />
      </a>
      <br />
      <b>3D MuJoCo + Unseen DAVIS-2017 + Invisible Torque Bias</b><br />
      <sub>4-way live closed-loop MPC & online hidden-physics ID (<a href="paper/mujoco_davis_demo.mp4">HD MP4</a>)</sub>
    </td>
    <td align="center" width="50%">
      <a href="paper/droid_blackout_demo.mp4">
        <img src="paper/droid_blackout_demo.gif" width="100%" alt="Real-World DROID 224x224 Camera-Blackout Stress Test (Click for HD MP4)" />
      </a>
      <br />
      <b>Real-World DROID (224×224) Camera-Blackout Stress Test</b><br />
      <sub>Emergent causal attention + 7-DoF belief tracking through blackouts (<a href="paper/droid_blackout_demo.mp4">HD MP4</a>)</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="paper/fig1_hero_dilemma.png" width="96%" alt="BACE-JEPA Hero Figure: Online System-ID, Action-Leakage Proof, and Real-World DROID Occlusion" />
</p>

**BACE-JEPA (Belief Action-Counterfactual Energy JEPA)** is a minimal, **compact drop-in PyTorch objective** that lifts self-supervised causal world models ([`ACE-JEPA`](https://github.com/michielkosters/ace-jepa)) from fully observable MDPs to **Partially Observable MDPs (POMDPs)**—recovering **Tier-3 hidden causal factors** (strictly invisible physics such as actuator gain, wind, or friction, plus occluded object permanence) with **zero pixel decoders, zero rewards, zero system-ID labels, zero auxiliary inverse-dynamics heads, and zero EMA**.

---

## The History–Leakage Dilemma

Extending JEPAs from single frames $o_t$ to interaction histories $(o_{0:t}, a_{0:t-1})$ breaks every major paradigm:

1. **Forward-Predictive Sequence JEPAs (`RNN-LeWM`, `V-JEPA`) suffer a *Compounded Predictability Shortcut*:** History makes slow distractors even easier to extrapolate, filling memory $b_t$ with background trajectories (`0.744` distractor $R^2$, `-0.009` state $R^2$).
2. **Observation-Reconstruction Models (`Obs-Recon RSSM`, `Pixel-Recon RSSM`) suffer *Reconstruction-Variance Bias*:** Decoding $o_t$ spends memory on high-variance distractors (`0.996` distractor $R^2$ on vectors; `0.5%` visual MPC on `32×32` RGB).
3. **Symmetric Recurrent Action-Contrast (`Naive-Rec-ACE`, $b_t \to b_{t+k}$) suffers *Catastrophic Action-Leakage*:** Because future belief target $b_{t+k}$ receives $a_{t:t+k-1}$ as input, the encoder ignores observations completely (`R^2(a_{t-1}) = 0.998–1.000`, `99.4%` obs-blind on vectors, `33,500×` lower pixel sensitivity on `32×32` RGB) while driving $\mathcal{L}_{\mathrm{CF}} \to 0$.
4. **Memoryless Causal JEPAs (`Memless-ACE`, `FrameStack-ACE`) are *Blind to Tier-3 Physics & Occlusion*:** They eliminate distractors yet collapse behind occluders (`-0.011` occluded $R^2$) and miss invisible physics (`0.227` hidden gain $R^2$).

## The Compact Drop-In Solution (`bace_jepa/loss.py`)

`BACE-JEPA` enforces a clean structural asymmetry: **memoryless, action-free observation targets** $y_{t+k} = E_\theta(o_{t+k})$, a **1-line Residual Causal Belief** $b_t = [y_t,\, M_\psi(y_{0:t}, a_{0:t-1})]$, and a **belief-space world model** $(F_\phi, R_\phi)$ trained with counterfactual action contrast against $y_{t+k}$:

```python
# BACE-JEPA core objective (see bace_jepa/loss.py for full validated drop-in)
y_all = obs_enc(x_seq.flatten(0, 1)).reshape(B, T, D_y)          # Strictly action-free targets
b_t   = belief_enc(y_all[:, :t + 1], a_seq[:, :t])               # Residual causal belief [y_t, m_t]
y_fut, a_fut = y_all[:, t + 1:], a_seq[:, t:]
y_tilde = y_fut + sigma_y * torch.randn_like(y_fut)
b_tilde = b_t   + sigma_b * torch.randn_like(b_t)

# 1. Unbiased belief-space forward world model on detached latents
b_hat, loss_pred = b_tilde.detach(), 0.0
for k in range(H):
    b_hat = dyn_pred(b_hat, a_fut[:, k])
    loss_pred += (obs_readout(b_hat) - y_fut[:, k].detach()).pow(2).sum(-1).mean() / H

# 2. Counterfactual Action-Contrastive InfoNCE against action-free targets
with freeze_params(dyn_pred, obs_readout):
    neg   = a_fut[(torch.arange(B, device=a_fut.device)[:, None] + torch.randint(1, B, (B, K), device=a_fut.device)) % B]
    a_all = torch.cat([a_fut.unsqueeze(1), neg], dim=1)
    b_r, loss_cf, loss_anc = b_tilde.unsqueeze(1).expand(B, 1 + K, D_b), 0.0, 0.0
    for k in range(H):
        b_r = dyn_pred(b_r.reshape(B * (1 + K), D_b), a_all[:, :, k].reshape(B * (1 + K), -1)).reshape(B, 1 + K, D_b)
        y_r = obs_readout(b_r)
        loss_cf  += F.cross_entropy(-(y_r - y_tilde[:, k:k + 1]).pow(2).sum(-1) / tau, tgt) / H
        loss_anc += (y_r[:, 0] - y_fut[:, k]).pow(2).sum(-1).mean() / H

g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + g * (beta_y * y_all.pow(2).sum(-1).mean() + beta_b * b_t.pow(2).sum(-1).mean())
```

### Install & Drop-In Usage

```bash
pip install git+https://github.com/michielkosters/bace-jepa.git
```

```python
from bace_jepa import bace_jepa_loss

# Automatically applies scale-invariant (tau / D_y, beta * D_y) scaling
loss, metrics = bace_jepa_loss(obs_enc, belief_enc, dyn_pred, obs_readout, x_seq, a_seq, t_anchor=16)
loss.backward()
```

### Theoretical Guarantees
- **Theorem 1 (Zero Action-Leakage, Distractor-History Cancellation, & Tier-3 Completeness):** Action-free targets make action-leakage algebraically impossible ($\partial y_{t+k}/\partial a_{t:t+k-1} \equiv 0$), acausal distractor histories cancel identically per sample, and any Tier-3 hidden physical parameter or occluded state that modulates future action outcomes is automatically extracted into $b_t$.
- **Theorem 2 (Expected Action-Jacobian Bootstrapping Condition):** Zero-mean hidden physics succeeds whenever $\mathbb{E}_u[\partial f/\partial a] \neq 0$ (e.g., zero-mean wind $R^2 = 0.983$), whereas $\mathbb{E}_u[\partial f/\partial a] = 0$ (exact sign-flip $u \in \{-1, +1\}$) pins linear encoders at the exact saddle $\ln(1+K) = 3.466$ and pushes MLPs into the $\mathbb{Z}_2$ even-parity $|s^c|$ trap ($0.674$).

---

## Headline Results (All 3-Seed Verified Raw JSONs in `results/`)

| Benchmark Regime (3 Seeds, Matched Capacity & Steps) | `RNN-LeWM` | `Naive-Rec-ACE` | `Memless-ACE` | **`BACE-JEPA` (Ours)** |
| --- | :---: | :---: | :---: | :---: |
| **1A: Hidden Gain POMDP** ($R^2(u)_{\mathrm{mlp}}$ / $R^2(d)$ / CtrlErr) | `-0.019 / 0.744 / 68.85` | `-0.006 / 0.048 / 4.43` | `0.227 / 0.151 / 1.37` | **`0.951 / -0.010 / 0.226`** |
| **1B-Clean: Zero-Mean Wind** ($R^2(w)$ / 4-Step / CtrlErr) | `-0.055 / -0.010 / 41.44` | — | `0.329 / 0.697 / 0.358` | **`0.983 / 0.991 / 0.041`** |
| **1D: Spatial Pillar Occlusion** ($R^2(s_{\mathrm{occ}})$ / $R^2(u)$ / $\mathrm{CtrlErr}_{\mathrm{occ}}^*$) | `-0.042 / -0.016 / 67.20*` | `0.578 / -0.005 / 4.95*` | `-0.011 / 0.194 / 3.54` | **`0.791 / 0.521 / 2.43`** |
| **2: `32×32` RGB Pillar POMDP** ($R^2(s_{\mathrm{occ}})$ / $R^2(w)$ / Visual MPC) | `-0.163 / 0.027 / 1.0%` | `-0.079 / -0.022 / 0.5%` | `0.355 / 0.672 / 27.1%` | **`0.598 / 0.865 / 42.2%`** |
| **3: 3D MuJoCo `Swimmer` + DAVIS-2017** (Pose / Tier-3 Bias / 3D MPC rad) | `0.155 / -0.043 / 2.467` | `0.234 / -0.004 / 1.800` | **`0.760`** `/ 0.442 / 1.441` | `0.750 / ` **`0.502 / 1.285`** |
| **4A: Real-World `DROID` Clean (`112 / 224`)** (Full 7-DoF / Tgt Leak) | `-0.048 / 0.228 (0.905)` | `-0.043 / 0.267 (0.923)` | `0.222 / ` **`0.370`** `(-0.130)` | **`0.269`** `/ 0.333 (` **`-0.138`** `)` |
| **4B: Real-World `DROID` Occluded `224×224`** (Occ Arm / Occ 7-DoF / Vis 7-DoF) | `0.035 / 0.167 / 0.233` | `0.034 / 0.167 / 0.324` | `-0.009 / -0.009 / 0.273` | **`0.114 / 0.231 / 0.361`** |
| **5A–B: Closed-Loop Policy & $H=12$** (Policy $R^2(u)$ / $H{=}12$ Rollout) | — | — | `0.183 / —` | **`0.964 / 0.990`** |

*\*Note on Regime 1D:* `67.20*` (`RNN-LeWM`) and `4.95*` (`Naive-Rec-ACE`) report overall `CtrlErr` from `exp1_lg_pomdp.json`, whereas `3.54` (`Memless-ACE`) and `2.43` (`BACE-JEPA`) report occluded-only `CtrlErr_occ` from the split evaluation in `exp1b_reviewer_baselines.json`. On Regime 2, `Pixel-Recon RSSM` achieves `0.5%` visual MPC (`exp2b_visual_rssm_and_ablations.json`).

> **Honest Trade-Offs & Scope:**
> - **MuJoCo `Swimmer-v5` + DAVIS-2017:** `BACE-JEPA` beats both recurrent baselines with $p < 10^{-3}$ on Pose and Bias and trends best on MLP Bias (`0.502` vs. `0.442`) and 3D MPC (`1.285` vs. `1.441` rad), though differences vs. 2-frame `Memless-ACE` are not individually statistically significant ($p = 0.16\text{--}0.68$) because 2-frame differences already partially expose constant torque bias.
> - **Real-World `DROID` (`lerobot/droid_100`, 98 episodes, frozen `DINOv2-Small`):** On Clean `224×224`, `Memless-ACE` retains a slight edge (`0.370` vs. `0.333` 7-DoF, `14.3%` vs. `11.5%` CF-Rank@1), whereas `BACE-JEPA` dominates under 2–3 frame blackouts (`0.231` vs. `-0.009` Occ 7-DoF, `3.3×` matched recurrent baselines on Occ 6-DoF Arm `0.114`, and `0.361` vs. `0.273` Vis 7-DoF). All DROID evaluations are offline probing and counterfactual ranking without closed-loop robot execution.
> - **Compute & Scale:** All experiments use 3 seeds on single-GPU Apple Silicon (MPS) hardware (`32×32` / `64×64` CNNs and frozen `DINOv2-Small`).

---

## Repository Structure

```text
bace-jepa/
├── bace_jepa/          # Standalone drop-in PyTorch package (loss.py)
├── examples/           # Minimal 5-second runnable Residual-Belief POMDP example
├── tests/              # Pytest unit test suite (autograd leakage, routing, scaling, edge cases)
├── paper/              # Full 13-page manuscript (main.pdf, main.tex, figures, 30-FPS HD MP4/GIFs)
├── experiments/        # Reproducible multi-seed benchmark scripts + Table-to-JSON map
└── results/            # Complete raw multi-seed JSON logs backing every table in the paper
```

## Quickstart & Reproducibility

```bash
git clone https://github.com/michielkosters/bace-jepa.git && cd bace-jepa
pip install -e ".[dev]"
pytest -v
python examples/minimal_train.py

# Reproduce full multi-seed benchmarks (requires pip install -e ".[experiments]"):
python experiments/exp1_lg_pomdp.py
python experiments/exp2_visual_pomdp_3seed.py
python experiments/exp4b_droid_224_scaling_3seed.py
```

See [experiments/README.md](experiments/README.md) for the complete Paper Table / Figure $\to$ Script $\to$ Raw JSON mapping.

## Related Work in This Series

- **Overview Hub:** [michielkosters/jepa](https://github.com/michielkosters/jepa) — Unified 3-Tier Causal World-Model Ladder & side-by-side demos.
- **Paper 1 (Fully Observable MDPs — Tier 1 + Tier 2):** [ACE-JEPA](https://github.com/michielkosters/ace-jepa) — *Resolving the Predictability–Controllability Dilemma via Action-Counterfactual Energy World Modeling*.
- **Paper 2 (Partially Observable POMDPs — Tier 1 + Tier 2 + Tier 3):** **BACE-JEPA** *(this repository)* — *Resolving the History–Leakage Dilemma via Asymmetric Belief–Observation Counterfactual Energy*.

## Citation

```bibtex
@misc{kosters2026bacejepa,
  author = {Kosters, Michiel},
  title  = {BACE-JEPA: Resolving the History--Leakage Dilemma in Partially Observable World Models via Asymmetric Belief--Observation Counterfactual Energy},
  year   = {2026},
  url    = {https://github.com/michielkosters/bace-jepa}
}
```

## AI Assistance Disclosure

This research workflow—including literature synthesis, theoretical derivation, experimental implementation, adversarial refereeing, and manuscript drafting—was conducted with the assistance of **Gemini Neon**. All empirical results were executed and verified directly on local Apple Silicon (MPS) hardware.

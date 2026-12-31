# BACE-JEPA: Resolving the History–Leakage Dilemma in Partially Observable World Models via Asymmetric Belief–Observation Counterfactual Energy

[![CI](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](bace_jepa/loss.py)

<p align="center">
  <a href="paper/bace_jepa_demo.mp4">
    <img src="paper/bace_jepa_demo.gif" width="90%" alt="Live BACE-JEPA Behind-Pillar Visual Belief Tracking Demo (Click for HD MP4)" />
  </a>
  <br />
  <em>Live 32×32 RGB visual belief tracking across an opaque occluder amid giant distractors (<a href="paper/bace_jepa_demo.mp4">click for 1280×720 HD MP4</a>).</em>
</p>

<p align="center">
  <img src="paper/fig1_hero_dilemma.png" width="96%" alt="BACE-JEPA Hero Figure: Online System-ID, Action-Leakage Proof, and Real-World DROID Occlusion" />
</p>

**BACE-JEPA (Belief Action-Counterfactual Energy JEPA)** is a minimal, **15-line drop-in objective** that lifts self-supervised causal world models (`ACE-JEPA`) from fully observable MDPs to **Partially Observable MDPs (POMDPs)**—recovering **Tier-3 hidden causal factors** (strictly invisible physics such as actuator gain, wind, or friction, plus occluded object permanence) with **zero pixel decoders, zero rewards, zero system-ID labels, zero auxiliary inverse-dynamics heads, and zero EMA**.

---

## The History–Leakage Dilemma

Extending JEPAs from single frames $o_t$ to interaction histories $(o_{0:t}, a_{0:t-1})$ breaks every major paradigm:

1. **Forward-Predictive Sequence JEPAs (`RNN-LeWM`, `V-JEPA`) suffer a *Compounded Predictability Shortcut*:** History makes slow distractors even easier to extrapolate, filling memory $b_t$ with background trajectories (`0.744` distractor $R^2$, `-0.009` state $R^2$).
2. **Observation-Reconstruction Models (`Obs-Recon RSSM`) suffer *Reconstruction-Variance Bias*:** Decoding $o_t$ spends memory on high-variance distractors (`0.996` distractor $R^2$, `-0.007` linear hidden-gain $R^2$).
3. **Symmetric Recurrent Action-Contrast (`Naive-Rec-ACE`, $b_t \to b_{t+k}$) suffers *Catastrophic Action-Leakage*:** Because future belief target $b_{t+k}$ receives $a_{t:t+k-1}$ as input, the encoder ignores observations completely (`R^2(a_{t-1}) = 0.998–1.000`, `99.4%` obs-blind on vectors, `33,500×` lower pixel sensitivity on `32×32` RGB) while driving $\mathcal{L}_{\mathrm{CF}} \to 0$.
4. **Memoryless Causal JEPAs (`Memless-ACE`, `FrameStack-ACE`) are *Blind to Tier-3 Physics & Occlusion*:** They eliminate distractors yet collapse behind occluders (`-0.011` occluded $R^2$) and miss invisible physics (`0.227` hidden gain $R^2$).

## The 15-Line Solution (`bace_jepa/loss.py`)

`BACE-JEPA` enforces a clean structural asymmetry: **memoryless, action-free observation targets** $y_{t+k} = E_\theta(o_{t+k})$, a **causal belief state** $b_t = M_\psi(y_{0:t}, a_{0:t-1})$, and a **belief-space world model** $(F_\phi, R_\phi)$ trained with counterfactual action contrast against $y_{t+k}$:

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
| **3: 3D MuJoCo `Swimmer` + DAVIS-2017** (Pose / Tier-3 Bias / 3D MPC rad) | `0.155 / -0.043 / 2.467` | `0.234 / -0.004 / 1.800` | `0.760 / 0.442 / 1.441` | **`0.750 / 0.502 / 1.285`** |
| **4A: Real-World `DROID` Clean (`112 / 224`)** (Full 7-DoF / Tgt Leak) | `-0.048 / 0.228 (0.905)` | `-0.043 / 0.267 (0.923)` | `0.222 / 0.370 (-0.130)` | **`0.269 / 0.333 (-0.138)`** |
| **4B: Real-World `DROID` Occluded `224×224`** (Occ Arm / Occ 7-DoF / Vis 7-DoF) | `0.035 / 0.167 / 0.233` | `0.034 / 0.167 / 0.324` | `-0.009 / -0.009 / 0.273` | **`0.114 / 0.231 / 0.361`** |
| **5A–B: 95% Policy-Confounded & $H=12$** (Conf. $R^2(u)$ / $H{=}12$ Rollout) | — | — | `0.183 / —` | **`0.964 / 0.990`** |

---

## Quickstart & Reproducibility

```bash
pip install -e ".[dev]"
pytest -v
python examples/minimal_train.py
```

See [experiments/README.md](experiments/README.md) for the complete Paper Table / Figure $\to$ Script $\to$ Raw JSON mapping.

## Related Work in This Series

- **Paper 1 (Fully Observable MDPs — Tier 1 + Tier 2):** [ACE-JEPA](https://github.com/michielkosters/ace-jepa) — *Resolving the Predictability–Controllability Dilemma via Action-Counterfactual Energy World Modeling* (12-line drop-in objective).
- **Paper 2 (Partially Observable POMDPs — Tier 1 + Tier 2 + Tier 3):** **BACE-JEPA** *(this repository)* — *Resolving the History–Leakage Dilemma via Asymmetric Belief–Observation Counterfactual Energy* (15-line drop-in objective).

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

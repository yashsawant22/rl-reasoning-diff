# Chapter 2 findings — Crosscoder + causal steering (model-diff)

Which features does RL up-weight, and do they *causally* control when the model reasons?
Borrowed only the trained crosscoder (`../rl-crosscoder/data/crosscoder_L12_topk64.pt`);
all activations, verification, analysis and steering were (re)done in model-diff.
Scripts: `05`–`09`. Model steered: **DPO (pre-RL)**. Layer 12 (== `layers[11]` output, verified).

## 0. The borrowed crosscoder is trained correctly (gate)
On activations model-diff collected independently (bit-identical to the training cache,
max|Δ|=0): FVE **0.867/0.867**, realized L0 **= 64** exactly, dead **5.5%**, decoder-split
std **0.001**. `results/crosscoder_verify.json`. → safe to analyze.

## 1. Correlational (Claim 2): RL's diffuse edit is reasoning-aligned
`results/crosscoder_when_to_reason.md`. Baseline reasoning-fraction 0.29.

| feature group | reasoning-fraction |
|---|---|
| RLVR1-leaning tail (40) | **0.82** (2.8×) |
| most-RL-modified decile (765) | **0.49** (1.7×) |
| least-modified decile | 0.25 |
| shared middle | 0.12 |

`corr(RLVR1-lean, reasoning) = +0.23`, `corr(|RL-modification|, reasoning) = +0.25`.
Decoder-split std ≈ 0.001 ⇒ **no discrete RL-only features; the edit is diffuse** (consistent
with Chapter 1's broadly-distributed delta). Features are interpretable: 6884 → *"How many…?
Let's think"*, 3437 → *"Let's think step by step."*, plus conditional / unit-price setups.

## 2. Causal — the decisive test

### Q1. A single top feature is NOT a sufficient switch
Clamping feature 6884 up on plain prompts (equal-norm random + shared controls, coherence
gate): reasoning-rate stays ~0 in the coherent dose range (faint 0.17 at coef 20 vs **0.00**
for both controls, right before coherence breaks). `results/steer_single_feature.json`.
→ **No single feature carries the behavior — exactly what a diffuse edit predicts.**

### Q2. The RL-up-weighted AGGREGATE is causal
Steering vector `v = Σ_j relu(rel_j−0.5)·reason_frac_j·decoder_col_j` (the reasoning features
RL up-weighted), added to the **pre-RL** model on plain prompts:

| coef | RL-reasoning aggregate | random (neg) | DPO-leaning agg | reason−plain (pos ref) |
|---|---|---|---|---|
| 0  | 0.08 | 0.08 | 0.08 | 0.08 |
| 10 | 0.33 | 0.00 | 0.08 | 0.17 |
| 15 | 0.50 | 0.00 | 0.00 | 0.58 |
| 20 | **0.83** | 0.00 | 0.00 | 0.50 |
| 25 | **0.92** | 0.00 | 0.00 | 0.42 |

- **Monotonic dose-response, stays coherent** (100% coherent ≤ coef 20).
- **Random direction flat at 0** → not "any layer-12 nudge".
- **DPO-leaning reasoning aggregate flat at 0** (and degrades coherence) → specific to the
  features **RL up-weighted**, not any reasoning-ish direction.
- Cleaner than the raw reasoning−plain diff-in-means (peaks 0.58, degrades faster).
  `cos(aggregate, reason−plain) = +0.38`.

Example (DPO model, coef 15): *"After the rain stopped, the children went outside"* →
*"to play. They each bought 2 more candies than the total number of candies they had before.
How many total candies…"* — a GSM8K-style word problem induced on a plain prompt.
`results/steer_aggregate.json`.

## Verdict
- **Claim 2 confirmed, causally.** Adding RL's up-weighted reasoning subspace to the pre-RL
  model reproduces reasoning-launch behavior; random and RL-*down*-weighted directions do not.
- **Claim 1 (discrete/low-rank) refuted at the feature level**, but the diffuseness is now a
  *result, not a caveat*: the effect is real yet distributed — no single feature suffices, the
  RL-up-weighted aggregate does. "RL edits *when* the model reasons, using a diffuse set of
  pre-existing reasoning features it turns up."

## Caveats
- Modest Mac run: 33k tokens, one layer (12), WikiText-2, 12 plain steering prompts, greedy
  gen + keyword reasoning-detector. Numbers will move at scale / with a learned classifier.
- Reasoning = GSM8K-style; content vs pure-reasoning confound remains (Chapter 1 caveat).
- Steering is a single constant vector at one layer; multi-layer / activation-clamping and a
  larger prompt set would sharpen it. BatchTopK/latent-scaling still untried.

## Reproduce
```bash
python scripts/05_collect_crosscoder_acts.py      # paired DPO+RLVR1 L12 activations
python scripts/06_crosscoder_verify.py            # training-correctness gate
python scripts/07_crosscoder_when_to_reason.py    # correlational Claim 2
python scripts/08_steer_single_feature.py         # Q1 single-feature (negative)
python scripts/09_steer_aggregate.py              # Q2 aggregate (causal, positive)
```

# model-diff — What RL post-training changes inside a reasoning model

**Project 1 of 2** in the interpretability × post-training line of work.
Primary target lab: **Goodfire** (also Thinking Machines Lab for the low-rank claim).
Companion repo: **`../env-hack-detect`** (Project 2 — build an RL environment, train a policy into reward-hacking, then *reuse this repo's interp* to detect it).

---

## Thesis (falsifiable)

> **GRPO primarily up-weights a small set of pre-existing "when-to-reason" features and is approximately low-rank in feature space — it edits *when* the model reasons, not *how* — rather than building new reasoning circuits.**

- **Positive result** confirms & unifies three threads: TML "rank-1 RL suffices", "base models know *how*, RL learns *when*" (arXiv 2510.07364), and Goodfire's model-diffing agenda — and gives a mechanistic explanation for the EMNLP paper (*adaptive LoRA rank fails under GRPO*).
- **Negative result** (GRPO builds genuinely new circuits) refutes the 1-bit intuition.
- **Publishable either way.** Target: an interpretability workshop.

---

## Plan

### 0. Warm-up — < 1 week (fast credential, do first)
- Reproduce Goodfire's **Model Diff Amplification** on OLMo-2-1B:
  `amplified = logits_tuned + α·(logits_tuned − logits_base)` → surfaces behaviors the tuning introduced.
  → `src/model_diff/amplification.py`
- Land one small **SAELens** OSS PR (github.com/decoderesearch/SAELens).

### 1. Core — 2–3 weeks, **ZERO training**
Use Ai2 **OLMo-2-1B** open checkpoints (base → SFT → DPO → RLVR) + pretrained SAEs (**Gemma Scope / Qwen-Scope**, loaded via SAELens):
1. **Activation / weight diff** — effective rank & sparsity of the base→RL delta per layer → *directly tests the low-rank prediction.* → `src/model_diff/activation_diff.py`
2. **SAE feature diff** — which features change frequency/magnitude between base and RL; assemble the "when-to-reason" feature taxonomy. → `src/model_diff/sae_feature_diff.py`
3. **Causal check** — steer/ablate the top-changed features and show you can add/remove the reasoning behavior. → `src/model_diff/causal_steer.py`

---

## Stack
`transformer_lens` · `sae_lens` · `nnsight` · `transformers` · `torch`. **1 GPU, no training run.**

## Setup
```bash
# Use Python 3.11 or 3.12 — 3.14 may not have wheels for the ML stack yet.
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/00_download_checkpoints.py   # pulls OLMo-2-1B stage checkpoints (verify exact HF ids first)
```

## Deliverable
Public repo + a well-written blog post whose headline is a **finding**, not a demo.

## References
- **Method:** SAELens (github.com/decoderesearch/SAELens) · TransformerLens · nnsight · ckkissane/crosscoder-model-diff-replication · Gemma Scope (arXiv 2408.05147) · Qwen-Scope
- **Papers:** 2510.07364 (when-not-how) · 2510.13900 (narrow finetuning leaves readable traces) · 2503.18878 (reasoning features via SAEs) · 2504.02922 (crosscoder chat-tuning)
- **Goodfire:** *Under the Hood of a Reasoning Model*, *Model Diff Amplification*, *Reasoning Theater*
- **Continuity:** this is the mechanistic explanation of the EMNLP paper — `../adaptive-lora-rank-grpo`

_Full roadmap: `~/Documents/career/project_roadmap_post_training_interp.md`_

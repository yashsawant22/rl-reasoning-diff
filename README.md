# rl-reasoning-diff

**Diffing a reasoning model across its RL step with a crosscoder — and steering the change back.**

Reinforcement learning is supposed to make language models reason. But does it install new
reasoning machinery, or just change *when* the model uses machinery it already has?

This repo diffs [OLMo-2-1B](https://huggingface.co/allenai/OLMo-2-0425-1B) across its final RL
step (`DPO → RLVR1`), reads out the model's internal features with a **crosscoder**, and finds:

> RL's change is a **faint, diffuse nudge** — no single feature moves more than ~6%, and it is
> spread across thousands of features — but the features it nudges are **overwhelmingly reasoning
> features**. Add that set back into the *pre-RL* model and it starts doing math.
>
> **RL edits _when_ the model reasons, not _how_.**

![Steering the pre-RL model induces reasoning](results/dose_response.svg)

## The result

| what we measured | value |
| --- | --- |
| Largest change RL made to any single feature | **+6.5%** (a whisper; most moved <2%) |
| Spread of the per-feature edit across 8,192 features | **0.001** (no discrete "RL feature") |
| Reasoning-selectivity of the features RL turned up, vs. 0.29 baseline | **0.82** (2.8×) |
| Reasoning induced in the **pre-RL** model by steering those features | **0.08 → 0.92** |

The single-feature and aggregate steering results are the point. **One** top feature does almost
nothing (a diffuse edit isn't stored in any one place); the **aggregate** of the reasoning features
RL up-weighted drives reasoning cleanly, while a random direction and the RL-*down*-weighted features
stay flat. Same before-RL model, same prompt, reasoning features off vs. on:

```text
prompt   After the rain stopped, the children went outside
  off    to play. They played for hours, laughing and having a great time...
  on     to play. They each bought 2 more candies than the total number of
         candies they had before. How many total candies...
```

Full write-up with feature examples and every number: **[`results/crosscoder_causal_findings.md`](results/crosscoder_causal_findings.md)**.
Visual explainers (open in a browser): [`results/chapter2_explainer.html`](results/chapter2_explainer.html) ·
[`results/chapter2_dashboard.html`](results/chapter2_dashboard.html).

## How it works

1. **Collect** token-aligned residual-stream activations of the before-RL (`DPO`) and after-RL
   (`RLVR1`) checkpoints at layer 12, over a reasoning (GSM8K) + plain (WikiText) corpus. fp32 —
   RL's *weight* change sits at the bf16 quantization floor, so we work at the activation level.
2. **Crosscoder** — a sparse autoencoder trained on *both* checkpoints jointly, with one shared
   feature dictionary but a separate decoder per model. The ratio of a feature's two decoder norms
   says how much each model relies on it → which features RL turned up or down.
3. **Verify** the crosscoder reconstructs (FVE 0.87, exact TopK L0=64) on independently-collected
   activations, then read reasoning-selectivity per feature.
4. **Steer** — add feature decoder directions into the pre-RL model's residual stream mid-generation
   and measure whether reasoning turns on. Correlation → causation.

The crosscoder itself is trained in the companion repo
[**rl-crosscoder**](https://huggingface.co/Savianto/olmo2-1b-rl-crosscoder); here it is
**downloaded from the Hub automatically** the first time you load it.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11 or 3.12
pip install -r requirements.txt && pip install -e .

python scripts/00_download_checkpoints.py              # OLMo-2-1B base/dpo/rlvr1
python scripts/05_collect_crosscoder_acts.py           # paired DPO/RLVR1 activations (L12)
python scripts/06_crosscoder_verify.py                 # crosscoder loads from HF + gate check
python scripts/07_crosscoder_when_to_reason.py         # correlational: RL moves reasoning features
python scripts/08_steer_single_feature.py              # one feature  → negative (diffuse)
python scripts/09_steer_aggregate.py                   # the aggregate → causal
```

Scripts `01`–`04` are the earlier activation/weight diff (Chapter 1) that motivated the crosscoder:
RL is a ~500× smaller weight edit than SFT+DPO, and its representational change concentrates on
reasoning (2.3×, scale-controlled). See [`results/activation_diff_findings.md`](results/activation_diff_findings.md).

Runs on a single machine, no training — CUDA or Apple-Silicon MPS. Set `CROSSCODER_CKPT` to use a
local checkpoint instead of the Hub download.

## Layout

```
src/model_diff/     reusable diffing toolkit — crosscoder, steering hooks, activation diff, corpora
scripts/00–09       the pipeline, in order (Chapter 1 diff → crosscoder → causal steering)
results/            findings write-ups, figures, and the HTML explainers
```

## Caveats

Modest single-machine run: 33k tokens, one layer, WikiText-2, greedy decoding with a keyword
reasoning-detector. "Reasoning" is GSM8K-style math, so some selectivity is topical. Steering is one
constant vector at one layer. Numbers should sharpen with scale, not reverse. The diffuseness means
there is no clean discrete "reasoning feature" — the effect is real but distributed.

## References

- Base models know *how*, RL learns *when* — [arXiv:2510.07364](https://arxiv.org/abs/2510.07364)
- Sparse crosscoders for model diffing — [arXiv:2504.02922](https://arxiv.org/abs/2504.02922)
- TopK sparse autoencoders — Gao et al., [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
- Checkpoints: Ai2 OLMo-2-1B ([base](https://huggingface.co/allenai/OLMo-2-0425-1B) ·
  [DPO](https://huggingface.co/allenai/OLMo-2-0425-1B-DPO) ·
  [RLVR1](https://huggingface.co/allenai/OLMo-2-0425-1B-RLVR1))

MIT licensed. Companion training repo: **rl-crosscoder**.

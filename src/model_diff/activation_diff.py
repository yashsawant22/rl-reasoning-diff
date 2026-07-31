"""Per-layer activation diff between base and RL checkpoints.

Core test of the thesis: is the base->RL change LOW-RANK and SPARSE?

For a set of probe prompts, cache the residual-stream activations of both models at
each layer, stack the per-token deltas into a matrix D (n_tokens x d_model), and
report:
  * effective_rank(D)   — participation-ratio of singular values (low => low-rank change)
  * sparsity(D)         — fraction of near-zero entries / kurtosis of the delta
per layer. A low effective rank that concentrates in a few late layers is the
signature predicted by the "rank-1 RL / when-not-how" story.

Implementation notes:
  * TransformerLens (HookedTransformer.from_pretrained) is the easiest way to grab
    named residual-stream hooks ("blocks.{i}.hook_resid_post"). Confirm OLMo-2 is
    supported by your TL version; if not, fall back to raw transformers forward hooks.
"""
from __future__ import annotations

import numpy as np
import torch


def effective_rank(delta: torch.Tensor, eps: float = 1e-12) -> float:
    """Participation ratio of singular values: (sum s)^2 / sum(s^2). Low => low-rank."""
    s = torch.linalg.svdvals(delta.float())
    s = s / (s.sum() + eps)
    return float(1.0 / (s.pow(2).sum() + eps))


def sparsity(delta: torch.Tensor, thresh: float = 1e-3) -> float:
    """Fraction of entries below `thresh` in magnitude (relative to per-row scale)."""
    scale = delta.abs().mean(dim=-1, keepdim=True) + 1e-9
    return float((delta.abs() / scale < thresh).float().mean())


def collect_resid(model, tok, prompts, layers, device) -> dict[int, torch.Tensor]:
    """Return {layer -> (n_tokens, d_model)} residual-stream activations.

    TODO(you): implement with TransformerLens run_with_cache OR transformers forward
    hooks. Keep the SAME tokenization/positions for base and RL so deltas align.
    """
    raise NotImplementedError("wire up TransformerLens run_with_cache or forward hooks")


def diff_report(base_acts, rl_acts) -> dict[int, dict[str, float]]:
    """Per-layer {effective_rank, sparsity} of the base->RL delta."""
    out = {}
    for layer in base_acts:
        d = rl_acts[layer] - base_acts[layer]
        out[layer] = {"effective_rank": effective_rank(d), "sparsity": sparsity(d)}
    return out


if __name__ == "__main__":
    # Smoke test of the metrics on a synthetic low-rank delta.
    torch.manual_seed(0)
    rank1 = torch.randn(200, 1) @ torch.randn(1, 512)   # exactly rank 1
    fullr = torch.randn(200, 512)
    print("rank-1  delta -> effective_rank:", round(effective_rank(rank1), 2))
    print("full-rk delta -> effective_rank:", round(effective_rank(fullr), 2))

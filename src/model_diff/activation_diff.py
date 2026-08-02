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


@torch.no_grad()
def collect_resid(model, tok, prompts, layers, device) -> dict[int, torch.Tensor]:
    """Return {layer -> (n_tokens, d_model)} residual-stream activations.

    Uses HF `output_hidden_states=True`: a single forward pass yields the residual
    stream at every layer boundary. `hidden_states[k]` is the stream AFTER k transformer
    blocks (`hidden_states[0]` == token embeddings). We keep the indices in `layers`.

    Prompts are run ONE AT A TIME (no padding) so every row is a real token, and the
    tokenization is identical across checkpoints — a hard requirement for the delta
    `rl_acts[L] - base_acts[L]` to line up token-for-token. Activations are moved to CPU
    in fp32 so we can free the model and still diff.
    """
    per_layer: dict[int, list[torch.Tensor]] = {int(L): [] for L in layers}
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        hs = model(ids, output_hidden_states=True).hidden_states  # tuple, len n_layers+1
        for L in layers:
            per_layer[int(L)].append(hs[L][0].float().cpu())      # (seq, d_model)
    return {L: torch.cat(chunks, dim=0) for L, chunks in per_layer.items()}


def diff_report(base_acts, rl_acts) -> dict[int, dict[str, float]]:
    """Per-layer {effective_rank, sparsity} of the base->RL delta."""
    out = {}
    for layer in base_acts:
        d = rl_acts[layer] - base_acts[layer]
        out[layer] = {"effective_rank": effective_rank(d), "sparsity": sparsity(d)}
    return out


@torch.no_grad()
def weight_delta_report(sd_a, sd_b, svd_max_dim: int = 50000) -> dict[str, dict]:
    """Per-2D-matrix rank/sparsity of the WEIGHT delta W_b - W_a.

    This is the DIRECT test of the low-rank claim: unlike the activation diff it is not
    token-limited — a matrix's effective rank is bounded only by min(its dims). "Low-rank
    RL" predicts effective_rank << max_rank on the learned projection matrices.

    Only 2D tensors are considered (rank is meaningless for 1D LayerNorm/bias). Both
    tensors are cast to fp32 first (checkpoints differ in dtype: base is fp32, the tuned
    stages are half). Huge matrices (embeddings/lm_head, max dim > `svd_max_dim`) skip the
    SVD — it is expensive there — but still report sparsity + relative norm.
    """
    out: dict[str, dict] = {}
    for name, wa in sd_a.items():
        wb = sd_b.get(name)
        if wb is None or wa.ndim != 2:
            continue
        d = wb.float() - wa.float()
        rec = {
            "shape": tuple(d.shape),
            "max_rank": min(d.shape),
            "sparsity": sparsity(d),
            "rel_norm": float(d.norm() / (wa.float().norm() + 1e-9)),
            "effective_rank": None,
        }
        if max(d.shape) <= svd_max_dim:
            rec["effective_rank"] = effective_rank(d)
        out[name] = rec
    return out


if __name__ == "__main__":
    # Smoke test of the metrics on a synthetic low-rank delta.
    torch.manual_seed(0)
    rank1 = torch.randn(200, 1) @ torch.randn(1, 512)   # exactly rank 1
    fullr = torch.randn(200, 512)
    print("rank-1  delta -> effective_rank:", round(effective_rank(rank1), 2))
    print("full-rk delta -> effective_rank:", round(effective_rank(fullr), 2))

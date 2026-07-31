"""SAE feature diff: which features change between base and RL checkpoints.

Run a pretrained SAE (Gemma Scope / Qwen-Scope, loaded via SAELens) on the residual
stream of BOTH checkpoints over the same prompts, then compare per-feature activation
frequency and mean magnitude. Features that jump in the RL model are the candidate
"when-to-reason" features. Rank them; that ranked list feeds `causal_steer.py`.

Pipeline:
  1. load_sae(release, sae_id)                      # SAELens SAE.from_pretrained
  2. feature_stats(model, sae, prompts, hook_name)  # freq + mean-act per feature
  3. top_changed(base_stats, rl_stats, k)           # largest freq/magnitude deltas

TODO(you):
  * pick the SAE that matches your model's residual width / layer (Gemma-Scope for
    Gemma-2, Qwen-Scope for Qwen). If you diff OLMo-2, check for an OLMo SAE or train
    a small SAE with SAELens on the shared activations.
  * cache activations once; SAE encode is cheap relative to the model forward pass.
"""
from __future__ import annotations

import numpy as np


def load_sae(release: str, sae_id: str):
    """SAELens: `from sae_lens import SAE; SAE.from_pretrained(release, sae_id)`."""
    raise NotImplementedError("SAE.from_pretrained(release, sae_id) via sae_lens")


def feature_stats(model, sae, prompts, hook_name):
    """Return dict with per-feature `freq` (fraction of tokens active) and `mean_act`.

    TODO(you): cache `hook_name` activations for `prompts`, encode with `sae`,
    threshold at 0 for the active mask.
    """
    raise NotImplementedError


def top_changed(base_stats, rl_stats, k: int = 50):
    """Features with the largest base->RL change in activation frequency."""
    dfreq = rl_stats["freq"] - base_stats["freq"]
    idx = np.argsort(-np.abs(dfreq))[:k]
    return [(int(i), float(dfreq[i])) for i in idx]

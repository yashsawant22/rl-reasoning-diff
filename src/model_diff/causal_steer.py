"""Forward-hook primitives for causal steering of the residual stream.

Correlation (a feature moved from before-RL to after-RL) is not causation. These helpers
let us intervene: add a direction into the residual at a chosen block and watch the behavior
move. Used by the steering experiments (scripts 08–09) to inject crosscoder-feature
directions into the *before-RL* model and test whether reasoning turns on.

The hook site is `model.model.layers[i]` — its output is the residual stream after block i,
i.e. exactly HuggingFace's `hidden_states[i+1]`, so `layer_idx` here matches the layer the
crosscoder was trained on (a collection at `hidden_states[L]` is steered at `layer_idx = L-1`).
"""
from __future__ import annotations

import torch


def add_direction(model, layer_idx: int, vec: torch.Tensor):
    """Register a hook that ADDS `vec` (already scaled) to the residual at block `layer_idx`.

    Returns the hook handle; call `.remove()` to undo. `vec` is added at every position.
    """
    vec = vec.detach()

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h + vec.to(h.dtype).to(h.device)
        return (h,) + output[1:] if isinstance(output, tuple) else h

    return model.model.layers[layer_idx].register_forward_hook(hook)


def ablate_direction(model, layer_idx: int, direction: torch.Tensor):
    """Register a hook that PROJECTS `direction` out of the residual at block `layer_idx`."""
    dir_hat = (direction / (direction.norm() + 1e-9)).detach()

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        d = dir_hat.to(h.dtype).to(h.device)
        h = h - (h @ d).unsqueeze(-1) * d
        return (h,) + output[1:] if isinstance(output, tuple) else h

    return model.model.layers[layer_idx].register_forward_hook(hook)

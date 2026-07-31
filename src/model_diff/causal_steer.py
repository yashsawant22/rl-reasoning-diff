"""Causal check: steer/ablate the top-changed features and watch the behavior move.

Correlation (a feature changed base->RL) is not causation. Here we intervene: add the
SAE decoder direction of a top-changed feature to the residual stream (steer ON) or
project it out (ablate), then measure whether the reasoning behavior appears/disappears
on held-out prompts. If steering the base model reproduces the RL behavior, that's the
strong result: RL *elicited* a feature that was already there.

Interventions (add a forward hook on the SAE's hook point):
  * steer(coef):  resid += coef * sae.W_dec[feature]
  * ablate():     resid -= (resid @ dir_hat) * dir_hat     # remove the component

Metric: task accuracy / reasoning-rate with vs. without the intervention, base vs RL.

TODO(you): reuse the hook plumbing from activation_diff.collect_resid; feed feature
ids from sae_feature_diff.top_changed.
"""
from __future__ import annotations

import torch


def steer_hook(direction: torch.Tensor, coef: float):
    """Return a forward hook that adds `coef * direction` to the residual stream."""
    dir_hat = direction / (direction.norm() + 1e-9)

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h + coef * dir_hat.to(h.dtype).to(h.device)
        return (h,) + output[1:] if isinstance(output, tuple) else h

    return hook


def ablate_hook(direction: torch.Tensor):
    """Return a forward hook that projects `direction` out of the residual stream."""
    dir_hat = direction / (direction.norm() + 1e-9)

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        proj = (h @ dir_hat.to(h.dtype).to(h.device)).unsqueeze(-1) * dir_hat
        h = h - proj
        return (h,) + output[1:] if isinstance(output, tuple) else h

    return hook


if __name__ == "__main__":
    print("Intervention hooks ready. Wire feature directions (sae.W_dec[fid]) + a metric.")

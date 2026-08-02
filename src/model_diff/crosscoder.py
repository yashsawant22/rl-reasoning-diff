"""Crosscoder — SAE with one shared feature dictionary but a decoder PER model.

This module is model-diff's own, self-contained copy of the crosscoder architecture
(Anthropic / ckkissane model-diff crosscoder). It exists so this repo can LOAD a trained
crosscoder checkpoint and run the model-diff analysis here, borrowing only the trained
weights (`.pt`) — no runtime dependency on the training repo.

Architecture:
  * a shared feature vector `f = TopK(ReLU(Σ_m (x_m - b_dec_m) W_enc_m + b_enc))`
  * a separate decoder per model reconstructs that model's stream from the shared `f`
  * the per-model decoder NORM carries the signal: comparing ‖dec[dpo,j]‖ vs ‖dec[rlvr1,j]‖
    classifies feature j as dpo-only / shared / rlvr1-only. `relative_norms()` is that split.

The checkpoint we load was trained with TopK (Gao et al. 2024): L0 is structurally k, which
removes the decoder-norm gauge freedom the L1 variant could not escape.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# The trained crosscoder lives on the HF Hub (trained in the companion repo, rl-crosscoder).
# By default it is downloaded and cached, so a fresh clone just works. Use a local copy by
# passing a path to `load_crosscoder` or setting the CROSSCODER_CKPT environment variable.
HF_REPO = "Savianto/olmo2-1b-rl-crosscoder"
HF_FILE = "crosscoder_L12_topk64.pt"


class Crosscoder(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, n_models: int = 2, k: int | None = None):
        super().__init__()
        self.d_model, self.d_hidden, self.n_models, self.k = d_model, d_hidden, n_models, k
        self.encoders = nn.ModuleList([nn.Linear(d_model, d_hidden, bias=False)
                                       for _ in range(n_models)])
        self.decoders = nn.ModuleList([nn.Linear(d_hidden, d_model)
                                       for _ in range(n_models)])
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_models, d_model) -> f: (B, d_hidden). Encoder sums over models."""
        pre = self.b_enc + sum(self.encoders[m](x[:, m] - self.decoders[m].bias)
                               for m in range(self.n_models))
        z = F.relu(pre)
        if self.k is None:
            return z
        vals, idx = z.topk(self.k, dim=1)
        return torch.zeros_like(z).scatter_(1, idx, vals)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """f: (B, d_hidden) -> x_hat: (B, n_models, d_model). One decoder per model."""
        return torch.stack([self.decoders[m](f) for m in range(self.n_models)], dim=1)

    def forward(self, x: torch.Tensor):
        f = self.encode(x)
        return self.decode(f), f

    def decoder_norms(self) -> torch.Tensor:
        """(n_models, d_hidden) — L2 norm of each feature's decoder column in each model."""
        return torch.stack([self.decoders[m].weight.norm(dim=0) for m in range(self.n_models)])

    @torch.no_grad()
    def relative_norms(self) -> torch.Tensor:
        """(d_hidden,) in [0,1]: ‖dec_model1‖ / (‖dec_model0‖+‖dec_model1‖).

        ~0 = model0-only feature, ~1 = model1-only, ~0.5 = shared. For a DPO->RLVR1
        crosscoder (model0=dpo, model1=rlvr1) the ~1 tail is the RL-added / when-to-reason set.
        """
        assert self.n_models == 2
        n = self.decoder_norms()
        return n[1] / (n[0] + n[1] + 1e-9)


def load_crosscoder(path: str | None = None, d_model: int = 2048, d_hidden: int = 8192,
                    n_models: int = 2, k: int | None = 64, map_location="cpu") -> Crosscoder:
    """Instantiate and load a trained crosscoder checkpoint (a plain state_dict).

    With no `path`, the checkpoint is downloaded (and cached) from the HF Hub; pass a local
    file to use your own copy. Shape hyper-params are asserted against the loaded tensors.
    """
    path = path or os.environ.get("CROSSCODER_CKPT")
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    sd = torch.load(path, map_location=map_location, weights_only=True)
    assert sd["decoders.0.weight"].shape == (d_model, d_hidden), \
        f"d_model/d_hidden mismatch: ckpt {tuple(sd['decoders.0.weight'].shape)} vs ({d_model},{d_hidden})"
    cc = Crosscoder(d_model, d_hidden, n_models, k=k)
    cc.load_state_dict(sd)
    cc.eval()
    return cc


@torch.no_grad()
def reconstruction_report(cc: Crosscoder, x: torch.Tensor) -> dict:
    """Quality metrics for a trained crosscoder on paired activations x: (N, n_models, d_model).

    Returns per-model FVE (fraction of variance explained), realized L0 (mean active
    features/token), dead-feature fraction, and the decoder-norm-split spread. This is the
    'is it trained correctly' gate: a TopK-k crosscoder should show L0==k exactly, FVE well
    above 0, and few dead features.
    """
    x_hat, f = cc(x)
    fve = []
    for m in range(x.shape[1]):
        ss_res = (x[:, m] - x_hat[:, m]).pow(2).sum().item()
        ss_tot = (x[:, m] - x[:, m].mean(0)).pow(2).sum().item()
        fve.append(1.0 - ss_res / (ss_tot + 1e-9))
    active = f > 0
    l0 = active.float().sum(1).mean().item()
    dead = 1.0 - active.any(0).float().mean().item()
    rel = cc.relative_norms()
    return {
        "n_tokens": int(x.shape[0]),
        "fve_per_model": [round(v, 4) for v in fve],
        "l0_mean": round(l0, 3),
        "dead_fraction": round(dead, 4),
        "rel_norm_mean": round(float(rel.mean()), 4),
        "rel_norm_std": round(float(rel.std()), 5),
        "recon_mse": round((x_hat - x).pow(2).sum(-1).mean().item(), 4),
    }

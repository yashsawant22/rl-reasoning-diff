"""GATE: is the borrowed crosscoder trained correctly?

Loads the trained checkpoint from ../rl-crosscoder and runs it on the activations WE
collected (script 05). A correctly-trained TopK-k crosscoder should show:
  * realized L0 == k exactly (TopK is structural),
  * FVE per model well above 0 (reconstructs the residual stream),
  * few dead features,
  * a decoder-norm split whose spread tells us discrete vs diffuse model separation.

We collected the activations independently, so a high FVE here is a real generalization
check — not circular with training.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from model_diff.crosscoder import HF_REPO, load_crosscoder, reconstruction_report

CACHE = Path("data/acts")
LAYER = 12
K = 64
TAGS = ("dpo", "rlvr1")


def main() -> None:
    dpo = torch.load(CACHE / f"L{LAYER}_{TAGS[0]}.pt", weights_only=True)
    rl = torch.load(CACHE / f"L{LAYER}_{TAGS[1]}.pt", weights_only=True)
    assert dpo.shape == rl.shape, f"{dpo.shape} vs {rl.shape}"
    x = torch.stack([dpo, rl], dim=1)  # (N, 2, d_model)
    d_model = x.shape[-1]
    print(f"loaded {x.shape[0]} paired tokens, d_model={d_model}")

    cc = load_crosscoder(d_model=d_model, d_hidden=8192, k=K)
    rep = reconstruction_report(cc, x)
    rep.update({"layer": LAYER, "k": K, "ckpt": HF_REPO})

    print(json.dumps(rep, indent=2))
    gate = (rep["fve_per_model"][0] > 0.5 and rep["fve_per_model"][1] > 0.5
            and abs(rep["l0_mean"] - K) < 0.01 and rep["dead_fraction"] < 0.10)
    print("\nGATE:", "PASS ✓ — checkpoint is trained correctly, safe to analyze"
          if gate else "FAIL ✗ — inspect before trusting the analysis")
    Path("results").mkdir(exist_ok=True)
    Path("results/crosscoder_verify.json").write_text(json.dumps({**rep, "gate_pass": gate}, indent=2))


if __name__ == "__main__":
    main()

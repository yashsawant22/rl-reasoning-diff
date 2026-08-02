"""Device / dtype selection that works on the Mac (MPS), a CUDA box, and CPU.

The same source runs in both places (see CLAUDE.md's split: dev + light runs on the
Mac's MPS, large activation-collection + crosscoder training on a CUDA instance).

Defaults chosen for a *diff study*, where numerical precision of the deltas matters:
  * CUDA -> bf16   (fast, plenty of range; standard for the GPU phase)
  * MPS  -> fp32   (bf16 is patchy on Metal and fp16 can NaN mid-forward; we have 48GB,
                    a 1B model in fp32 is ~6GB, so correctness beats the speed win here)
  * CPU  -> fp32
Override either explicitly when you want to trade precision for speed.
"""
from __future__ import annotations

import torch


def get_device(prefer: str | None = None) -> str:
    """Best available device string; pass `prefer` to force one (e.g. "cpu")."""
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str) -> torch.dtype:
    """Sensible default dtype per device for precision-sensitive diff work."""
    if device == "cuda":
        return torch.bfloat16
    return torch.float32  # mps + cpu: keep full precision for clean deltas


if __name__ == "__main__":
    d = get_device()
    print(f"device={d}  dtype={pick_dtype(d)}")

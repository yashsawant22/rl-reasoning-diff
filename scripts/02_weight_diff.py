"""Weight diff: per-matrix effective rank + sparsity of the base->RL weight delta.

DIRECT test of Claim 1 ("RL's change is low-rank"). No forward passes, no probe data —
pure linear algebra on the checkpoint weights. Effective rank here is bounded by the
matrix dimensions (~2048), NOT by a token count, so unlike the activation diff it is a
clean, well-powered measurement.

Two hops:
  * DPO -> RLVR1   what RL/GRPO *specifically* did   (the headline)
  * base -> RLVR1  all of post-training combined      (context; expected larger)

Weights load on CPU in fp32 (SVD is reliable there); one pair in memory at a time.
"""
from __future__ import annotations

import re
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM

from model_diff.activation_diff import weight_delta_report

BASE = "allenai/OLMo-2-0425-1B"
DPO = "allenai/OLMo-2-0425-1B-DPO"
RL = "allenai/OLMo-2-0425-1B-RLVR1"


def state_dict(model_id: str):
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    return m.state_dict()


def mtype(name: str) -> str:
    """Collapse `model.layers.7.self_attn.q_proj.weight` -> `q_proj`, etc."""
    m = re.search(r"\.([a-z_]+_proj|embed_tokens|lm_head)\.", name + ".")
    return m.group(1) if m else name


def diff(id_a: str, id_b: str) -> dict:
    sda, sdb = state_dict(id_a), state_dict(id_b)
    rep = weight_delta_report(sda, sdb)
    del sda, sdb
    return rep


def summarize(rep: dict, title: str) -> None:
    by_type = defaultdict(list)
    for name, r in rep.items():
        by_type[mtype(name)].append(r)

    print(f"\n=== {title} ===")
    print(f"{'matrix':>13} | {'n':>2} | {'eff_rank':>8} | {'max_rank':>8} | "
          f"{'rank_ratio':>10} | {'sparsity':>8} | {'rel_norm':>8}")
    print("-" * 74)
    for t in sorted(by_type):
        rs = by_type[t]
        er = [r["effective_rank"] for r in rs if r["effective_rank"] is not None]
        mr = [r["max_rank"] for r in rs if r["effective_rank"] is not None]
        sp = [r["sparsity"] for r in rs]
        rn = [r["rel_norm"] for r in rs]
        er_m = sum(er) / len(er) if er else float("nan")
        mr_m = sum(mr) / len(mr) if mr else float("nan")
        ratio = er_m / mr_m if er else float("nan")
        print(f"{t:>13} | {len(rs):>2} | {er_m:>8.2f} | {mr_m:>8.0f} | "
              f"{ratio:>10.4f} | {sum(sp)/len(sp):>8.3f} | {sum(rn)/len(rn):>8.4f}")


def main() -> None:
    print("computing DPO -> RLVR1 (the RL hop) ...")
    summarize(diff(DPO, RL), "DPO -> RLVR1  (what RL specifically did)")
    print("\ncomputing base -> RLVR1 (all post-training) ...")
    summarize(diff(BASE, RL), "base -> RLVR1  (all post-training; context)")


if __name__ == "__main__":
    main()

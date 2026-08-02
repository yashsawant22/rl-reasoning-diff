"""Activation diff: DPO -> RLVR1 residual-stream delta, per-layer rank + sparsity.

First real test of Claim 1 ("the RL change is low-rank & sparse"). We diff the DPO
checkpoint (pre-RL) against RLVR1 (post-RL) so the delta isolates what RL/GRPO
*specifically* did — not all of post-training.

For a small probe set we cache the residual stream of BOTH checkpoints at EVERY layer,
subtract per token, and report:
  * effective_rank  — participation ratio of singular values (LOW => low-rank change)
  * sparsity        — fraction of near-zero entries in the delta
per layer. Runs on the Mac (MPS). One model in memory at a time.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.activation_diff import collect_resid, diff_report
from model_diff.device import get_device, pick_dtype

PRE = "allenai/OLMo-2-0425-1B-DPO"     # pre-RL checkpoint
RL = "allenai/OLMo-2-0425-1B-RLVR1"    # post-RL checkpoint

# 10 probe prompts: a mix of reasoning-triggering (math/logic) and plain continuations,
# so we can later see whether the RL delta concentrates on reasoning contexts.
PROMPTS = [
    "Question: A farmer has 17 sheep. All but 9 run away. How many are left?\nAnswer:",
    "Question: If 3 pencils cost $6, how much do 5 pencils cost?\nAnswer:",
    "Question: What is 24 divided by 6, then multiplied by 2?\nAnswer:",
    "Question: Tom is twice as old as Jerry. Jerry is 7. How old is Tom?\nAnswer:",
    "Question: A train travels 60 miles in 1.5 hours. What is its speed in mph?\nAnswer:",
    "The capital of France is",
    "Water is made of hydrogen and",
    "My favorite color is",
    "Once upon a time, there was a",
    "The weather today is",
]


def load_hf(model_id: str, device: str, dtype):
    return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()


def main() -> None:
    device = get_device()
    dtype = pick_dtype(device)
    tok = AutoTokenizer.from_pretrained(RL)  # same tokenizer for both (shared base)
    print(f"device={device} dtype={dtype}  prompts={len(PROMPTS)}")

    # one model at a time to keep memory low; activations come back on CPU
    pre = load_hf(PRE, device, dtype)
    n_layers = pre.config.num_hidden_layers
    layers = list(range(n_layers + 1))  # 0 = embeddings, 1..n = after each block
    print(f"model has {n_layers} blocks -> collecting {len(layers)} residual points "
          f"(d_model={pre.config.hidden_size})")

    print(f"collecting residuals: {PRE} ...")
    pre_acts = collect_resid(pre, tok, PROMPTS, layers, device)
    del pre
    if device == "mps":
        torch.mps.empty_cache()

    rl = load_hf(RL, device, dtype)
    print(f"collecting residuals: {RL} ...")
    rl_acts = collect_resid(rl, tok, PROMPTS, layers, device)
    del rl

    n_tokens = next(iter(pre_acts.values())).shape[0]
    print(f"total probe tokens = {n_tokens}\n")

    report = diff_report(pre_acts, rl_acts)
    print(f"{'layer':>5} | {'eff_rank':>9} | {'sparsity':>8} | {'delta_norm':>10}")
    print("-" * 44)
    for L in sorted(report):
        d = rl_acts[L] - pre_acts[L]
        print(f"{L:>5} | {report[L]['effective_rank']:>9.2f} | "
              f"{report[L]['sparsity']:>8.3f} | {d.norm().item():>10.2f}")


if __name__ == "__main__":
    main()

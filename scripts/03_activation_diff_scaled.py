"""Scaled activation diff: DPO -> RLVR1 residual delta over ~5k tokens, rank + sparsity.

Fixes the under-powered first pass (`01_...`, 135 tokens -> rank capped at 135). Here each
group has ~2.6k tokens, so the rank cap becomes d_model (2048), not the token count, and the
estimate is trustworthy. Activations come from full-fp32 forward passes, so unlike the WEIGHT
diff this is NOT limited by the bf16 checkpoint precision.

Two token groups so we can see whether RL's change concentrates on reasoning:
  * reasoning : GSM8K questions
  * plain     : WikiText prose
Reports per-layer effective_rank + sparsity + delta-norm for each group.
"""
from __future__ import annotations

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.activation_diff import collect_resid, effective_rank, sparsity
from model_diff.device import get_device, pick_dtype

DPO = "allenai/OLMo-2-0425-1B-DPO"
RL = "allenai/OLMo-2-0425-1B-RLVR1"
TARGET_TOKENS = 2600          # per group; > d_model(2048) so rank isn't token-capped
MAX_LEN = 96                  # truncate each sample so no single seq dominates


def build_corpus(texts, tok, target_tokens: int, max_len: int = MAX_LEN):
    """Truncate samples to <= max_len tokens; accumulate prompts until ~target_tokens."""
    prompts, total = [], 0
    for t in texts:
        t = (t or "").strip()
        if len(t) < 20:
            continue
        ids = tok(t, truncation=True, max_length=max_len).input_ids
        if len(ids) < 8:
            continue
        prompts.append(tok.decode(ids, skip_special_tokens=True))
        total += len(ids)
        if total >= target_tokens:
            break
    return prompts


def load_hf(model_id, device, dtype):
    return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()


def main() -> None:
    device, dtype = get_device(), pick_dtype(get_device())
    tok = AutoTokenizer.from_pretrained(RL)
    print(f"device={device} dtype={dtype}")

    print("loading datasets (GSM8K + WikiText) ...")
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    groups = {
        "reasoning": build_corpus((r["question"] for r in gsm), tok, TARGET_TOKENS),
        "plain": build_corpus((r for r in wiki["text"]), tok, TARGET_TOKENS),
    }
    for g, ps in groups.items():
        print(f"  {g:>9}: {len(ps)} samples")

    # collect residuals for both checkpoints, one model in memory at a time
    n_layers = None
    acts: dict = {}
    for mid in (DPO, RL):
        m = load_hf(mid, device, dtype)
        if n_layers is None:
            n_layers = m.config.num_hidden_layers
            layers = list(range(n_layers + 1))
        print(f"collecting residuals: {mid} ...")
        for g, prompts in groups.items():
            acts[(mid, g)] = collect_resid(m, tok, prompts, layers, device)
        del m
        if device == "mps":
            torch.mps.empty_cache()

    ntok = {g: next(iter(acts[(DPO, g)].values())).shape[0] for g in groups}
    print(f"\ntokens: reasoning={ntok['reasoning']}  plain={ntok['plain']}  "
          f"(rank cap = min(n_tokens, d_model=2048))\n")

    print(f"{'layer':>5} | {'ER_reason':>9} {'ER_plain':>9} | "
          f"{'sp_reason':>9} {'sp_plain':>9} | {'|d|_reason':>10} {'|d|_plain':>10}")
    print("-" * 78)
    for L in layers:
        row = []
        for g in ("reasoning", "plain"):
            d = acts[(RL, g)][L] - acts[(DPO, g)][L]
            row.append((effective_rank(d), sparsity(d), d.norm().item()))
        (er_r, sp_r, nr), (er_p, sp_p, npl) = row
        print(f"{L:>5} | {er_r:>9.1f} {er_p:>9.1f} | {sp_r:>9.3f} {sp_p:>9.3f} | "
              f"{nr:>10.2f} {npl:>10.2f}")


if __name__ == "__main__":
    main()

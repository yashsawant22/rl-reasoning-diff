"""Model Diff Amplification (Goodfire) — warm-up experiment.

Given a base model and a post-trained ("tuned") model, decode with an *amplified*
logit difference at every step:

    amplified_logits = tuned_logits + alpha * (tuned_logits - base_logits)

alpha = 0 recovers the tuned model; larger alpha exaggerates whatever the tuning
changed, surfacing behaviors (including failure modes / reward-hacking) that are
otherwise subtle. This is the fast warm-up for the mechanistic diff.

Usage:
    python -m model_diff.amplification \
        --base allenai/OLMo-2-0425-1B \
        --tuned allenai/OLMo-2-0425-1B-Instruct \
        --alpha 2.0 --prompt "Solve: 24 = ?"

Stage checkpoint HF ids (Ai2 OLMo-2-1B): base `allenai/OLMo-2-0425-1B`,
DPO `allenai/OLMo-2-0425-1B-DPO`, RLVR `allenai/OLMo-2-0425-1B-RLVR1`,
final `allenai/OLMo-2-0425-1B-Instruct`.
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.device import get_device, pick_dtype


def load(model_id: str, device: str, dtype=None):
    dtype = dtype or pick_dtype(device)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    return model, tok


@torch.no_grad()
def amplified_generate(
    base, tuned, tok, prompt: str, *, alpha: float = 2.0,
    max_new_tokens: int = 128, device: str = "cuda",
) -> str:
    """Greedy decode using amplified logits. base/tuned must share a tokenizer."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    for _ in range(max_new_tokens):
        base_logits = base(ids).logits[:, -1, :]
        tuned_logits = tuned(ids).logits[:, -1, :]
        amp = tuned_logits + alpha * (tuned_logits - base_logits)
        nxt = amp.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=-1)
        if nxt.item() == tok.eos_token_id:
            break
    return tok.decode(ids[0], skip_special_tokens=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Goodfire-style Model Diff Amplification")
    p.add_argument("--base", required=True, help="base checkpoint HF id")
    p.add_argument("--tuned", required=True, help="post-trained checkpoint HF id")
    p.add_argument("--prompt", required=True)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--device", default=get_device(), help="cuda / mps / cpu")
    args = p.parse_args()

    base, tok = load(args.base, args.device)
    tuned, _ = load(args.tuned, args.device)
    out = amplified_generate(
        base, tuned, tok, args.prompt,
        alpha=args.alpha, max_new_tokens=args.max_new_tokens, device=args.device,
    )
    print(f"\n[alpha={args.alpha}] {out}")


if __name__ == "__main__":
    main()

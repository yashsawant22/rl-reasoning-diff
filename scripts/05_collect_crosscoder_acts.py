"""Collect token-aligned DPO + RLVR1 residual activations for the crosscoder analysis.

model-diff owns this analysis; we borrow only the trained crosscoder `.pt` from
../rl-crosscoder and regenerate the activations ourselves with model-diff's own tooling
(`collect_resid`). fp32 forwards on every device (Chapter-1 bf16 lesson).

Output (data/acts/): L{layer}_{dpo,rlvr1}.pt (n_tok, d_model) fp32 ; row_meta.pt ; meta.json
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.activation_diff import collect_resid
from model_diff.corpora import REGIME_CODES, build_corpus, row_labels
from model_diff.device import get_device

MODELS = {"dpo": "allenai/OLMo-2-0425-1B-DPO", "rlvr1": "allenai/OLMo-2-0425-1B-RLVR1"}
LAYERS = [12]
N_REASON = N_PLAIN = 150
SEED = 0
WIKITEXT = "wikitext-2-raw-v1"
OUT = Path("data/acts")


def main() -> None:
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = build_corpus(N_REASON, N_PLAIN, SEED, WIKITEXT)
    texts = [p.text for p in prompts]

    tok = AutoTokenizer.from_pretrained(next(iter(MODELS.values())))
    row_meta = row_labels(tok, prompts)
    torch.save(row_meta, OUT / "row_meta.pt")
    expected = row_meta["regime"].numel()
    print(f"corpus: {len(prompts)} prompts -> {expected} tokens "
          f"({int((row_meta['regime']==0).sum())} reason / {int((row_meta['regime']==1).sum())} plain)")

    for tag, model_id in MODELS.items():
        print(f"[{tag}] loading {model_id} (fp32) on {device} …")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
        acts = collect_resid(model, tok, texts, LAYERS, device)
        for L, mat in acts.items():
            assert mat.shape[0] == expected, f"[{tag}] L{L}: {mat.shape[0]} rows != {expected}"
            torch.save(mat.contiguous(), OUT / f"L{L}_{tag}.pt")
        print(f"[{tag}] cached layers {LAYERS} x {expected} tokens x {model.config.hidden_size}")
        del model, acts
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    meta = {"models": MODELS, "layers": LAYERS, "n_prompts": len(prompts), "n_tokens": expected,
            "n_reason": N_REASON, "n_plain": N_PLAIN, "seed": SEED, "wikitext_config": WIKITEXT,
            "regime_codes": REGIME_CODES, "dtype": "float32", "device": device}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()

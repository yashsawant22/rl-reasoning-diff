"""Prompt corpora for paired activation collection (reasoning vs plain text).

Replicated exactly from the crosscoder-training run so a fresh collection here reproduces
the SAME activation distribution the borrowed crosscoder was trained on — a precondition
for the reconstruction (FVE) gate to be meaningful:
  * reasoning  — GSM8K questions + a step-by-step cue
  * plain text — non-trivial WikiText lines

Determinism: `shuffle(seed=...)` + `select(range(n))` are reproducible, and both checkpoints
share the OLMo-2 tokenizer, so row i of DPO and row i of RLVR1 are the same token.
"""
from __future__ import annotations

from dataclasses import dataclass

REGIME_CODES = {"reason": 0, "plain": 1, "debug": 2}


@dataclass(frozen=True)
class Prompt:
    text: str
    regime: str  # "reason" | "plain" | "debug"


def _gsm8k_prompts(n: int, seed: int) -> list[Prompt]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    cue = " Let's think step by step."
    return [Prompt(q.strip() + cue, "reason") for q in ds["question"]]


def _wikitext_prompts(n: int, seed: int, min_chars: int = 80,
                      config: str = "wikitext-2-raw-v1") -> list[Prompt]:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", config, split="train")
    lines = (
        ds.shuffle(seed=seed)
        .filter(lambda r: len(r["text"].strip()) >= min_chars
                and not r["text"].lstrip().startswith("="))
    )
    return [Prompt(t.strip(), "plain") for t in lines.select(range(min(n, len(lines))))["text"]]


def build_corpus(n_reason: int = 150, n_plain: int = 150, seed: int = 0,
                 wikitext_config: str = "wikitext-2-raw-v1") -> list[Prompt]:
    """Balanced reasoning + plain-text prompt list (GSM8K then WikiText, in that row order)."""
    return _gsm8k_prompts(n_reason, seed) + _wikitext_prompts(n_plain, seed, config=wikitext_config)


def row_labels(tok, prompts: list[Prompt]) -> dict:
    """Per-row regime + source-prompt index, matching collect_resid's concatenation order."""
    import torch
    regime, prompt_idx = [], []
    for i, p in enumerate(prompts):
        n = len(tok(p.text).input_ids)
        regime += [REGIME_CODES[p.regime]] * n
        prompt_idx += [i] * n
    return {
        "regime": torch.tensor(regime, dtype=torch.int8),
        "prompt_idx": torch.tensor(prompt_idx, dtype=torch.int32),
    }

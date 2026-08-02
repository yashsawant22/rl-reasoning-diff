"""Definitive activation diff: DPO -> RLVR1, with controls, to close Chapter 1 cleanly.

Adds to `03_...`:
  * RELATIVE change per token: ||rl_t - dpo_t|| / ||dpo_t||  (controls for the fact that
    reasoning text may simply have larger activations). This is the honest test of
    "RL concentrates on reasoning".
  * BASELINE rank: effective rank of the activations THEMSELVES, so the delta's rank has a
    yardstick ("the change fills X% of the representation's own dimensionality").

Reminder on interpretation (see CLAUDE.md): activation-delta rank does NOT cleanly test the
low-rank WEIGHT claim (downstream of weights + nonlinearity inflation). The robust results
here are the magnitude/selectivity ones, not a weight-rank verdict.
"""
from __future__ import annotations

import json

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.activation_diff import collect_resid, effective_rank, sparsity
from model_diff.device import get_device, pick_dtype

DPO = "allenai/OLMo-2-0425-1B-DPO"
RL = "allenai/OLMo-2-0425-1B-RLVR1"
TARGET_TOKENS = 2600
MAX_LEN = 96
OUT = "results/activation_diff_findings.json"


def build_corpus(texts, tok, target_tokens, max_len=MAX_LEN):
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


def load_hf(mid, device, dtype):
    return AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype).to(device).eval()


def main() -> None:
    device, dtype = get_device(), pick_dtype(get_device())
    tok = AutoTokenizer.from_pretrained(RL)
    print(f"device={device} dtype={dtype}")

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    groups = {
        "reasoning": build_corpus((r["question"] for r in gsm), tok, TARGET_TOKENS),
        "plain": build_corpus((r for r in wiki["text"]), tok, TARGET_TOKENS),
    }

    acts, layers = {}, None
    for mid in (DPO, RL):
        m = load_hf(mid, device, dtype)
        if layers is None:
            layers = list(range(m.config.num_hidden_layers + 1))
        print(f"collecting: {mid}")
        for g, prompts in groups.items():
            acts[(mid, g)] = collect_resid(m, tok, prompts, layers, device)
        del m
        if device == "mps":
            torch.mps.empty_cache()

    ntok = {g: next(iter(acts[(DPO, g)].values())).shape[0] for g in groups}
    print(f"\ntokens: reasoning={ntok['reasoning']} plain={ntok['plain']}\n")

    # per-layer, per-group metrics
    results = {"tokens": ntok, "layers": {}}
    print(f"{'L':>3} | {'ER_rea':>7} {'ER_pla':>7} | {'actER_r':>7} {'actER_p':>7} | "
          f"{'rel%_rea':>8} {'rel%_pla':>8}")
    print("-" * 66)
    for L in layers:
        rec = {}
        for g in ("reasoning", "plain"):
            dpo_a, rl_a = acts[(DPO, g)][L], acts[(RL, g)][L]
            d = rl_a - dpo_a
            per_tok_rel = (d.norm(dim=1) / (dpo_a.norm(dim=1) + 1e-9)).mean().item()
            rec[g] = {
                "delta_eff_rank": effective_rank(d),
                "act_eff_rank": effective_rank(dpo_a),   # baseline: rank of representation
                "sparsity": sparsity(d),
                "delta_norm": d.norm().item(),
                "rel_change": per_tok_rel,               # fractional change per token
            }
        results["layers"][L] = rec
        print(f"{L:>3} | {rec['reasoning']['delta_eff_rank']:>7.0f} "
              f"{rec['plain']['delta_eff_rank']:>7.0f} | "
              f"{rec['reasoning']['act_eff_rank']:>7.0f} {rec['plain']['act_eff_rank']:>7.0f} | "
              f"{100*rec['reasoning']['rel_change']:>7.2f}% {100*rec['plain']['rel_change']:>7.2f}%")

    # headline aggregates over the informative mid-late layers (>= layer 8)
    mid = [L for L in layers if L >= 8]
    def avg(g, key):
        return sum(results["layers"][L][g][key] for L in mid) / len(mid)
    summary = {
        "rel_change_reasoning_pct": 100 * avg("reasoning", "rel_change"),
        "rel_change_plain_pct": 100 * avg("plain", "rel_change"),
        "delta_rank_reasoning": avg("reasoning", "delta_eff_rank"),
        "act_rank_reasoning": avg("reasoning", "act_eff_rank"),
    }
    summary["selectivity_ratio"] = (
        summary["rel_change_reasoning_pct"] / summary["rel_change_plain_pct"])
    summary["delta_fills_frac_of_repr"] = (
        summary["delta_rank_reasoning"] / summary["act_rank_reasoning"])
    results["summary_mid_late_layers"] = summary

    print("\n=== HEADLINE (avg over layers >=8) ===")
    print(f"relative change: reasoning={summary['rel_change_reasoning_pct']:.2f}%  "
          f"plain={summary['rel_change_plain_pct']:.2f}%  "
          f"-> reasoning is {summary['selectivity_ratio']:.2f}x plain (scale-controlled)")
    print(f"delta rank {summary['delta_rank_reasoning']:.0f} vs representation's own rank "
          f"{summary['act_rank_reasoning']:.0f}  -> change fills "
          f"{100*summary['delta_fills_frac_of_repr']:.0f}% of the used space")

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()

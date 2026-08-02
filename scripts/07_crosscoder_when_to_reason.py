"""The model-diff crosscoder analysis: which features does RL up-weight, and do they
prefer reasoning tokens? (Claim 2)

Self-contained in model-diff; borrows only the trained crosscoder `.pt`. Steps:
  1. load paired DPO/RLVR1 activations (script 05) + per-row regime labels,
  2. re-tokenize the SAME corpus to recover each row's token context,
  3. encode the corpus to TopK feature activations; read per-model decoder-norm split,
  4. classify features (DPO-leaning / shared / RLVR1-leaning) and measure regime selectivity
     (share of each feature's activation mass on reasoning tokens),
  5. aggregate test (Claim 2): are RL-up-weighted / most-RL-modified features MORE
     reasoning-selective than shared ones?  Write a markdown report + summary JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from model_diff.corpora import build_corpus
from model_diff.crosscoder import HF_REPO, load_crosscoder

CACHE = Path("data/acts")
LAYER, K = 12, 64
TOKENIZER_ID = "allenai/OLMo-2-0425-1B-DPO"
N_REASON = N_PLAIN = 150
SEED = 0
WIKITEXT = "wikitext-2-raw-v1"
TAIL = 40
MIN_FIRES = 20
OUT = Path("results/crosscoder_when_to_reason.md")


def context_str(tok, per_prompt_ids, prompt_idx, pos, left=8, right=3) -> str:
    ids = per_prompt_ids[prompt_idx]
    lo, hi = max(0, pos - left), min(len(ids), pos + right + 1)
    return (f"{tok.decode(ids[lo:pos])}«{tok.decode([ids[pos]])}»"
            f"{tok.decode(ids[pos + 1:hi])}").replace("\n", " ")


def main() -> None:
    dpo = torch.load(CACHE / f"L{LAYER}_dpo.pt", weights_only=True)
    rl = torch.load(CACHE / f"L{LAYER}_rlvr1.pt", weights_only=True)
    x = torch.stack([dpo, rl], dim=1)
    regime = torch.load(CACHE / "row_meta.pt", weights_only=True)["regime"].numpy()
    is_reason, is_plain = regime == 0, regime == 1
    base_reason = is_reason.mean()

    # rebuild token contexts (deterministic re-tokenization of the same corpus)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    prompts = build_corpus(N_REASON, N_PLAIN, SEED, WIKITEXT)
    per_prompt_ids, row_prompt, row_pos = [], [], []
    for i, p in enumerate(prompts):
        ids = tok(p.text).input_ids
        per_prompt_ids.append(ids)
        row_prompt += [i] * len(ids)
        row_pos += list(range(len(ids)))
    row_prompt, row_pos = np.array(row_prompt), np.array(row_pos)
    assert len(row_prompt) == x.shape[0], f"re-tok {len(row_prompt)} != cache {x.shape[0]}"

    cc = load_crosscoder(d_model=x.shape[-1], d_hidden=8192, k=K)
    with torch.no_grad():
        Feat = cc.encode(x).numpy()
        rel = cc.relative_norms().numpy()   # 0=DPO-only .. 1=RLVR1-only

    fires = (Feat > 0).sum(0)
    mass = Feat.sum(0) + 1e-9
    reason_frac = Feat[is_reason].sum(0) / mass
    live = fires >= MIN_FIRES

    order = np.argsort(rel)
    order = order[live[order]]
    dpo_tail = order[:TAIL]
    rl_tail = order[-TAIL:][::-1]
    mid = order[len(order) // 2 - TAIL // 2: len(order) // 2 + TAIL // 2]

    def grp(ix):
        return dict(n=int(len(ix)), rel=float(rel[ix].mean()),
                    reason_frac=float(reason_frac[ix].mean()), fires=float(fires[ix].mean()))

    lr, lf = rel[live], reason_frac[live]
    corr = float(np.corrcoef(lr, lf)[0, 1])
    mag = np.abs(rel - 0.5)
    corr_mag = float(np.corrcoef(mag[live], lf)[0, 1])
    live_idx = np.where(live)[0]
    by_mag = live_idx[np.argsort(mag[live_idx])]
    d = max(1, len(by_mag) // 10)
    least_mod, most_mod = by_mag[:d], by_mag[-d:]

    summary = {"baseline_reason_fraction": float(base_reason), "n_live_features": int(live.sum()),
               "rel_vs_reasonfrac_corr": corr, "abs_modification_vs_reasonfrac_corr": corr_mag,
               "rel_norm_std": float(lr.std()), "most_RL_modified_decile": grp(most_mod),
               "least_modified_decile": grp(least_mod), "RL_leaning": grp(rl_tail),
               "shared_mid": grp(mid), "DPO_leaning": grp(dpo_tail)}

    verdict = ("SUPPORTS Claim 2" if summary["RL_leaning"]["reason_frac"] > base_reason + 0.10
               else "does NOT clearly support Claim 2")
    L = [f"# Crosscoder when-to-reason analysis (model-diff) — layer {LAYER}, TopK k={K}", "",
         f"Crosscoder: `{HF_REPO}`. Activations collected here (script 05).", "",
         f"Corpus: {x.shape[0]} tokens ({int(is_reason.sum())} reasoning / {int(is_plain.sum())} plain). "
         f"Baseline reasoning fraction = **{base_reason:.2f}**.", "",
         "## Aggregate test (Claim 2): do RL-up-weighted features prefer reasoning tokens?", "",
         "| feature group | n | mean rel-norm | mean reasoning-fraction | mean #fires |",
         "|---|---|---|---|---|"]
    for name, g in [("RLVR1-leaning", summary["RL_leaning"]), ("shared (mid)", summary["shared_mid"]),
                    ("DPO-leaning", summary["DPO_leaning"]),
                    ("most-RL-modified decile", summary["most_RL_modified_decile"]),
                    ("least-modified decile", summary["least_modified_decile"])]:
        L.append(f"| {name} | {g['n']} | {g['rel']:.3f} | **{g['reason_frac']:.2f}** | {g['fires']:.0f} |")
    L += ["", f"**Verdict:** RLVR1-leaning reasoning-fraction = {summary['RL_leaning']['reason_frac']:.2f} "
          f"vs baseline {base_reason:.2f} → **{verdict}.**", "",
          f"Decoder-split spread (rel-norm std over live features) = **{summary['rel_norm_std']:.4f}** "
          f"(≈0 ⇒ no discrete model-specific features; the DPO→RLVR1 difference is diffuse).", "",
          f"corr(RLVR1-lean, reasoning-fraction) = **{corr:+.3f}** · "
          f"corr(|modification|, reasoning-fraction) = **{corr_mag:+.3f}** "
          f"(over {summary['n_live_features']} live features).", ""]

    L += ["## Most reasoning-selective features (shared dictionary is interpretable)", ""]
    for j in [int(j) for j in np.argsort(reason_frac)[::-1] if live[j]][:8]:
        L.append(f"### feature {j} — reasoning-fraction {reason_frac[j]:.2f}, rel-norm {rel[j]:.3f}, "
                 f"fires on {int(fires[j])} tokens")
        for i in np.argsort(Feat[:, j])[::-1][:5]:
            reg = "R" if is_reason[i] else ("P" if is_plain[i] else "?")
            L.append(f"- [{reg}] `{context_str(tok, per_prompt_ids, row_prompt[i], row_pos[i])}`  (act {Feat[i, j]:.2f})")
        L.append("")

    L += ["## Top RLVR1-leaning features (candidate when-to-reason taxonomy)", ""]
    for j in rl_tail[:12]:
        j = int(j)
        L.append(f"### feature {j} — rel-norm {rel[j]:.3f}, reasoning-fraction {reason_frac[j]:.2f}, "
                 f"fires on {int(fires[j])} tokens")
        for i in np.argsort(Feat[:, j])[::-1][:5]:
            reg = "R" if is_reason[i] else ("P" if is_plain[i] else "?")
            L.append(f"- [{reg}] `{context_str(tok, per_prompt_ids, row_prompt[i], row_pos[i])}`  (act {Feat[i, j]:.2f})")
        L.append("")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(L))
    (OUT.parent / "crosscoder_when_to_reason_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

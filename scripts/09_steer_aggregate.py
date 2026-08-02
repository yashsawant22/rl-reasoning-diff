"""Q2 — does RL's DIFFUSE reasoning edit causally move behavior when steered in aggregate?

Q1 showed no single feature is a sufficient reasoning switch — consistent with the diffuse
DPO→RLVR1 edit. Here we steer the pre-RL (DPO) model with the AGGREGATE of the reasoning
features RL up-weighted, reconstructed from the crosscoder:

    v_agg = Σ_j  relu(rel_j - 0.5) * reason_frac_j * decoder_col_j      (RL-up-weighted ∧ reasoning)

and sweep the dose on PLAIN prompts, measuring reasoning-rate (greedy gen + coherence gate).

Controls / references:
  * POSITIVE ref: v_rp = mean(act | reasoning) - mean(act | plain)  — a direction guaranteed to
    encode "reasoning" ; if even this doesn't induce reasoning, the layer/metric is the problem.
  * NEGATIVE ref: random direction of equal norm — should do nothing.
  * DPO-leaning aggregate (RL DOWN-weighted reasoning feats) — weaker/absent effect expected.
All directions are unit-normalized, so `coef` is the injected-vector norm in residual units
(layer-12 residual norm ≈ 20).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.crosscoder import load_crosscoder

# reuse the exact plumbing/markers from the single-feature script
from importlib import import_module
import sys
sys.path.insert(0, str(Path(__file__).parent))
s08 = import_module("08_steer_single_feature")
add_hook, has_reasoning, is_coherent, PLAIN_PROMPTS = (
    s08.add_hook, s08.has_reasoning, s08.is_coherent, s08.PLAIN_PROMPTS)

MODEL_ID = "allenai/OLMo-2-0425-1B-DPO"
CACHE = Path("data/acts")
COEFS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]


@torch.no_grad()
def _greedy(model, tok, direction, device, coef, prompt, n=24):
    h = add_hook(model, direction, coef)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    h.remove()
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")


@torch.no_grad()
def dose(model, tok, direction, device, label):
    print(f"\n[{label}]  coef | reason_rate  coherent%  (coherent-only)")
    out = []
    for coef in COEFS:
        gens = [_greedy(model, tok, direction, device, coef, p) for p in PLAIN_PROMPTS]
        coh = [is_coherent(g) for g in gens]
        reason = [has_reasoning(g) for g in gens]
        rr, cr = float(np.mean(reason)), float(np.mean(coh))
        rrc = float(np.mean([r for r, c in zip(reason, coh) if c])) if any(coh) else 0.0
        print(f"        {coef:5.0f} |   {rr:4.2f}       {cr:4.2f}        {rrc:4.2f}")
        out.append({"coef": coef, "reason_rate": rr, "coherent_rate": cr, "reason_rate_coherent": rrc})
    return out


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device).eval()
    cc = load_crosscoder(k=64)

    dpo = torch.load(CACHE / "L12_dpo.pt", weights_only=True)
    rl = torch.load(CACHE / "L12_rlvr1.pt", weights_only=True)
    regime = torch.load(CACHE / "row_meta.pt", weights_only=True)["regime"].numpy()
    is_reason, is_plain = regime == 0, regime == 1

    x = torch.stack([dpo, rl], dim=1)
    with torch.no_grad():
        Feat = cc.encode(x).numpy()
        rel = cc.relative_norms().numpy()
    fires = (Feat > 0).sum(0)
    reason_frac = Feat[is_reason].sum(0) / (Feat.sum(0) + 1e-9)
    live = fires >= 20
    dec1 = cc.decoders[1].weight.detach()          # (d_model, d_hidden) RLVR1 decoder

    def unit(v):
        return v / (v.norm() + 1e-9)

    # RL-up-weighted ∧ reasoning aggregate
    w_up = np.clip(rel - 0.5, 0, None) * reason_frac * live
    v_agg = unit((dec1 * torch.tensor(w_up, dtype=dec1.dtype)).sum(1))
    # DPO-leaning ∧ reasoning aggregate (RL down-weighted) — contrast
    w_dn = np.clip(0.5 - rel, 0, None) * reason_frac * live
    v_dpo = unit((dec1 * torch.tensor(w_dn, dtype=dec1.dtype)).sum(1))
    # POSITIVE ref: empirical reasoning - plain mean direction (RLVR1 stream)
    v_rp = unit(rl[is_reason].mean(0) - rl[is_plain].mean(0))
    # NEGATIVE ref: random
    torch.manual_seed(0)
    v_rand = unit(torch.randn(dec1.shape[0]))

    print(f"live feats {int(live.sum())} | RL-up-reasoning weight mass {w_up.sum():.1f} "
          f"| cos(agg, reason-plain) = {float(torch.dot(v_agg, v_rp)):+.3f}")

    results = {"cos_agg_vs_reasonplain": float(torch.dot(v_agg, v_rp)),
               "dose": {
                   "rl_reasoning_aggregate": dose(model, tok, v_agg, device, "RL-reasoning AGGREGATE"),
                   "reason_minus_plain_POSREF": dose(model, tok, v_rp, device, "reason−plain (POSITIVE ref)"),
                   "dpo_reasoning_aggregate": dose(model, tok, v_dpo, device, "DPO-reasoning aggregate"),
                   "random_NEGREF": dose(model, tok, v_rand, device, "random (NEGATIVE ref)"),
               }}

    print("\n=== generation demo: RL-reasoning aggregate on plain prompts (coef=15) ===")
    demos = []
    for p in PLAIN_PROMPTS[:4]:
        g0 = _greedy(model, tok, v_agg, device, 0.0, p)
        g1 = _greedy(model, tok, v_agg, device, 15.0, p)
        print(f"\nprompt: {p!r}\n  coef=0 : {g0!r}\n  coef=15: {g1!r}")
        demos.append({"prompt": p, "coef0": g0, "coef15": g1})
    results["gen_demo"] = demos

    Path("results/steer_aggregate.json").write_text(json.dumps(results, indent=2))
    print("\nwrote results/steer_aggregate.json")


if __name__ == "__main__":
    main()

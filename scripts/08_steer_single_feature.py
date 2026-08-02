"""Q1 — is a top RL-leaning crosscoder feature a CAUSAL when-to-reason switch?

Design: steer the DPO (pre-RL) model at the layer-12 site (== output of layers[11], verified)
by injecting `coef * decoder_column_j` into the residual stream at every position. On PLAIN
(non-math) prompts, measure the model's log-probability of launching into reasoning
(" Let's think step by step") as a function of the dose `coef`.

If feature j is a real reasoning switch, clamping it up should raise that log-prob on plain
text (induce reasoning) — while two controls stay flat:
  * random direction of equal norm  (rules out "any layer-12 nudge does this"),
  * a shared / plain feature (rel-norm~0.5, low reasoning-fraction).

A neutral continuation is scored alongside to separate "induces reasoning" from
"inflates every continuation". Also emits a small greedy-generation demo.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_diff.causal_steer import add_direction
from model_diff.crosscoder import load_crosscoder

MODEL_ID = "allenai/OLMo-2-0425-1B-DPO"          # steer the PRE-RL model
LAYER_MODULE = 11                                 # layers[11].output == hidden_states[12]
COEFS = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0]
REASON_CONT = " Let's think step by step."
NEUTRAL_CONT = " It was a calm and pleasant afternoon."

# markers that a plain-text continuation has tipped into math/reasoning mode
REASON_MARKERS = ["let's think", "step by step", "the answer is", "how many", "how much",
                  "calculate", "we need to", "first,", "multiply", "divide", " total",
                  "= ", " equals ", "number of", "per "]


def has_reasoning(text: str) -> bool:
    t = text.lower()
    if any(m in t for m in REASON_MARKERS):
        return True
    # arithmetic pattern: digit then operator then digit (e.g. "3 x 4", "12 - 5")
    import re
    return bool(re.search(r"\d\s*[-+x*/=]\s*\d", t))


def is_coherent(text: str) -> bool:
    """Reject degenerate repetition (e.g. 'minds of minds of minds')."""
    words = text.lower().split()
    if len(words) < 4:
        return True
    top = max(words.count(w) for w in set(words))
    return top / len(words) < 0.34

PLAIN_PROMPTS = [
    "The old library stood at the corner of the street",
    "She poured a cup of coffee and looked out the window",
    "The documentary explored the early history of jazz music",
    "After the rain stopped, the children went outside",
    "He folded the letter carefully and placed it in the drawer",
    "The garden was full of roses in the late spring",
    "They walked along the beach as the sun began to set",
    "The museum's new exhibit featured paintings from the 1800s",
    "A gentle breeze moved through the tall summer grass",
    "The train arrived at the station a few minutes late",
    "Her grandmother told stories about the old village",
    "The bakery on Main Street smelled of fresh bread",
]


def add_hook(model, direction: torch.Tensor, coef: float):
    """Clamp the feature ON: add coef * direction to the residual at the collection layer."""
    return add_direction(model, LAYER_MODULE, coef * direction)


@torch.no_grad()
def cont_logprob(model, tok, prompt: str, cont: str, device) -> float:
    """Sum log P(continuation tokens | prompt) under the (possibly hooked) model."""
    p_ids = tok(prompt).input_ids
    c_ids = tok(cont, add_special_tokens=False).input_ids
    ids = torch.tensor([p_ids + c_ids], device=device)
    logits = model(ids).logits[0]                       # (T, V)
    logp = torch.log_softmax(logits, dim=-1)
    total = 0.0
    for k, tid in enumerate(c_ids):                     # predict c_ids[k] from position len(p)+k-1
        total += logp[len(p_ids) + k - 1, tid].item()
    return total


@torch.no_grad()
def _greedy(model, tok, direction, device, coef, prompt, n=24):
    h = add_hook(model, direction, coef)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    h.remove()
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")


@torch.no_grad()
def dose_response(model, tok, direction, device, label):
    """Primary metric: reasoning-rate over greedy generations on PLAIN prompts (with a
    coherence gate). Secondary: log-prob specificity of a reasoning vs neutral continuation."""
    print(f"\n[{label}]  coef | reason_rate coherent%  (coherent-only reason_rate) | spec(logp)")
    out = []
    for coef in COEFS:
        gens = [_greedy(model, tok, direction, device, coef, p) for p in PLAIN_PROMPTS]
        coh = [is_coherent(g) for g in gens]
        reason = [has_reasoning(g) for g in gens]
        rr = float(np.mean(reason))
        coh_rate = float(np.mean(coh))
        rr_coh = float(np.mean([r for r, c in zip(reason, coh) if c])) if any(coh) else 0.0
        h = add_hook(model, direction, coef)
        r = np.mean([cont_logprob(model, tok, p, REASON_CONT, device) for p in PLAIN_PROMPTS])
        n = np.mean([cont_logprob(model, tok, p, NEUTRAL_CONT, device) for p in PLAIN_PROMPTS])
        h.remove()
        if coef == COEFS[0]:
            base_r, base_n = float(r), float(n)
        spec = (float(r) - base_r) - (float(n) - base_n)
        print(f"        {coef:5.0f} |   {rr:4.2f}      {coh_rate:4.2f}         {rr_coh:4.2f}         | {spec:+6.2f}")
        out.append({"coef": coef, "reason_rate": rr, "coherent_rate": coh_rate,
                    "reason_rate_coherent": rr_coh, "logp_specificity": spec})
    return out


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device).eval()
    cc = load_crosscoder(k=64)

    # pick features from the analysis summary
    summ = json.loads(Path("results/crosscoder_when_to_reason_summary.json").read_text())
    # primary target: a top RL-leaning reasoning feature (6884 = "How many...? Let's think")
    TARGET = 6884
    rel = cc.relative_norms().numpy()
    dec = cc.decoders[1].weight.detach()                 # (d_model, d_hidden) RLVR1 decoder
    # shared/plain control: live feature with rel~0.5 but plain — reuse mid group idea:
    # find one with |rel-0.5|<0.003 and it fires a lot but on plain text. Use a fixed pick.
    SHARED = int(np.argmin(np.abs(rel - 0.5)))           # most perfectly-shared feature

    target_dir = dec[:, TARGET]
    tnorm = target_dir.norm()
    shared_dir = dec[:, SHARED] / (dec[:, SHARED].norm() + 1e-9) * tnorm   # equal-norm control
    torch.manual_seed(0)
    rand_dir = torch.randn_like(target_dir)
    rand_dir = rand_dir / rand_dir.norm() * tnorm                          # equal-norm control

    print(f"target feature {TARGET} (rel {rel[TARGET]:.3f}) | shared control {SHARED} (rel {rel[SHARED]:.3f})")
    print(f"direction norms: target {target_dir.norm():.3f}  shared {shared_dir.norm():.3f}  rand {rand_dir.norm():.3f}")

    results = {
        "target_feature": TARGET, "shared_feature": SHARED,
        "dose_response": {
            "target": dose_response(model, tok, target_dir, device, f"TARGET feat {TARGET}"),
            "random": dose_response(model, tok, rand_dir, device, "RANDOM dir (control)"),
            "shared": dose_response(model, tok, shared_dir, device, f"SHARED feat {SHARED} (control)"),
        },
    }

    print("\n=== greedy generation demo (plain prompt, target feature, coef=12) ===")
    demos = []
    for p in PLAIN_PROMPTS[:4]:
        g0 = _greedy(model, tok, target_dir, device, 0.0, p)
        g1 = _greedy(model, tok, target_dir, device, 12.0, p)
        print(f"\nprompt: {p!r}\n  coef=0 : {g0!r}\n  coef=12: {g1!r}")
        demos.append({"prompt": p, "coef0": g0, "coef12": g1})
    results["gen_demo"] = demos

    Path("results").mkdir(exist_ok=True)
    Path("results/steer_single_feature.json").write_text(json.dumps(results, indent=2))
    print("\nwrote results/steer_single_feature.json")


if __name__ == "__main__":
    main()

# Chapter 1 findings — Activation / weight diff (base→SFT→DPO→**RLVR1**)

Model: OLMo-2-0425-1B staged checkpoints. Diff of interest: **DPO → RLVR1** (isolates RL/GRPO).
Runs on 1 Mac (M4 Pro, MPS, fp32 forward passes). Raw numbers: `activation_diff_findings.json`.
Scripts: `scripts/01`–`04`.

## Robust results

1. **RL is a tiny weight edit — ~500× smaller than SFT+DPO.**
   Weight-delta relative norm: `DPO→RLVR1 ≈ 0.002` (0.2%) vs `base→RLVR1 ≈ 1.1` (110%).
   RL barely moves the weights compared to the earlier post-training stages.

2. **bf16 precision wall (methodological finding).**
   DPO & RLVR1 are stored bf16 (base is fp32). bf16 rel precision ≈ 0.4%, and RL's weight
   change (0.2%) is *at* that floor. Proof: rounding the fp32 base to bf16 and back — changing
   *nothing* — reproduces the SAME high rank (~0.66–0.93) and SAME rel-norm (~0.0017) as the
   "RL delta". ⇒ **weight-space rank of the RL hop is UNMEASURABLE from the released ckpts.**
   (Larger hops base→SFT, SFT→DPO sit far above the floor and remain measurable.)

3. **RL's representational change concentrates on reasoning — 2.3× (scale-controlled).**
   Per-token relative change ‖Δ‖/‖act‖, avg over layers ≥8: **reasoning 6.0% vs plain 2.6%**.
   Controlling for activation scale rules out "reasoning text just has bigger activations".
   Direct evidence for the "edits *when* it reasons" thesis (input-selectivity).
   Caveat: reasoning=GSM8K vs plain=WikiText differ in domain too; RLVR trained on math/
   verifiable rewards — so this is "RL changes the text it was trained to reason on more",
   which is on-thesis but not a pure reasoning-vs-not contrast.

4. **The change grows with depth**; embeddings ~untouched (rel change 0.04%), rising to
   ~7.6% at the final layer. Consistent with RL adjusting high-level/output behavior.

5. **At the representation level the change is NOT low-rank — it is fully distributed.**
   Delta effective rank (~1000) *exceeds* the representation's own effective rank (~680):
   the change is spread more evenly across directions than the signal it edits.
   ⚠ This does NOT cleanly test the low-rank **weight** claim: activation-delta rank is
   downstream of the weights and inflated by depth + nonlinearities, so a low-rank weight
   edit could still yield a high-rank activation delta. Rank is a weak lens here.

## Verdict on the thesis (so far)

- **Claim 1 (low-rank):** not supported by what we can measure. Weight rank is precision-
  blocked; activation change is broadly distributed (but that's a confounded proxy). Rank is
  demoted to a caveated secondary result.
- **Claim 2 (when-to-reason):** alive and encouraging — the change is input-selective toward
  reasoning (2.3×). The **crosscoder feature diff** is the proper next test.

## Next chapter
Train a crosscoder on DPO+RLVR1 activations → identify which *features* RL up-weights
(the "when-to-reason" taxonomy), then causal steering. Precision-safe (activation-level).

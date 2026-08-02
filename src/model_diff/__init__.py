"""model_diff — a small, reusable toolkit for mechanistically diffing two checkpoints.

Built for the *rl-reasoning-diff* study (what an RL step changes inside a reasoning model),
but the pieces are checkpoint-agnostic.

Modules
-------
device          : pick device / dtype (mps · cuda · cpu), fp32 for clean deltas.
corpora         : reasoning (GSM8K) vs plain (WikiText) prompt sets + regime labels.
activation_diff : per-layer residual collection; effective rank + sparsity of a delta.
crosscoder      : load a trained crosscoder, per-model decoder-norm split, verify gate.
causal_steer    : forward-hook primitives to add/ablate a direction in the residual stream.
amplification   : Goodfire-style model-diff amplification (a small standalone utility).
"""

__version__ = "0.1.0"

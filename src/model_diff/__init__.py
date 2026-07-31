"""model-diff: mechanistic diff of RL post-training on open reasoning-model checkpoints.

Thesis: GRPO up-weights pre-existing "when-to-reason" features and is approximately
low-rank in feature space (edits *when* the model reasons, not *how*).

Modules
-------
amplification    : Goodfire-style Model Diff Amplification (warm-up).
activation_diff  : per-layer base->RL activation delta; effective rank + sparsity.
sae_feature_diff : which SAE features change between base and RL checkpoints.
causal_steer     : steer/ablate top-changed features to add/remove the behavior.
"""

__version__ = "0.0.1"

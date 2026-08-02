"""Pull the OLMo-2-1B stage checkpoints for the zero-training diff.

The whole point of Project 1's core is that Ai2 released the *staged* checkpoints
(base -> SFT -> DPO -> RLVR), so you can diff base vs RL WITHOUT training anything.

Repo ids confirmed against huggingface.co/allenai (all return 200):
    base    allenai/OLMo-2-0425-1B          the pretrained base
    sft     allenai/OLMo-2-0425-1B-SFT      + supervised finetuning
    dpo     allenai/OLMo-2-0425-1B-DPO      + preference optimization
    rlvr    allenai/OLMo-2-0425-1B-RLVR1    + RL with verifiable rewards  <- the RL stage
    instruct allenai/OLMo-2-0425-1B-Instruct final released post-trained model

Which hops we diff (see CLAUDE.md):
    DPO -> RLVR1   = what RL/GRPO *specifically* did   <- the headline diff
    base -> RLVR1  = all post-training combined (context baseline; expected large)
    base->SFT, SFT->DPO = the earlier hops (expected higher-rank than the RL hop)
"""
from huggingface_hub import snapshot_download

CHECKPOINTS = {
    "base": "allenai/OLMo-2-0425-1B",
    "sft":  "allenai/OLMo-2-0425-1B-SFT",
    "dpo":  "allenai/OLMo-2-0425-1B-DPO",
    "rlvr": "allenai/OLMo-2-0425-1B-RLVR1",
    "instruct": "allenai/OLMo-2-0425-1B-Instruct",
}

if __name__ == "__main__":
    for stage, repo in CHECKPOINTS.items():
        print(f"downloading [{stage}] {repo} ...")
        path = snapshot_download(repo_id=repo)
        print(f"  -> {path}")
    print("done. (If a repo id 404s, fix it in CHECKPOINTS above.)")

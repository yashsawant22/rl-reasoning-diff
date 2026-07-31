"""Pull the OLMo-2-1B stage checkpoints for the zero-training diff.

The whole point of Project 1's core is that Ai2 released the *staged* checkpoints
(base -> SFT -> DPO -> RLVR), so you can diff base vs RL WITHOUT training anything.

TODO(you): verify the exact HF repo ids on https://huggingface.co/allenai before the
first run — Ai2's naming has changed across releases. Fill CHECKPOINTS below.
"""
from huggingface_hub import snapshot_download

# TODO: confirm these exact ids on huggingface.co/allenai (placeholders).
CHECKPOINTS = {
    "base": "allenai/OLMo-2-0425-1B",
    # "sft":  "allenai/OLMo-2-0425-1B-SFT",
    # "dpo":  "allenai/OLMo-2-0425-1B-DPO",
    "rlvr": "allenai/OLMo-2-0425-1B-Instruct",   # RLVR-final; confirm this is the RL stage
}

if __name__ == "__main__":
    for stage, repo in CHECKPOINTS.items():
        print(f"downloading [{stage}] {repo} ...")
        snapshot_download(repo_id=repo)
    print("done. (If a repo id 404s, fix it in CHECKPOINTS above.)")

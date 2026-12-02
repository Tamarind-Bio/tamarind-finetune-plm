"""Bake the ESM-2 base models into the Hugging Face cache at image build time.

A custom-tool pod has no network, so every base model must already be in the image (build has network, run does not).
Each model is pinned to a revision, and `refs/main` is written so `from_pretrained("facebook/esm2_...")` resolves offline.

    HF_HOME=/opt/hf python bake_models.py            # all four, as the Dockerfile does
    python bake_models.py facebook/esm2_t6_8M_UR50D  # a subset (the tests bake only the 8M model)
"""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

# repo id -> pinned commit (all MIT, per the model cards)
MODELS = {
    "facebook/esm2_t6_8M_UR50D": "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
    "facebook/esm2_t12_35M_UR50D": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    "facebook/esm2_t30_150M_UR50D": "a695f6045e2e32885fa60af20c13cb35398ce30c",
    "facebook/esm2_t33_650M_UR50D": "08e4846e537177426273712802403f7ba8261b6c",
}


def bake(repos=None):
    for repo, revision in MODELS.items():
        if repos and repo not in repos:
            continue
        snapshot = Path(snapshot_download(repo_id=repo, revision=revision,
                                          allow_patterns=["*.json", "*.txt", "*.safetensors"]))
        # snapshot_download by commit does not write refs/main, which an offline from_pretrained(repo) reads.
        refs = snapshot.parents[1] / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(revision)
        print(f"baked {repo} @ {revision[:8]} -> {snapshot}")


def verify(repos=None):
    """Load each baked model with no network, exactly as a run does."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    for repo in MODELS:
        if repos and repo not in repos:
            continue
        AutoTokenizer.from_pretrained(repo, local_files_only=True)
        AutoModelForSequenceClassification.from_pretrained(repo, num_labels=1, local_files_only=True, use_safetensors=True)
        print(f"verified offline load of {repo}")


if __name__ == "__main__":
    selected = sys.argv[1:] or None
    bake(selected)
    verify(selected)

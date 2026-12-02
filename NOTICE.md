# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

There is no LICENSE file: the code is Tamarind's own Hugging Face Trainer and PEFT implementation of a CC-BY-4.0 recipe, so there is no upstream software licence to copy. Open for Kyle. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| Training recipe: Schmirler et al. (RSchmirler/data-repo_plm-finetune-eval) | CC-BY-4.0 (attribution required) | https://github.com/RSchmirler/data-repo_plm-finetune-eval | this code is Tamarind's own Hugging Face Trainer and PEFT implementation of the recipe |
| ESM-2 weights (esm2_t6_8M_UR50D, esm2_t12_35M_UR50D, esm2_t30_150M_UR50D, esm2_t33_650M_UR50D) | MIT (model cards) | https://huggingface.co/facebook | weights; not stored in this repository, pinned by commit in `bake_models.py` |
| `plm_utils.py` | written by Tamarind | tamarind-utils @ 902329d6f |  |

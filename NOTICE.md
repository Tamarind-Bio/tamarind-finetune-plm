# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the work this tool follows, a verbatim copy of `third_party/Schmirler-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| Source code of the recipe: Schmirler et al. (RSchmirler/data-repo_plm-finetune-eval) | MIT, Copyright 2024 Robert Schmirler and others (`MIT-LICENSE.txt` in that repository) | https://github.com/RSchmirler/data-repo_plm-finetune-eval | licence text in `third_party/Schmirler-LICENSE-MIT.txt`; this code is Tamarind's own Hugging Face Trainer and PEFT implementation of the recipe |
| Data of that repository | CC-BY-4.0 (attribution required) | https://github.com/RSchmirler/data-repo_plm-finetune-eval | none of it is stored in this repository |
| ESM-2 weights (esm2_t6_8M_UR50D, esm2_t12_35M_UR50D, esm2_t30_150M_UR50D, esm2_t33_650M_UR50D) | MIT (model cards) | https://huggingface.co/facebook | weights; not stored in this repository, pinned by commit in `bake_models.py` |
| `plm_utils.py` | written by Tamarind | tamarind-utils @ 902329d6f |  |

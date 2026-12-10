# ESM Property Prediction (finetune)

Finetune an [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D) protein language model on your own sequences and
one property (a number or a category), watch the loss and validation curves live, compare runs in **Experiments**, and
run the trained model on new sequences. This is the open-source version of Tamarind's *ESM Property Prediction* tool:
fork it to change the training.

## What it trains

A pretrained ESM-2 model with a small prediction head. Three training modes:

| Training mode | What is trained | Notes |
|---|---|---|
| Schmirler LoRA (default) | a small set of extra weights (LoRA r=4, mean-pooled head) | fast, light on memory; the recipe of Schmirler, Heinzinger and Rost, Nat Commun 15:7407 (2024) |
| ESMC LoRA | LoRA r=8, `<cls>`-pooled head | same cost, often slightly more accurate |
| Full | every weight | slower, more GPU memory; use a learning rate near 2e-5 |

You provide a CSV with a sequence column and a property column, pick `regression` (a number, such as binding affinity) or
`classification` (a category), and a base model: ESM-2 8M, 35M, 150M or 650M parameters.

### Inputs

| Input | Meaning |
|---|---|
| Data Type (`dataType`) | `regression` or `classification` |
| Training Data (`csvFile`) | a CSV, comma- or tab-separated, one row per sequence |
| Sequence Column (`sequenceColumn`) | name of the sequence column, default `sequence` |
| Property Column (`propertyColumn`) | name of the column to predict, default `label` |

### Hyperparameters

`esmModel`, `trainingMode`, `epochs` (20), `learningRate` (3e-4), `batchSize` (1), `gradientAccumulation` (8),
`valBatchSize` (16), `dropout` (0.0), `seed` (42), `mixedPrecision` (true), `loraRank` (blank = the mode's default),
`useClassWeights` (false, classification only), `earlyStoppingPatience` (5). The numbers and the two dropdowns
(`esmModel`, `trainingMode`) are sweep axes in Experiments; the two on/off switches are not.

The seed also seeds the train / validation / test split, so a sweep over `seed` changes the held-out rows and the runs are
then not scored on the same data; sweep the other settings to compare runs fairly.

## What it reports

- **Live curves**: `train/loss` about ten times per epoch, and `val/loss`, `val/score`, `val/spearmanr`, `val/pearsonr`,
  `val/mae`, `val/rmse` (regression) or `val/accuracy`, `val/balanced_accuracy`, `val/mcc`, `val/f1_macro` (classification)
  after every epoch. `val/score` is Spearman for regression and balanced accuracy for classification, the metric the best
  epoch is chosen by, so it is the objective for both tasks.
- **Best checkpoint**: the epoch with the best `val/score` is registered as the model.
- **Held-out test scores**, in your original units, logged at the best epoch's step: `test/spearman`, `test/pearson`,
  `test/mae`, `test/rmse` (regression) or `test/accuracy`, `test/balanced_accuracy`, `test/mcc`, `test/f1_macro`, plus
  `test/score`. Regression runs also write `test_predictions.csv`.
- **Datasets**: a fingerprint and a row count for the train, validation and test sets (never the rows).

The data is deduplicated by sequence (first occurrence kept), split 70 / 15 / 15 (stratified for classification), and
regression targets are z-scored with the training statistics. With fewer than 20 unique sequences it falls back to an
80 / 20 train / validation split with no test set.

## Serving the model

`predictor.py` runs a trained model: give it a CSV of sequences and the column name; it returns one row per sequence in
`predictions.csv` with `sequence` and `predicted` (regression: your original units; classification: the winning class index),
and for classification a `Predicted Class` and one raw-logit column per class. It needs nothing but the model's own weights
directory; everything it used to read from a database row is in `run_metadata.json` next to `model.pth`.

## Differences from the built-in Tamarind tool

Only what the platform forces or what tracking needs:

- **Two settings are renamed**: the base model choice `baseModel` is now `esmModel`, and the data type `task` is now `dataType`. The platform reserves the names `model`, `modelId`, `baseModel`, `trainingJob` and `task` for attaching a finetuned model to a job, and refuses a tool with a predictor whose inputs or hyperparameters use them.
- **Base models**: ESM-2 8M, 35M, 150M and 650M. The built-in also offers ESM-2 3B, ProtT5-XL and ProstT5; their weights are
  not baked into this image yet. The T5 code paths are kept but cannot be reached from the form.
- **DeepSpeed is not offered.** In the built-in tool the option referenced a `ds_config` that is not defined in the module that
  uses it, so turning it on failed.
- **Training loss is logged about ten times per epoch** (once per epoch in the built-in) so the live curve has points to draw.
  Evaluation, checkpoint selection and everything that affects the trained model are unchanged.
- **Runs are limited to 24 hours** (the built-in had no limit).
- **Inputs**: the sequence and property columns are text fields (the built-in showed a picker over your CSV header); the LoRA
  rank and class-weight fields are always visible (the built-in hid them depending on the mode and task).
- **Classification output**: adds `predicted` (the class index) to the per-class logit columns, because a predictor declares
  fixed output columns. The dummy `label` column and the leftover index column of the built-in are dropped.
- **Prediction reads rare residues as training does.** Training rewrites `O`, `B`, `U`, `Z` and `J` to `X` before the model sees a
  sequence; the built-in inference did not, so the same sequence could score differently when served. This tool applies the
  same rewrite when predicting (the `sequence` column of the output still shows your own sequence).
- **Duplicates are found after the residue rewrite.** Two sequences that differ only by `O`, `B`, `U`, `Z` or `J` versus `X` are
  the same input to the model, so the built-in's raw-text comparison could put one in the training set and one in the
  validation or test set. Here they count as duplicates (the first is kept) before the split. The same goes for sequences longer
  than 1022 tokens, which the model truncates: two that differ only after token 1022 are the same input to it. Duplicates are
  decided on what the ESM tokenizer actually reads: every run of unreadable characters (digits, `*`, a non-ASCII letter) is one
  unknown token whatever it is spelled, and whitespace is dropped.
- **Every class stays in the training set.** When a rare class cannot be split with stratification, the fallback split could put
  all of it in validation or test, leaving the model with a class it never trained on; here such a class gets a row swapped into
  training (split sizes do not change).
- **Class names and sequences are read literally.** A classification label such as `NA`, `None` or `null`, or a sequence `NA`, is
  kept (the built-in treated them as missing and silently dropped the row). Class names are read as typed, so `001` and `1` stay
  two classes (the built-in read the column as numbers and merged them). Empty cells are still missing, and in a regression
  target column `NA`, `N/A` and the like still mean a missing value, as before.
- **Lowercase residues are read as uppercase.** The model's vocabulary is uppercase, and the built-in turned a whole lowercase
  run into one unknown token, so a lowercase upload trained on inputs that were all the same. Here `acde` is read as `ACDE`,
  in training, in the duplicate check and when predicting (the output still shows your own spelling). ASCII letters only.
- **Property values whose squares overflow are refused.** A regression column holding a value beyond 1e100 in magnitude, or an
  outlier that is beyond 1e100 once standardised with the training mean and spread, stops the run with a message before any
  model loads. Such values overflowed the mean, the spread or the squared error (the built-in trained on NaN or all-zero labels
  and reported infinite or missing scores).
- **Reserved output columns.** A classification class named `sequence`, `predicted` or `Predicted Class` gets its logit column
  prefixed `logit_`, so it cannot overwrite those columns.
- **Regression runs where Spearman is undefined.** With 3 to 5 unique sequences the validation set is a single row, a constant
  target column makes every validation label equal, and a model can predict a constant: Spearman is undefined in all three, so the
  best epoch is chosen by the negative RMSE instead (a finite score); every other case is chosen exactly as in the built-in.
- **Not carried over**: the optional embeddings export and the training-history PNG.
- A trained model's weights directory holds `model.pth` and `run_metadata.json`.

## Upstream and licences

- Training recipe: [Schmirler et al. 2024](https://github.com/RSchmirler/data-repo_plm-finetune-eval) (CC-BY-4.0); this code is Tamarind's
  own Hugging Face `Trainer` + PEFT implementation of it.
- Base models: `facebook/esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D` (MIT per the model cards),
  pinned by commit in [`bake_models.py`](bake_models.py).
- `plm_utils.py` is vendored from Tamarind's `tamarind-utils` (commit `902329d6f`); its header lists the few edits.

## Develop locally (CPU, no Docker)

```bash
# Fast unit tests for the data preparation (no model needed)
uv run --python 3.12 --with pytest --with pandas --with scikit-learn --with "numpy<2" --with scipy pytest tests/test_data_prep.py -q

# The real path: trains ESM-2 8M on CPU, checks what it reports, then serves the checkpoint (needs torch and network once)
uv run --python 3.12 --with pytest --with torch==2.4.1 --with "numpy<2" --with transformers==4.46.2 --with tokenizers==0.20.3 \
  --with huggingface-hub==0.26.2 --with peft==0.13.2 --with accelerate==1.1.1 --with datasets==3.1.0 --with pyarrow==18.1.0 --with sentencepiece==0.2.0 \
  --with scipy --with "scikit-learn==1.5.2" --with pandas --with tqdm \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz \
  pytest tests/test_smoke.py -q -s

# Check any run directory against what the Tamarind platform reads
python dev/check_conformance.py tamarind_run --objective val/score:max --require-file model.pth --require-file run_metadata.json --source train.py predictor.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across Tamarind's finetuning repos and identical in each.

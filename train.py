"""ESM property prediction: finetune an ESM-2 model (LoRA or full) on your own sequences + one property.

Port of the built-in Tamarind plm-finetune tool (tamarind-utils @ 902329d6f, run_scripts/run_plm-finetune.py), reporting
through the Tamarind finetuning SDK: hyperparameters, live loss and validation curves, best-checkpoint registration, which
rows were trained / validated / tested on, and the held-out test scores. The trained model is served by predictor.py.

Run it:  python train.py   (the platform sets the inputs and hyperparameters; locally set them as environment variables).
"""

import datetime
import glob
import os
import shutil
from pathlib import Path

import numpy as np
import tamarind as tm
import torch

import tm_track
from data_prep import TamarindInputError, load_table, prepare, selection_score
from plm_utils import _METHOD_PRESETS, CHECKPOINT_DIR, _normalize_method, _resolve_method, save_model, train_per_protein

METADATA_FILE = "run_metadata.json"


def _input_csv() -> Path:
    """The uploaded CSV: the input's value is its name (or path); custom-tool files are staged under /app/inputs."""
    name = os.environ.get("csvFile", "")
    for candidate in (name, f"/app/inputs/{name}"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    found = sorted(glob.glob("/app/inputs/**/*.csv", recursive=True))
    if not found:
        raise TamarindInputError("No training CSV: upload one as the 'Training Data' input.")
    return Path(found[0])


def _test_metrics(trainer, test_set, prep, task):
    """Held-out scores in the user's ORIGINAL units (regression predictions come out z-scored)."""
    from scipy import stats
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

    out = trainer.predict(test_set)
    preds = np.asarray(out.predictions)
    labels = np.asarray(out.label_ids)
    if task == "regression":
        preds_orig = preds.ravel() * prep.target_std + prep.target_mean
        labels_orig = labels.ravel() * prep.target_std + prep.target_mean
        metrics = {
            "test_spearman": float(stats.spearmanr(preds_orig, labels_orig).correlation),
            "test_pearson": float(stats.pearsonr(preds_orig, labels_orig).statistic),
            "test_mae": float(np.mean(np.abs(preds_orig - labels_orig))),
            "test_rmse": float(np.sqrt(np.mean((preds_orig - labels_orig) ** 2))),
        }
        # Spearman, or the negative RMSE (original units) when it is undefined (constant held-out labels or predictions),
        # so test/score and its plot exist for every run: the same rule that picks the best epoch.
        metrics["test_score"] = selection_score(metrics["test_spearman"], preds_orig, labels_orig)
        return metrics, preds_orig, labels_orig
    pred_ids = np.argmax(preds, axis=1)
    metrics = {
        "test_accuracy": float(accuracy_score(labels, pred_ids)),
        "test_balanced_accuracy": float(balanced_accuracy_score(labels, pred_ids)),
        "test_mcc": float(matthews_corrcoef(labels, pred_ids)),
        "test_f1_macro": float(f1_score(labels, pred_ids, average="macro", zero_division=0)),
    }
    metrics["test_score"] = metrics["test_balanced_accuracy"]
    return metrics, pred_ids, labels


def _best_step(history):
    """The global step of the best validation score: the checkpoint the platform registers."""
    scored = [e for e in history if isinstance(e, dict) and isinstance(e.get("eval_score"), (int, float))
              and e["eval_score"] == e["eval_score"]]
    if not scored:
        return None
    return int(max(scored, key=lambda e: e["eval_score"])["step"])


def _restored_step(state):
    """The step of the model the Trainer holds after training (it reloads its best epoch at the end)."""
    step = getattr(state, "best_global_step", None)
    if step is None and getattr(state, "best_model_checkpoint", None):
        step = int(str(state.best_model_checkpoint).rsplit("-", 1)[-1])
    return step


@tm.training_run(
    gpu="L40S",
    memory="24Gi",
    cpu=3,
    timeout_hours=24,
    hyperparameters={
        "esmModel": tm.Choice(
            "facebook/esm2_t33_650M_UR50D",
            ["facebook/esm2_t6_8M_UR50D", "facebook/esm2_t12_35M_UR50D",
             "facebook/esm2_t30_150M_UR50D", "facebook/esm2_t33_650M_UR50D"],
            display_name="Base Model", description="ESM-2 model to finetune",
        ),
        "trainingMode": tm.Choice(
            "Schmirler LoRA", ["Full", "Schmirler LoRA", "ESMC LoRA"],
            display_name="Training Mode",
            description="Schmirler LoRA trains a small set of extra weights (fast, light). ESMC LoRA: same cost, often "
                        "slightly more accurate. Full trains the whole model (slower, more GPU memory, use a lower learning rate).",
        ),
        "epochs": tm.Int(20, 1, 1000, display_name="Epochs", description="Number of passes over the training data"),
        "learningRate": tm.Float(3e-4, 1e-7, 1.0, display_name="Learning Rate",
                                 description="3e-4 works well for LoRA. For Full training, use about 2e-5."),
        "batchSize": tm.Int(1, 1, 256, display_name="Batch Size", description="Sequences per training step"),
        "gradientAccumulation": tm.Int(8, 1, 256, display_name="Gradient Accumulation Steps",
                                       description="Steps combined before each update. Batch Size x this is the effective batch size."),
        "valBatchSize": tm.Int(16, 1, 256, display_name="Validation Batch Size"),
        "dropout": tm.Float(0.0, 0.0, 1.0, display_name="Dropout Rate",
                            description="Dropout on the prediction layer. Try 0.1 to 0.3 if the model overfits."),
        "seed": tm.Int(42, 0, 2147483647, display_name="Random Seed",
                       description="Seeds training AND the train/validation/test split, so sweeping it changes the held-out rows."),
        "mixedPrecision": tm.Bool(True, display_name="Mixed Precision Training"),
        "loraRank": tm.Int(None, 1, 256, display_name="LoRA Rank (advanced)",
                           description="Optional. Leave blank for the mode's default. Ignored for Full training.",
                           conditionals=[{"otherSettingName": "trainingMode", "checkType": "not-equals", "otherSettingValue": "Full"}]),
        "useClassWeights": tm.Bool(False, display_name="Balanced Class Weights",
                                   description="Classification only. Gives rarer classes more weight.",
                                   conditionals=[{"otherSettingName": "dataType", "checkType": "equals", "otherSettingValue": "classification"}]),
        "earlyStoppingPatience": tm.Int(5, 1, 1000, display_name="Early Stopping Patience",
                                        description="Stop if validation does not improve for this many epochs. Set equal to Epochs to turn off."),
    },
    objective=("val/score", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/score"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/score"},
        {"type": "distribution", "metric": "test/score"},
        {"type": "scatter", "metric": "val/score", "x": "learningRate"},
    ],
)
def main():
    hp = tm.hyperparameters()
    task = os.environ.get("dataType") or "regression"
    sequence_column = os.environ.get("sequenceColumn") or "sequence"
    property_column = os.environ.get("propertyColumn") or "label"
    base_model = hp["esmModel"]
    tm.base_model(base_model)

    table = load_table(_input_csv(), sequence_column, property_column, task)
    prep = prepare(table, sequence_column, property_column, task, seed=hp["seed"], use_class_weights=hp["useClassWeights"])

    # Which rows each split holds (a fingerprint and a count, never the rows). Before train_per_protein, which rewrites
    # the sequence column in place for the model's tokenizer.
    for role, frame in (("train", prep.train), ("validation", prep.valid), ("test", prep.test)):
        if frame is not None:
            tm_track.log_dataset_safe(frame, role=role, key="sequence")
    test_sequences = prep.test["sequence"].tolist() if prep.test is not None else []

    # "Full" | "Schmirler LoRA" | "ESMC LoRA" -> method preset and LoRA-vs-full.
    training_mode = _normalize_method(hp["trainingMode"])
    full_model_training = training_mode == "full"
    method = training_mode if training_mode in _METHOD_PRESETS else "schmirler"
    lora_r_override = hp.get("loraRank")

    # Record the values actually trained (not the form's seeds): inference rebuilds the adapter from these.
    resolved_lora_r = resolved_lora_alpha = None
    if not full_model_training:
        resolved_lora_r, resolved_lora_alpha, _, _ = _resolve_method(method, lora_r_override=lora_r_override)

    metadata = {
        "runVersion": 2,
        "baseModel": base_model,
        "method": method,
        "trainingMode": "Full" if full_model_training else "LoRA",
        "loraRank": resolved_lora_r,
        "loraAlpha": resolved_lora_alpha,
        "targetMean": prep.target_mean,
        "targetStd": prep.target_std,
        "classWeights": prep.class_weights,
        "task": task,
        "trainSize": len(prep.train),
        "valSize": len(prep.valid),
        "testSize": len(prep.test) if prep.test is not None else 0,
        "duplicatesDropped": prep.duplicates_dropped,
        "splitKind": prep.split_kind,
        "classes": prep.classes,
        "hyperparameters": hp,
        "trainedAt": datetime.datetime.now(datetime.UTC).isoformat(),
    }

    def save_into(model, tokenizer, path):
        """A complete, loadable checkpoint: the trained weights and the metadata the predictor needs, in ONE directory."""
        save_model(model, os.path.join(path, "model.pth"))
        tm_track.write_sidecar(path, metadata, METADATA_FILE)

    callback = tm_track.hf_callback(objective=("val/score", "max"), save_fn=save_into)

    print(f"[plm-finetune] base={base_model} task={task} method={method} "
          f"trainingMode={metadata['trainingMode']} lr={hp['learningRate']} batch={hp['batchSize']} "
          f"accum={hp['gradientAccumulation']} seed={hp['seed']}", flush=True)
    class_weights = torch.tensor(prep.class_weights, dtype=torch.float32) if prep.class_weights else None

    _tokenizer, model, trainer, test_set = train_per_protein(
        base_model,
        prep.train,
        prep.valid,
        test_df=prep.test,
        num_labels=prep.num_labels,
        batch=hp["batchSize"],
        accum=hp["gradientAccumulation"],
        val_batch=hp["valBatchSize"],
        epochs=hp["epochs"],
        lr=hp["learningRate"],
        seed=hp["seed"],
        deepspeed=False,
        mixed=hp["mixedPrecision"],
        full=full_model_training,
        dropout=hp["dropout"],
        method=method,
        lora_r=lora_r_override,
        lora_alpha=None,
        class_weights=class_weights,
        early_stopping_patience=hp["earlyStoppingPatience"],
        extra_callbacks=[callback],
    )

    best_step = _best_step(trainer.state.log_history)
    restored_step = _restored_step(trainer.state)
    print(f"[plm-finetune] best epoch by val/score: step {best_step}; the model held after training is step {restored_step}",
          flush=True)
    if restored_step is not None:
        tm.log({"final/restored_step": float(restored_step)})  # must equal the registered checkpoint's step
    if test_set is not None:
        scores, preds, labels = _test_metrics(trainer, test_set, prep, task)
        print(f"[plm-finetune] TEST metrics: {scores}", flush=True)
        # At the best checkpoint's step, so the registered model carries them (a step-less line would not).
        tm_track.log_final({k.replace("test_", "test/", 1): v for k, v in scores.items()}, best_step)
        if task == "regression":
            import pandas as pd

            pd.DataFrame({"sequence": test_sequences, "label": labels, "predicted": preds}).to_csv(
                tm.run_dir() / "test_predictions.csv", index=False)
    else:
        print("[plm-finetune] no held-out test split (fewer than 20 unique sequences): reporting validation only", flush=True)

    # With no checkpoint recorded (no evaluation ran) the platform registers the artifact directory instead.
    if not (tm.run_dir() / "checkpoints.jsonl").exists():
        artifact = tm.artifact_dir()
        save_model(model, os.path.join(artifact, "model.pth"))
        tm_track.write_sidecar(artifact, metadata, METADATA_FILE)

    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()

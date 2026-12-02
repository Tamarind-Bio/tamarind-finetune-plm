"""CPU smoke: the REAL training and prediction path on the real ESM-2 8M model, then the platform's conformance checks.

Needs torch, transformers, peft and network access to Hugging Face once (to bake the 8M model into a temp cache; after
that every subprocess runs offline, like the platform). Skipped when torch is not installed or the model cannot be baked.
Fixtures are generated here; nothing is committed.
"""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

ROOT = Path(__file__).resolve().parent.parent
BASE = "facebook/esm2_t6_8M_UR50D"
sys.path.insert(0, str(ROOT / "dev"))
import check_conformance as cc


@pytest.fixture(scope="module")
def hf_home(tmp_path_factory):
    home = tmp_path_factory.mktemp("hf")
    done = subprocess.run([sys.executable, "bake_models.py", BASE], cwd=ROOT, env={**os.environ, "HF_HOME": str(home)},
                          capture_output=True, text=True, check=False, timeout=600)
    if done.returncode:
        pytest.skip(f"cannot bake {BASE} (no network?): {done.stderr[-300:]}")
    assert f"verified offline load of {BASE}" in done.stdout  # bake_models.py proves the offline load itself
    return home


def run_env(hf_home, work, **extra):
    return {
        **os.environ,
        "HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",  # no network, as on the platform
        "ACCELERATE_USE_CPU": "true", "CUDA_VISIBLE_DEVICES": "", "PLM_CHECKPOINT_DIR": str(work / "hf_ckpt"),
        "TAMARIND_HYPERPARAMETERS": "", **extra,
    }


@pytest.fixture(scope="module")
def trained(tmp_path_factory, hf_home):
    work = tmp_path_factory.mktemp("run")
    rng = random.Random(0)
    rows = []
    for _ in range(80):
        seq = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(rng.randint(15, 30)))
        rows.append((seq, 10 * seq.count("L") / len(seq) + rng.gauss(0, 0.1)))
    csv = work / "train.csv"
    pd.DataFrame(rows, columns=["sequence", "label"]).to_csv(csv, index=False)
    run_dir = work / "run"
    env = run_env(
        hf_home, work, TAMARIND_RUN_DIR=str(run_dir), baseModel=BASE, epochs="3", batchSize="4", gradientAccumulation="1",
        valBatchSize="8", mixedPrecision="false", learningRate="1e-3", task="regression", csvFile=str(csv),
        sequenceColumn="sequence", propertyColumn="label", earlyStoppingPatience="5",
    )
    # Hide Apple's MPS device before anything imports torch-based libraries: on a Mac the HF Trainer would otherwise pick MPS
    # while the model stays on CPU (the platform's pods have CUDA or CPU only). Not a product setting.
    runner = ("import torch; torch.backends.mps.is_available = lambda: False; "
              "import runpy; runpy.run_path('train.py', run_name='__main__')")
    done = subprocess.run([sys.executable, "-c", runner], cwd=ROOT, env=env, capture_output=True, text=True, check=False,
                          timeout=1500)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return run_dir, work


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_training_reports_what_the_platform_reads(trained):
    run_dir, _ = trained
    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/score:max",
         "--require-file", "model.pth", "--require-file", "run_metadata.json", "--source", "train.py", "predictor.py"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_live_curves_have_more_than_one_training_point_per_epoch(trained):
    run_dir, _ = trained
    metrics = jsonl(run_dir / "metrics.jsonl")
    train_points = [m for m in metrics if "train/loss" in m and "step" in m]
    val_points = [m for m in metrics if "val/score" in m and "step" in m]
    assert len(train_points) > 3 * 3  # the built-in logged once per epoch (3); this logs about ten per epoch
    assert 1 <= len(val_points) <= 3 and all("val/loss" in m for m in val_points)
    assert {"val/spearmanr", "val/mae", "val/rmse"} <= set().union(*val_points)


def test_final_scores_sit_at_the_best_step_and_as_a_summary(trained):
    run_dir, _ = trained
    metrics = jsonl(run_dir / "metrics.jsonl")
    summary = [m for m in metrics if "step" not in m and "final/test/spearman" in m]
    assert summary and "final/best_step" in summary[-1]
    at_best = [m for m in metrics if m.get("step") == int(summary[-1]["final/best_step"]) and "test/spearman" in m]
    assert at_best, "test scores must be logged at the best checkpoint's step so the registered model carries them"


def test_the_three_row_sets_are_recorded(trained):
    run_dir, _ = trained
    text = (run_dir / "datasets.jsonl").read_text()
    assert all(f'"{role}"' in text for role in ("train", "validation", "test")) and "ACDE" not in text


def test_the_registered_checkpoint_is_complete(trained):
    run_dir, _ = trained
    records = jsonl(run_dir / "checkpoints.jsonl")
    chosen, _ = cc.chosen_checkpoint(records, ("val/score", "max"), run_dir)
    meta = json.loads((Path(chosen) / "run_metadata.json").read_text())
    assert meta["baseModel"] == BASE and meta["method"] == "schmirler" and meta["loraRank"] == 4 and meta["targetStd"] > 0
    assert (Path(chosen) / "model.pth").stat().st_size > 0


def serve(weights, out, work, hf_home, run_dir):
    """Run the predictor exactly as the platform does: the SDK's predict entry, on the test rows the trainer scored."""
    return subprocess.run(
        [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:PlmModel", "--weights", str(weights),
         "--inputs", json.dumps({"csvFile": str(run_dir / "test_predictions.csv"), "sequenceColumn": "sequence"}),
         "--out", str(out)],
        cwd=ROOT, env=run_env(hf_home, work, TAMARIND_RUN_DIR=str(work / "predict_run")), capture_output=True, text=True,
        check=False, timeout=900,
    )


def test_the_predictor_reproduces_the_trainers_own_test_predictions(trained, hf_home):
    run_dir, work = trained
    chosen, _ = cc.chosen_checkpoint(jsonl(run_dir / "checkpoints.jsonl"), ("val/score", "max"), run_dir)
    expected = pd.read_csv(run_dir / "test_predictions.csv")
    out = work / "predictions.csv"
    done = serve(chosen, out, work, hf_home, run_dir)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    got = pd.read_csv(out)
    assert list(got["sequence"]) == list(expected["sequence"]) and len(got) == len(expected) > 0
    # Nearly, not necessarily bit-for-bit: the built-in's inference loads the frozen base in half precision, training does not.
    spread = float(np.std(expected["label"])) or 1.0
    diff = np.abs(got["predicted"].to_numpy() - expected["predicted"].to_numpy())
    print(f"predictor vs trainer: max |diff| = {diff.max():.3e}, mean |diff| = {diff.mean():.3e}, label std = {spread:.4f}, "
          f"prediction std = {np.std(got['predicted']):.4f}, corr = {np.corrcoef(got['predicted'], expected['predicted'])[0, 1]:.8f}")
    assert np.std(got["predicted"]) > 0.05, "a constant prediction would match anything"
    assert np.corrcoef(got["predicted"], expected["predicted"])[0, 1] > 0.99
    assert diff.max() < 0.1 * spread
    cc.failures.clear()
    cc.check_predictions(out, ["predicted"])
    assert cc.failures == []


def test_the_predictor_really_reads_the_checkpoint(trained, hf_home):
    """Non-vacuity: zero the output layer of the registered weights and every prediction must collapse to one value."""
    import shutil

    import torch

    run_dir, work = trained
    chosen, _ = cc.chosen_checkpoint(jsonl(run_dir / "checkpoints.jsonl"), ("val/score", "max"), run_dir)
    broken = work / "broken_checkpoint"
    shutil.copytree(chosen, broken)
    state = torch.load(broken / "model.pth", weights_only=True)
    heads = [k for k in state if k.startswith("classifier") and k.endswith("out_proj.weight")]
    assert heads, f"no output layer in {sorted(state)[:5]}..."
    state[heads[0]] = torch.zeros_like(state[heads[0]])
    torch.save(state, broken / "model.pth")
    out = work / "predictions_broken.csv"
    done = serve(broken, out, work, hf_home, run_dir)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert pd.read_csv(out)["predicted"].nunique() == 1  # zero weights leave only the bias, the same for every sequence

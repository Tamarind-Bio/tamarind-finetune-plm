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


def synthetic_rows(n, seed=0):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        seq = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(rng.randint(15, 30)))
        rows.append((seq, 10 * seq.count("L") / len(seq) + rng.gauss(0, 0.1)))
    return rows


def train_run(hf_home, work, n_rows, epochs, data_seed=0, learning_rate="1e-3", constant_label=None):
    """Run train.py in a subprocess on a synthetic regression table; returns the run directory."""
    csv = work / "train.csv"
    table = pd.DataFrame(synthetic_rows(n_rows, data_seed), columns=["sequence", "label"])
    if constant_label is not None:
        table["label"] = constant_label
    table.to_csv(csv, index=False)
    run_dir = work / "run"
    env = run_env(
        hf_home, work, TAMARIND_RUN_DIR=str(run_dir), esmModel=BASE, epochs=str(epochs), batchSize="4", gradientAccumulation="1",
        valBatchSize="8", mixedPrecision="false", learningRate=learning_rate, dataType="regression", csvFile=str(csv),
        sequenceColumn="sequence", propertyColumn="label", earlyStoppingPatience="5",
    )
    # Hide Apple's MPS device before anything imports torch-based libraries: on a Mac the HF Trainer would otherwise pick MPS
    # while the model stays on CPU (the platform's pods have CUDA or CPU only). Not a product setting.
    runner = ("import torch; torch.backends.mps.is_available = lambda: False; "
              "import runpy; runpy.run_path('train.py', run_name='__main__')")
    done = subprocess.run([sys.executable, "-c", runner], cwd=ROOT, env=env, capture_output=True, text=True, check=False,
                          timeout=1500)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return run_dir


@pytest.fixture(scope="module")
def trained(tmp_path_factory, hf_home):
    work = tmp_path_factory.mktemp("run")
    return train_run(hf_home, work, n_rows=80, epochs=3), work


def restored_step(run_dir):
    summary = [m for m in jsonl(run_dir / "metrics.jsonl") if "final/restored_step" in m]
    assert summary, "train.py must log final/restored_step"
    return int(summary[-1]["final/restored_step"])


def chosen_step(run_dir):
    _, record = cc.chosen_checkpoint(jsonl(run_dir / "checkpoints.jsonl"), ("val/score", "max"), run_dir)
    return int(record["step"])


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
    # The model the Trainer ends up holding (and scores on the test set) IS the checkpoint the platform registers.
    assert restored_step(run_dir) == chosen_step(run_dir)


def serve(weights, out, work, hf_home, csv):
    """Run the predictor exactly as the platform does: the SDK's predict entry, on one CSV with a `sequence` column."""
    return subprocess.run(
        [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:PlmModel", "--weights", str(weights),
         "--inputs", json.dumps({"csvFile": str(csv), "sequenceColumn": "sequence"}),
         "--out", str(out)],
        cwd=ROOT, env=run_env(hf_home, work, TAMARIND_RUN_DIR=str(work / "predict_run")), capture_output=True, text=True,
        check=False, timeout=900,
    )


def test_the_predictor_reproduces_the_trainers_own_test_predictions(trained, hf_home):
    run_dir, work = trained
    chosen, _ = cc.chosen_checkpoint(jsonl(run_dir / "checkpoints.jsonl"), ("val/score", "max"), run_dir)
    expected = pd.read_csv(run_dir / "test_predictions.csv")
    out = work / "predictions.csv"
    done = serve(chosen, out, work, hf_home, run_dir / "test_predictions.csv")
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
    done = serve(broken, out, work, hf_home, run_dir / "test_predictions.csv")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert pd.read_csv(out)["predicted"].nunique() == 1  # zero weights leave only the bias, the same for every sequence


def test_rare_residues_are_read_as_x_exactly_as_in_training(trained, hf_home):
    """Training rewrites O, B, U, Z, J to X before tokenising; the served model must see the same tokens."""
    run_dir, work = trained
    chosen, _ = cc.chosen_checkpoint(jsonl(run_dir / "checkpoints.jsonl"), ("val/score", "max"), run_dir)
    stem = "ACDE{}GHIKLMNPQRS"
    csv = work / "rare_residues.csv"
    pd.DataFrame({"sequence": [stem.format(r) for r in "XBUZOJ"]}).to_csv(csv, index=False)
    out = work / "predictions_rare.csv"
    done = serve(chosen, out, work, hf_home, csv)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    got = pd.read_csv(out)
    assert list(got["sequence"]) == [stem.format(r) for r in "XBUZOJ"]  # the output keeps the user's own sequences
    assert np.ptp(got["predicted"].to_numpy()) < 1e-6, got["predicted"].tolist()  # all six are the same X sequence to the model


def test_lowercase_sequences_are_read_as_uppercase_by_the_served_model(trained, hf_home):
    """The model's vocabulary is uppercase: a lowercase sequence must reach it as the same residues, not as one unknown token."""
    run_dir, work = trained
    chosen, _ = cc.chosen_checkpoint(jsonl(run_dir / "checkpoints.jsonl"), ("val/score", "max"), run_dir)
    sequences = ["ACDEGHIKLMNPQRSTVWY", "acdeghiklmnpqrstvwy", "AcDeGhIkLmNpQrStVwY", "MKLLLLLLLLVVVV"]
    csv = work / "lowercase.csv"
    pd.DataFrame({"sequence": sequences}).to_csv(csv, index=False)
    out = work / "predictions_lowercase.csv"
    done = serve(chosen, out, work, hf_home, csv)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    got = pd.read_csv(out)
    assert list(got["sequence"]) == sequences  # the output keeps the user's own spelling
    assert np.ptp(got["predicted"].to_numpy()[:3]) < 1e-6, got["predicted"].tolist()  # the three spellings are one sequence to the model
    assert abs(got["predicted"][3] - got["predicted"][0]) > 1e-6  # and it does tell different sequences apart


def test_the_duplicate_key_is_exactly_what_the_real_tokenizer_reads(hf_home):
    """Two sequences are duplicates (so never split apart) exactly when the real ESM tokenizer turns them into the same ids.

    Differential test: random strings over residues, lowercase, rare residues, gaps, digits, `*`, whitespace and a non-ASCII
    letter, short ones (to force collisions) and long ones (to cross the 1022-token truncation), partitioned two ways.
    """
    from transformers import AutoTokenizer

    from data_prep import model_input_key, normalize_residues

    vocab = sorted(Path(hf_home).glob("**/snapshots/*/vocab.txt"))
    assert vocab, "the baked ESM-2 8M snapshot has no vocab.txt"
    tokenizer = AutoTokenizer.from_pretrained(str(vocab[0].parent))

    rng = random.Random(7)
    alphabet = "ACDEFGHIKLMNPQRSTVWYacdewvOBUZJX.-*1 \t\u00e9"
    strings = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 7))) for _ in range(4000)]
    for _ in range(300):  # long: about a thousand residues with unreadable runs and rewrites spread through them
        base = [rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(rng.randint(1000, 1040))]
        for _ in range(rng.randint(0, 6)):
            base[rng.randrange(len(base))] = rng.choice(["*", "**", "1*2", " ", "a", "b", "\u00e9"])
        strings.append("".join(base))
    long_pairs = []  # the same prefix then different tails past token 1022: duplicates, but only by token count
    for _ in range(50):
        head = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(1010)) + rng.choice(["*", "**", "1 2"])
        long_pairs += [head + "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(30)) for _ in range(2)]
    strings += long_pairs
    boundary_pairs = []  # 1021 tokens, then ONE differing token: token 1022 is the last the model reads, so these are NOT duplicates
    for _ in range(50):
        head = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(1020)) + rng.choice(["**", "*1", "\u00e9*"])
        tail = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(20))
        boundary_pairs += [head + "C" + tail, head + "W" + tail]
    strings += boundary_pairs

    series = pd.Series(strings)
    keys = model_input_key(series).tolist()
    ids = [tuple(tokenizer(s, truncation=True, max_length=1024)["input_ids"]) for s in normalize_residues(series)]
    assert len(set(keys)) < len(strings) * 0.9, "the test strings must collide, or this proves nothing"
    by_key, by_ids = {}, {}
    for key, token_ids in zip(keys, ids):
        by_key.setdefault(key, set()).add(token_ids)
        by_ids.setdefault(token_ids, set()).add(key)
    assert all(len(v) == 1 for v in by_key.values()), "a key that covers two different tokenizations"
    assert all(len(v) == 1 for v in by_ids.values()), "one tokenization under two keys: duplicates that would be split apart"


def test_a_tiny_regression_set_still_gets_a_finite_objective(hf_home, tmp_path):
    """Five unique rows leave ONE validation row, where Spearman is undefined: val/score must still exist at every
    evaluation so the platform registers the best checkpoint, not just the latest."""
    # This table and learning rate were picked by search: the validation score improves every epoch (-1.32, -0.40, -0.24,
    # -0.06), so the best epoch is the last, never the first.
    run_dir = train_run(hf_home, tmp_path, n_rows=5, epochs=4, data_seed=1, learning_rate="1e-2")
    metrics = jsonl(run_dir / "metrics.jsonl")
    evals = [m for m in metrics if "val/loss" in m and "step" in m]
    assert len(evals) == 4 and all(isinstance(m.get("val/score"), float) for m in evals), evals
    # Sensitivity guard: the check below only means something if the best epoch is not the first (which is the epoch a
    # NaN selection metric would restore). If training dynamics ever change that, fail loudly instead of going vacuous.
    assert chosen_step(run_dir) != evals[0]["step"], [m["val/score"] for m in evals]
    assert all("val/score" in c["metrics"] for c in jsonl(run_dir / "checkpoints.jsonl"))
    assert restored_step(run_dir) == chosen_step(run_dir)  # HF restored the epoch the platform registers, not epoch 1
    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/score:max",
         "--require-file", "model.pth", "--require-file", "run_metadata.json"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_constant_target_still_gets_a_finite_objective(hf_home, tmp_path):
    """A constant target column is supported: every validation label is equal, so Spearman is undefined at every epoch even
    with many validation rows. The objective must still exist at every evaluation, and the registered epoch must be the one
    the Trainer restores."""
    run_dir = train_run(hf_home, tmp_path, n_rows=40, epochs=3, constant_label=3.0)
    evals = [m for m in jsonl(run_dir / "metrics.jsonl") if "val/loss" in m and "step" in m]
    assert len(evals) == 3 and all(isinstance(m.get("val/score"), float) for m in evals), evals
    assert all(m["val/score"] <= 0 for m in evals)  # the negative-RMSE fallback, not a correlation
    assert restored_step(run_dir) == chosen_step(run_dir)
    # The held-out score exists too: every test label is equal, so Spearman is undefined, and the fallback keeps test/score.
    metrics = jsonl(run_dir / "metrics.jsonl")
    at_best = [m for m in metrics if "test/score" in m and m.get("step") == chosen_step(run_dir)]
    assert at_best and at_best[-1]["test/score"] <= 0, "test/score must exist (negative-RMSE fallback) for a constant target"
    assert any("final/test/score" in m for m in metrics)


def test_weights_saved_on_a_gpu_are_loaded_onto_the_cpu_first(monkeypatch):
    """A checkpoint written by a GPU run holds CUDA tensors; torch.load without a map_location cannot restore them on a CPU-only
    machine (the predictor supports one). There is no CUDA here to build such a file, so check the contract: the loader asks for CPU."""
    import torch

    import plm_utils

    seen = {}

    def fake_load(path, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(plm_utils, "load_esm_model", lambda *a, **k: (torch.nn.Linear(1, 1), "tokenizer"))  # load_esm_model returns (model, tokenizer)
    monkeypatch.setattr(plm_utils.torch, "load", fake_load)
    plm_utils.load_model("facebook/esm2_t6_8M_UR50D", "weights.pth", num_labels=1, method="schmirler")
    assert str(seen.get("map_location")) == "cpu", seen
    assert seen.get("weights_only") is True  # still the safe loader

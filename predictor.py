"""Serves a model trained by train.py: one CSV of sequences in, one prediction per row out.

Port of the built-in plm-inference tool (tamarind-utils @ 902329d6f, run_scripts/run_plm-inference.py). Everything the
built-in read from the model's database row (base model, LoRA preset and rank, target scale, classes) is read here from
run_metadata.json inside the checkpoint directory, so the predictor needs nothing but its weights directory.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tamarind as tm
import torch
from torch.utils.data import DataLoader

from data_prep import TamarindInputError, logit_column_names, read_label_csv
from plm_utils import _preprocess_sequences, create_dataset, load_model

METADATA_FILE = "run_metadata.json"


def _csv_path(inputs) -> Path:
    name = str(inputs.get("csvFile") or os.environ.get("csvFile", ""))
    for candidate in (name, f"/app/inputs/{name}"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise TamarindInputError("No input CSV: provide the 'Sequences' file.")


@tm.predictor(
    gpu="L40S",
    memory="24Gi",
    task="score",
    inputs=[
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": True,
         "displayName": "Sequences", "descr": "CSV with the sequences to predict a property for."},
        {"name": "sequenceColumn", "type": "text", "required": True, "default": "sequence",
         "displayName": "Sequence Column", "descr": "Title of the sequence column."},
    ],
    outputs={"predicted": "number"},
)
class PlmModel:
    def load(self, artifact_dir):
        directory = Path(artifact_dir)
        self.meta = json.loads((directory / METADATA_FILE).read_text())
        self.classes = self.meta.get("classes")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        full = self.meta.get("trainingMode") == "Full"
        # load_model's own defaults (mixed=True, deepspeed=True) load the frozen base in half precision, as the built-in did.
        self.tokenizer, self.model = load_model(
            self.meta["baseModel"],
            str(directory / "model.pth"),
            num_labels=len(self.classes) if self.classes else 1,
            method=self.meta.get("method"),
            lora_r=self.meta.get("loraRank"),
            lora_alpha=self.meta.get("loraAlpha"),
            full=full,
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, inputs):
        column = str(inputs.get("sequenceColumn") or os.environ.get("sequenceColumn") or "sequence")
        df = read_label_csv(_csv_path(inputs), [column])
        sequences = df.dropna(subset=[column])[column].astype(str).tolist()
        if not sequences:
            raise TamarindInputError(f"The column '{column}' holds no sequences.")

        # The trainer rewrote O, B, U, Z, J to X (and spaced or prefixed T5 inputs) before tokenising every training,
        # validation and test sequence, so do exactly the same here (the built-in inference skipped this). The output
        # keeps the user's own sequences.
        model_input = _preprocess_sequences(pd.DataFrame({"sequence": sequences}), self.meta["baseModel"])["sequence"].tolist()
        # Global padding, as the built-in: this DataLoader has no padding collator.
        dataset = create_dataset(self.tokenizer, model_input, [0] * len(sequences), padding=True)
        dataset = dataset.with_format("torch", device=self.device)
        loader = DataLoader(dataset, batch_size=16, shuffle=False)
        logits = []
        with torch.no_grad():
            for batch in loader:
                out = self.model.float()(batch["input_ids"].to(self.device),
                                         attention_mask=batch["attention_mask"].to(self.device))
                logits += out.logits.tolist()

        if not self.classes:  # regression: undo the z-score the trainer applied to the labels
            values = np.array(logits).flatten() * float(self.meta.get("targetStd") or 1.0) + float(self.meta.get("targetMean") or 0.0)
            return [{"sequence": s, "predicted": float(v)} for s, v in zip(sequences, values)]
        rows = []
        columns = logit_column_names(self.classes)  # a class named like a reserved column gets a `logit_` prefix
        for s, row in zip(sequences, logits):
            best = int(np.argmax(row))
            # One RAW logit column per class (no softmax), as the built-in; `predicted` is the winning class index.
            rows.append({"sequence": s, "predicted": best, "Predicted Class": self.classes[best],
                         **{name: float(v) for name, v in zip(columns, row)}})
        return rows

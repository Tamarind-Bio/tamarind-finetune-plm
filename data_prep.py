"""Reading, validating and splitting the training table. No torch: it is unit-tested without a model.

Ported from tamarind-utils @ 902329d6f, faithfully:
  get_inputs.py        plm_finetune (lines 15742-15776): drop blank rows, numeric target, classification caps
  utils.py             read_label_csv (2028-2055) and require_numeric_target (2058-2079)
  run_plm-finetune.py  dedup by sequence, class encoding, 70/15/15 split with a small-data fallback, z-score, class weights
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

MAX_CLASSIFICATION_CLASSES = 1000
# Regression labels (raw, and after standardising) stay within this magnitude, so a square or a sum of squares of them (the MSE and
# RMSE, in standardised or original units) stays far below the float64 maximum, 1.8e308. A larger value is not a usable measurement.
MAX_LABEL_MAGNITUDE = 1e100
UNIQUE_TO_ROWS_RATIO = 0.5
RATIO_MIN_UNIQUE = 20


class TamarindInputError(Exception):
    """The user's input cannot be trained on; the message is shown to them."""


RARE_RESIDUES = "OBUZJ"
_UPPERCASE = {ord(lower): upper for lower, upper in zip(string.ascii_lowercase, string.ascii_uppercase)}


def normalize_residues(sequences):
    """The residue rewrite the trainer applies to every sequence before the model sees it: a-z are read as A-Z (the model's
    vocabulary is uppercase, so a lowercase run would otherwise become a single unknown token) and O, B, U, Z, J as X.

    ONE rule, used to deduplicate before the split, by the trainer's own preprocessing and by the predictor: two uploaded
    sequences that differ only by these letters become the same model input, so they must count as duplicates.
    """
    return sequences.astype(str).str.translate(_UPPERCASE).str.replace("|".join(RARE_RESIDUES), "X", regex=True)


# ESM tokenizers keep 1024 tokens including <cls> and <eos> (plm_utils.create_dataset truncates at max_length=1024), so only the
# first 1022 tokens reach the model; measured against the real tokenizer.
MAX_RESIDUES = 1022
# The ESM-2 vocabulary's residue and gap tokens (vocab.txt). Whitespace separates tokens and is dropped, and every other run of
# characters (digits, `*`, a non-ASCII letter ...) is read as ONE unknown token, whatever its length or spelling.
ESM_RESIDUE_TOKENS = frozenset("LAGVSERTIDPKQNFYMHWCXBUZO.-")
UNKNOWN_TOKEN = "?"  # not an ESM token, so it cannot clash with one


def _as_tokens(sequence):
    """The sequence as one character per token, the way the ESM tokenizer reads it (checked against the real tokenizer)."""
    tokens = []
    in_unknown_run = False
    for char in sequence:
        if char in ESM_RESIDUE_TOKENS:
            tokens.append(char)
            in_unknown_run = False
        elif char.isspace():
            in_unknown_run = False
        elif not in_unknown_run:
            tokens.append(UNKNOWN_TOKEN)
            in_unknown_run = True
    return "".join(tokens)


def model_input_key(sequences):
    """What the model actually sees of each sequence: the residue rewrite, the tokenizer's reading, then the truncation. Two
    sequences with the same key are the same model input, so they are duplicates (and must never straddle the train and
    validation or test sets)."""
    return normalize_residues(sequences).map(_as_tokens).str[:MAX_RESIDUES]


def ensure_classes_in_train(train, valid, test, num_labels):
    """After an unstratified split a rare class can land entirely in validation or test, leaving its output neuron with no
    training example. Swap such a class's row into the training set against a training row of a class that has more than one
    (split sizes do not change). If that is impossible, say so and carry on."""
    frames = {"train": train, "valid": valid, "test": test}
    for cls in sorted(set(range(num_labels)) - set(frames["train"]["label"].astype(int))):
        counts = frames["train"]["label"].astype(int).value_counts()
        spare = frames["train"].index[frames["train"]["label"].astype(int).map(counts) > 1]
        moved = False
        for name in ("valid", "test"):
            donor = frames[name]
            if donor is None or not len(spare):
                continue
            rows = donor.index[donor["label"].astype(int) == cls]
            if not len(rows):
                continue
            give, take = rows[0], spare[0]
            out_row, in_row = donor.loc[[give]], frames["train"].loc[[take]]
            frames[name] = pd.concat([donor.drop(index=give), in_row]).sort_index().reset_index(drop=True)
            frames["train"] = pd.concat([frames["train"].drop(index=take), out_row]).sort_index().reset_index(drop=True)
            print(f"[plm-finetune] class {cls} had no training row after the split: swapped one in from {name}")
            moved = True
            break
        if not moved:
            print(f"[plm-finetune] WARNING: class {cls} has no training row and could not be moved in (too few rows per class)")
    return frames["train"], frames["valid"], frames["test"]


def selection_score(rho, predictions, labels):
    """The value a regression run's best epoch is chosen by, and the platform's objective.

    Spearman when it exists. It is undefined (NaN) for a single validation row, for constant validation labels (a constant
    target column) and for constant predictions, and a NaN would drop `val/score` from the run and leave the Trainer and
    the platform to pick different epochs; then the negative RMSE (finite, higher is better) is used instead.
    """
    if rho is not None and np.isfinite(rho):
        return float(rho)
    return -float(np.sqrt(mean_squared_error(labels, predictions)))


# Columns the predictor always writes, so a class cannot also be named one of them.
RESERVED_OUTPUT_COLUMNS = ("sequence", "predicted", "Predicted Class")


def logit_column_names(classes):
    """One output column per class for its raw logit: the class's own name, unless that is a reserved column or another
    class's column, in which case it is prefixed `logit_` (a class named `predicted` must not overwrite the prediction)."""
    taken = set(RESERVED_OUTPUT_COLUMNS)
    names = []
    for cls in classes:
        name = str(cls)
        while name in taken:
            name = f"logit_{name}"
        taken.add(name)
        names.append(name)
    return names


# pandas' default missing-value spellings (its own table; a test checks this list against it). The built-in applied them to EVERY
# column, so a class named "None" or "NA", or a sequence "NA", silently vanished.
PANDAS_DEFAULT_NA = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A",
                     "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]


def read_label_csv(path, required_columns, numeric_columns=()):
    """Read a label CSV, tolerating tab-delimited uploads (a TSV named .csv reads as one column with a comma default).

    Only the `numeric_columns` treat pandas' default spellings (NA, N/A, null, None, NaN ...) as missing, because an R export writes
    NA for a missing measurement. Every other column is text (sequences, class labels) and is read as typed: a class called
    "None" is a class, and the classes "001" and "1" stay two classes instead of both becoming the number 1. An empty cell is
    missing in both.
    """
    parsed = {}
    na_values = {c: (PANDAS_DEFAULT_NA if c in numeric_columns else [""]) for c in required_columns}
    text_columns = {c: str for c in required_columns if c not in numeric_columns}
    for sep in (",", "\t"):
        try:
            df = pd.read_csv(path, sep=sep, keep_default_na=False, na_values=na_values, dtype=text_columns)
        except Exception:  # noqa: BLE001
            df = None  # this delimiter cannot parse the file; try the next one
        if df is None:
            continue
        parsed[sep] = df
        if all(c in df.columns for c in required_columns):
            return df
    best = max(parsed.values(), key=lambda d: len(d.columns)) if parsed else None
    found = ", ".join(str(c) for c in best.columns) if best is not None else "(unreadable)"
    missing = [c for c in required_columns if best is None or c not in best.columns]
    raise TamarindInputError(
        f"Input CSV is missing required column(s): {', '.join(missing)}. "
        f"Columns found: {found}. Make sure the column names match your settings "
        f"and the file is comma- or tab-separated."
    )


def require_numeric_target(df, column, run_kind="a regression run"):
    """Reject a target column that holds any non-numeric value (call after dropping blank rows)."""
    values = df[column]
    numeric = pd.to_numeric(values, errors="coerce")
    bad = values[(numeric.isna() | numeric.isin([float("inf"), float("-inf")])) & values.notna()]
    if len(bad):
        examples = ", ".join(sorted(set(bad.astype(str)))[:5])
        raise TamarindInputError(
            f"Property column '{column}' must contain only numbers for {run_kind}, "
            f"but {len(bad)} of {len(values)} value(s) are non-numeric (e.g. {examples}). "
            f"Pick a numeric column, or fix or remove those rows and resubmit."
        )


def load_table(path, sequence_column, property_column, task):
    """The user's CSV as a frame, validated the way the built-in tool's input step did."""
    df = read_label_csv(path, [sequence_column, property_column],
                        numeric_columns=[property_column] if task == "regression" else [])
    df = df.dropna(subset=[sequence_column, property_column])
    if task == "regression":
        require_numeric_target(df, property_column)
    elif task == "classification":
        n_unique = df[property_column].nunique()
        n_rows = len(df)
        if n_unique > MAX_CLASSIFICATION_CLASSES:
            raise TamarindInputError(
                f"Task is 'classification' but the target column '{property_column}' has {n_unique} unique values "
                f"(cap is {MAX_CLASSIFICATION_CLASSES}). If '{property_column}' is a numeric measurement, set task='regression'. "
                f"Otherwise aggregate '{property_column}' into fewer discrete classes."
            )
        if n_unique > RATIO_MIN_UNIQUE and n_unique > UNIQUE_TO_ROWS_RATIO * n_rows:
            raise TamarindInputError(
                f"Task is 'classification' but the target column '{property_column}' has {n_unique} unique values "
                f"across {n_rows} rows (>{int(UNIQUE_TO_ROWS_RATIO * 100)}%), which looks like continuous data. "
                f"Set task='regression', or aggregate '{property_column}' into fewer discrete classes."
            )
    return df


@dataclass
class Prepared:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame | None
    num_labels: int
    classes: list[str] | None
    target_mean: float
    target_std: float
    class_weights: list[float] | None
    duplicates_dropped: int
    split_kind: str


def prepare(df, sequence_column, property_column, task, seed, use_class_weights=False) -> Prepared:
    """Dedup, encode classes, split, z-score regression targets, weight classes. Mirrors run_plm-finetune.py."""
    df = df[[sequence_column, property_column]].copy()
    df.columns = ["sequence", "label"]
    if task == "regression":
        # load_table checked that every value converts to a number; make that conversion real here, the one place labels become
        # the model's labels. A column of numeric strings (object dtype) would otherwise fail the z-score below.
        df["label"] = pd.to_numeric(df["label"])
        if not (df["label"].abs() <= MAX_LABEL_MAGNITUDE).all():
            raise TamarindInputError(
                f"The property values are too large to model: a value beyond {MAX_LABEL_MAGNITUDE:g} in magnitude makes squared errors "
                "overflow 64-bit floating point. Rescale the property column (for example to a smaller unit) and resubmit."
            )

    # Duplicate sequences leak across the split, so keep the first occurrence of each. "Duplicate" means the same MODEL INPUT:
    # sequences that differ only by O, B, U, Z, J versus X are the same after the trainer's residue rewrite, so they are
    # compared after it (the built-in compared the raw text, which let such pairs straddle the train and validation sets).
    pre_dedup = len(df)
    df = df.loc[~model_input_key(df["sequence"]).duplicated(keep="first")].reset_index(drop=True)
    duplicates_dropped = pre_dedup - len(df)
    if duplicates_dropped:
        print(f"[plm-finetune] dropped {duplicates_dropped} duplicate-sequence rows "
              f"before split ({pre_dedup} -> {len(df)} rows)")

    # The class set is computed AFTER dedup so a class seen only in dropped duplicates gets no dead output neuron.
    num_labels = 1
    classes_ordered = None
    if task == "classification":
        unique_vals = df["label"].drop_duplicates().tolist()
        num_labels = len(unique_vals)
        classes_ordered = [str(v) for v in unique_vals]
        df["label"] = df["label"].map({val: idx for idx, val in enumerate(unique_vals)})
        if num_labels < 2:
            # HF's num_labels=1 silently switches the head to regression, so refuse rather than train a degenerate model.
            raise TamarindInputError(
                f"After dropping {duplicates_dropped} duplicate-sequence "
                f"row(s), only {num_labels} distinct class remain. "
                f"Classification needs at least 2 classes -- check for "
                f"conflicting labels on duplicate sequences in your upload."
            )

    n_rows = len(df)
    if n_rows < 3:
        raise TamarindInputError(
            f"Training dataset has {n_rows} unique sequence(s) after "
            f"deduplication -- need at least 3 rows (a training set, a "
            f"validation set, and enough spread to fit anything). Check for "
            f"duplicate rows in your upload, or upload a larger dataset."
        )
    if n_rows < 20:
        print(f"[plm-finetune] only {n_rows} rows after dedup -- falling back to "
              f"80/20 val-only split with no held-out test. Reported score will be "
              f"validation (not test).")
        stratify = df["label"] if task == "classification" else None
        try:
            my_train, my_valid = train_test_split(df, test_size=0.2, random_state=seed, stratify=stratify)
        except ValueError as e:
            print(f"[plm-finetune] small-data stratified split failed ({e}); retrying without stratify")
            my_train, my_valid = train_test_split(df, test_size=0.2, random_state=seed)
        my_test = None
        split_kind = "val_only_v1_fallback"
    else:
        stratify_full = df["label"] if task == "classification" else None
        try:
            train_val, my_test = train_test_split(df, test_size=0.15, random_state=seed, stratify=stratify_full)
        except ValueError as e:
            print(f"[plm-finetune] stratified split failed ({e}); retrying without stratify")
            train_val, my_test = train_test_split(df, test_size=0.15, random_state=seed)
        stratify_tv = train_val["label"] if task == "classification" else None
        try:
            my_train, my_valid = train_test_split(train_val, test_size=0.1765, random_state=seed, stratify=stratify_tv)
        except ValueError as e:
            print(f"[plm-finetune] stratified train/val split failed ({e}); retrying without stratify")
            my_train, my_valid = train_test_split(train_val, test_size=0.1765, random_state=seed)
        split_kind = "train_val_test_70_15_15"

    my_train = my_train.reset_index(drop=True)
    my_valid = my_valid.reset_index(drop=True)
    if my_test is not None:
        my_test = my_test.reset_index(drop=True)
    if task == "classification":
        my_train, my_valid, my_test = ensure_classes_in_train(my_train, my_valid, my_test, num_labels)
    print(f"[plm-finetune] split_kind={split_kind} train={len(my_train)} val={len(my_valid)} "
          f"test={len(my_test) if my_test is not None else 0}")

    # Regression targets are z-scored with the TRAIN statistics; inference inverts it.
    target_mean = 0.0
    target_std = 1.0
    if task == "regression":
        labels = my_train["label"].astype(np.float64)
        target_mean = float(labels.mean())
        target_std = float(labels.std(ddof=0)) or 1.0  # a constant column must not divide by zero
        print(f"[plm-finetune] regression z-score: mean={target_mean:.6g} std={target_std:.6g}")
        for part in (my_train, my_valid, my_test):
            if part is not None:
                part["label"] = (part["label"] - target_mean) / target_std
                # A validation or test value far outside a narrow training range is huge once standardised (a NaN or inf fails the test too).
                if not (part["label"].abs() <= MAX_LABEL_MAGNITUDE).all():
                    raise TamarindInputError(
                        "A property value is too far from the training values to standardise: after subtracting the training mean and "
                        f"dividing by the training spread it is beyond {MAX_LABEL_MAGNITUDE:g}, so squared errors overflow. Remove "
                        "that outlier or rescale the property column and resubmit."
                    )

    # Balanced class weights, from the TRAIN split only.
    class_weights = None
    if task == "classification" and use_class_weights and num_labels > 1:
        y_train = my_train["label"].to_numpy()
        present = np.unique(y_train)
        if len(present) == num_labels:
            class_weights = [float(x) for x in compute_class_weight(
                class_weight="balanced", classes=np.arange(num_labels), y=y_train)]
            print(f"[plm-finetune] class weights (balanced): {class_weights}")
        else:
            missing = sorted(set(range(num_labels)) - {int(c) for c in present})
            print(f"[plm-finetune] class weighting skipped: classes {missing} absent from train split")

    return Prepared(
        train=my_train, valid=my_valid, test=my_test, num_labels=num_labels, classes=classes_ordered,
        target_mean=target_mean, target_std=target_std, class_weights=class_weights,
        duplicates_dropped=duplicates_dropped, split_kind=split_kind,
    )

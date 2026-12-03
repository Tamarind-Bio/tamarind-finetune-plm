"""Unit tests for data_prep (no torch, no model): the validation, dedup, split, z-score and class-weight rules."""

import numpy as np
import pandas as pd
import pytest

from data_prep import (
    TamarindInputError,
    load_table,
    prepare,
    read_label_csv,
    require_numeric_target,
)

AA = "ACDEFGHIKLMNPQRSTVWY"


def make_rows(n, seed=0, classes=None):
    rng = np.random.default_rng(seed)
    seqs = ["".join(rng.choice(list(AA), size=int(rng.integers(8, 20)))) for _ in range(n)]
    labels = [classes[i % len(classes)] for i in range(n)] if classes else rng.normal(5.0, 2.0, size=n).tolist()
    return pd.DataFrame({"sequence": seqs, "label": labels})


def write(tmp_path, df, name="in.csv", sep=","):
    path = tmp_path / name
    df.to_csv(path, index=False, sep=sep)
    return path


# ---------------------------------------------------------------------------------------------- reading and validation

def test_read_label_csv_accepts_comma_and_tab(tmp_path):
    df = make_rows(5)
    assert list(read_label_csv(write(tmp_path, df), ["sequence", "label"]).columns) == ["sequence", "label"]
    assert list(read_label_csv(write(tmp_path, df, "t.csv", sep="\t"), ["sequence", "label"]).columns) == ["sequence", "label"]


def test_read_label_csv_names_the_missing_column(tmp_path):
    with pytest.raises(TamarindInputError, match=r"missing required column\(s\): score"):
        read_label_csv(write(tmp_path, make_rows(5)), ["sequence", "score"])


def test_require_numeric_target_rejects_text_and_inf():
    with pytest.raises(TamarindInputError, match="IgG1"):
        require_numeric_target(pd.DataFrame({"y": [1.0, "IgG1"]}), "y")
    with pytest.raises(TamarindInputError):
        require_numeric_target(pd.DataFrame({"y": [1.0, float("inf")]}), "y")
    require_numeric_target(pd.DataFrame({"y": [1.0, 2.0]}), "y")  # fine


def test_load_table_drops_blank_rows_and_checks_the_target(tmp_path):
    df = make_rows(10)
    df.loc[2, "label"] = np.nan
    df.loc[4, "sequence"] = np.nan
    assert len(load_table(write(tmp_path, df), "sequence", "label", "regression")) == 8
    df2 = make_rows(10)
    df2["label"] = df2["label"].astype(object)
    df2.loc[1, "label"] = "high"
    with pytest.raises(TamarindInputError, match="non-numeric"):
        load_table(write(tmp_path, df2, "b.csv"), "sequence", "label", "regression")


@pytest.mark.parametrize(
    "n_rows,n_unique,fragment",
    [(3000, 1001, "cap is 1000"), (60, 40, "looks like continuous data")],
)
def test_load_table_refuses_classification_on_continuous_data(tmp_path, n_rows, n_unique, fragment):
    df = pd.DataFrame({"sequence": [f"AAAA{i}" for i in range(n_rows)], "label": [i % n_unique for i in range(n_rows)]})
    with pytest.raises(TamarindInputError, match=fragment):
        load_table(write(tmp_path, df), "sequence", "label", "classification")


# ---------------------------------------------------------------------------------------------- dedup and split

def test_dedup_keeps_the_first_occurrence_and_counts_the_drops():
    df = make_rows(40)
    df = pd.concat([df, df.iloc[:5].assign(label=999.0)], ignore_index=True)  # 5 conflicting duplicates
    prep = prepare(df, "sequence", "label", "regression", seed=1)
    assert prep.duplicates_dropped == 5
    all_rows = pd.concat([prep.train, prep.valid, prep.test])
    assert all_rows["sequence"].is_unique and len(all_rows) == 40


def test_three_way_split_is_70_15_15_and_disjoint():
    prep = prepare(make_rows(200), "sequence", "label", "regression", seed=7)
    assert prep.split_kind == "train_val_test_70_15_15"
    sizes = (len(prep.train), len(prep.valid), len(prep.test))
    assert sizes == (140, 30, 30) or abs(sizes[0] - 140) <= 1, sizes
    parts = [set(p["sequence"]) for p in (prep.train, prep.valid, prep.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])


def test_the_split_is_reproducible_and_depends_on_the_seed():
    a = prepare(make_rows(100), "sequence", "label", "regression", seed=3)
    b = prepare(make_rows(100), "sequence", "label", "regression", seed=3)
    c = prepare(make_rows(100), "sequence", "label", "regression", seed=4)
    assert list(a.test["sequence"]) == list(b.test["sequence"])
    assert set(a.test["sequence"]) != set(c.test["sequence"])  # the seed also picks the held-out rows


def test_small_data_falls_back_to_val_only_with_no_test():
    prep = prepare(make_rows(12), "sequence", "label", "regression", seed=1)
    assert prep.split_kind == "val_only_v1_fallback" and prep.test is None
    assert len(prep.train) + len(prep.valid) == 12


def test_fewer_than_three_unique_rows_is_refused():
    df = pd.DataFrame({"sequence": ["AAA", "AAA", "CCC"], "label": [1.0, 2.0, 3.0]})
    with pytest.raises(TamarindInputError, match="need at least 3 rows"):
        prepare(df, "sequence", "label", "regression", seed=1)


# ---------------------------------------------------------------------------------------------- regression z-score

def test_regression_labels_are_zscored_with_train_statistics_only():
    prep = prepare(make_rows(200, seed=2), "sequence", "label", "regression", seed=1)
    assert abs(prep.train["label"].mean()) < 1e-9 and abs(prep.train["label"].std(ddof=0) - 1.0) < 1e-9
    assert prep.target_std > 0
    # val/test are scaled by the TRAIN mean/std, so they are not exactly standardised themselves
    assert abs(prep.valid["label"].mean()) > 1e-6


def test_a_constant_target_does_not_divide_by_zero():
    df = make_rows(40)
    df["label"] = 3.0
    prep = prepare(df, "sequence", "label", "regression", seed=1)
    assert prep.target_std == 1.0 and np.isfinite(prep.train["label"]).all()


SMALL = list(np.linspace(0, 1e-3, 39))
WIDE = list(np.linspace(0, 1e5, 39))


@pytest.mark.parametrize(
    "labels, seed, refusal",
    [
        ([1e308] * 40, 1, "too large"),                                  # the mean overflows to inf and the spread is NaN (truthy)
        ([1e200 if i % 2 else -1e200 for i in range(40)], 1, "too large"),  # the spread overflows to inf: every train label became 0.0
        ([1e101] * 40, 1, "too large"),                                  # finite statistics, but its square is past the limit
        ([1e308] + SMALL, 1, "too large"),                               # one huge outlier, wherever the split puts it
        ([1e308] + WIDE, 1, "too large"),                                # ordinary spread: standardised stays finite (3e303) but squares overflow
        ([1e308] + WIDE, 2, "too large"),                                # the same outlier in test
        ([1e99] + SMALL, 1, "too far"),                                  # allowed raw, lands in validation: standardised past the limit
        ([1e99] + SMALL, 2, "too far"),                                  # the same outlier in test
        ([1e99] + SMALL, 3, None),                                       # the same outlier in train: it sets the spread, all finite
        ([1e90 * (i + 1) for i in range(40)], 1, None),                  # huge but within the limit: unchanged behaviour
    ],
)
def test_targets_whose_squares_overflow_are_refused_not_trained_on(labels, seed, refusal):
    df = make_rows(40)
    df["label"] = labels
    if refusal is None:
        prep = prepare(df, "sequence", "label", "regression", seed=seed)
        assert all(np.isfinite(part["label"]).all() and (part["label"] ** 2).sum() < np.inf for part in (prep.train, prep.valid, prep.test))
        return
    with pytest.raises(TamarindInputError, match=refusal):
        prepare(df, "sequence", "label", "regression", seed=seed)


# ---------------------------------------------------------------------------------------------- classification

def test_classes_are_ordered_by_first_appearance_after_dedup():
    df = make_rows(60, classes=["low", "mid", "high"])
    prep = prepare(df, "sequence", "label", "classification", seed=1)
    assert prep.classes == ["low", "mid", "high"] and prep.num_labels == 3
    assert set(prep.train["label"]) <= {0, 1, 2}


def test_a_class_that_only_exists_in_dropped_duplicates_is_not_a_class():
    df = pd.DataFrame({
        "sequence": [f"{'A' * (i % 7 + 3)}{'C' * (i // 7 + 1)}" for i in range(30)] + ["AAACC"] * 3,
        "label": ["x", "y"] * 15 + ["ghost"] * 3,
    })
    prep = prepare(df, "sequence", "label", "classification", seed=1)
    assert "ghost" not in prep.classes


def test_single_class_after_dedup_is_refused():
    df = pd.DataFrame({"sequence": [f"AAC{i}" for i in range(10)], "label": ["only"] * 10})
    with pytest.raises(TamarindInputError, match="Classification needs at least 2 classes"):
        prepare(df, "sequence", "label", "classification", seed=1)


def test_class_weights_are_balanced_and_computed_from_train_only():
    rows = make_rows(100, classes=["a"] * 9 + ["b"])  # 90% a / 10% b
    prep = prepare(rows, "sequence", "label", "classification", seed=1, use_class_weights=True)
    assert prep.class_weights is not None and prep.class_weights[1] > prep.class_weights[0]
    assert prepare(rows, "sequence", "label", "classification", seed=1).class_weights is None  # opt-in


def test_a_singleton_class_falls_back_to_an_unstratified_split():
    labels = ["a"] * 30 + ["b"] * 29 + ["c"]
    df = make_rows(60)
    df["label"] = labels
    prep = prepare(df, "sequence", "label", "classification", seed=1)
    assert prep.split_kind == "train_val_test_70_15_15" and prep.test is not None


# ---------------------------------------------------------------------------------------------- predictor output columns

def test_a_class_named_like_a_reserved_output_column_cannot_overwrite_it():
    from data_prep import RESERVED_OUTPUT_COLUMNS, logit_column_names

    names = logit_column_names(["predicted", "sequence", "Predicted Class", "benign"])
    assert names == ["logit_predicted", "logit_sequence", "logit_Predicted Class", "benign"]
    assert not set(names) & set(RESERVED_OUTPUT_COLUMNS) and len(set(names)) == len(names)


def test_logit_columns_stay_unique_even_when_a_class_already_has_the_prefixed_name():
    from data_prep import logit_column_names

    names = logit_column_names(["predicted", "logit_predicted", "logit_logit_predicted"])
    assert len(set(names)) == 3 and "predicted" not in names


def test_ordinary_class_names_are_left_alone():
    from data_prep import logit_column_names

    assert logit_column_names(["low", "mid", "high"]) == ["low", "mid", "high"]
    assert logit_column_names([0, 1]) == ["0", "1"]


# ---------------------------------------------------------------------------------------------- the regression selection score

def test_selection_score_is_spearman_when_it_exists():
    from data_prep import selection_score

    assert selection_score(0.42, [1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) == 0.42


@pytest.mark.parametrize(
    "preds,labels,why",
    [
        ([0.5], [1.5], "a single validation row"),
        ([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0], "constant validation labels"),
        ([5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0], "constant predictions"),
    ],
)
def test_selection_score_falls_back_to_negative_rmse_whenever_spearman_is_undefined(preds, labels, why):
    from scipy import stats

    from data_prep import selection_score

    rho = stats.spearmanr(preds, labels).correlation if len(preds) > 1 else float("nan")
    assert not np.isfinite(rho), why  # the premise: Spearman really is undefined here
    expected = -float(np.sqrt(np.mean((np.array(preds) - np.array(labels)) ** 2)))
    assert selection_score(rho, preds, labels) == pytest.approx(expected) and np.isfinite(expected)


# ---------------------------------------------------------------------------------------------- duplicates are model inputs

def test_sequences_that_differ_only_by_rare_residues_are_duplicates_before_the_split():
    from data_prep import normalize_residues

    base = make_rows(30, seed=3)
    originals = base.copy()
    originals["sequence"] = "X" + originals["sequence"].str[1:]
    twins = base.iloc[:10].copy()
    twins["sequence"] = "B" + twins["sequence"].str[1:]  # spelled with B where the originals have X: the model reads both as X
    mixed = pd.concat([originals, twins], ignore_index=True)
    assert mixed["sequence"].is_unique  # as raw text there is no duplicate at all
    assert normalize_residues(mixed["sequence"]).duplicated().sum() == 10  # but ten rows repeat a model input

    prep = prepare(mixed, "sequence", "label", "regression", seed=1)
    assert prep.duplicates_dropped == 10
    parts = [set(normalize_residues(p["sequence"])) for p in (prep.train, prep.valid, prep.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert normalize_residues(pd.concat([prep.train, prep.valid, prep.test])["sequence"]).is_unique
    assert pd.concat([prep.train, prep.valid, prep.test])["sequence"].str.startswith("X").all()  # first spelling kept, as typed


@pytest.mark.parametrize("prefix, tokens", [
    pytest.param("", 0, id="plain residues"),
    pytest.param("**", 1, id="a two-character unreadable run is one token"),
])
def test_sequences_the_model_truncates_to_the_same_input_are_duplicates(prefix, tokens):
    from data_prep import MAX_RESIDUES, model_input_key

    full = prefix + "A" * (MAX_RESIDUES - tokens)  # exactly the 1022 tokens the model reads
    df = pd.DataFrame({"sequence": [full + "C" * 50, full + "W" * 80, full[:-1] + "D"] + [f"AC{'D' * i}" for i in range(1, 30)],
                       "label": np.random.default_rng(0).normal(size=32)})
    assert df["sequence"].is_unique and model_input_key(df["sequence"]).duplicated().sum() == 1  # the first two share a model input
    prep = prepare(df, "sequence", "label", "regression", seed=1)
    assert prep.duplicates_dropped == 1
    everything = pd.concat([prep.train, prep.valid, prep.test])
    assert model_input_key(everything["sequence"]).is_unique


@pytest.mark.parametrize("seed", range(40))
def test_a_rare_class_always_has_a_training_row(seed):
    df = make_rows(60)
    df["label"] = ["a"] * 30 + ["b"] * 29 + ["c"]  # one row of class c: stratification cannot split it
    prep = prepare(df, "sequence", "label", "classification", seed=seed)
    assert set(prep.train["label"]) == {0, 1, 2}
    assert len(prep.train) + len(prep.valid) + len(prep.test) == 60 and len(prep.valid) and len(prep.test)


@pytest.mark.parametrize("seed", range(20))
def test_a_rare_class_has_a_training_row_in_the_small_data_split_too(seed):
    df = make_rows(12)
    df["label"] = ["a"] * 11 + ["b"]  # fewer than 20 rows: the 80/20 fallback, with a singleton class
    prep = prepare(df, "sequence", "label", "classification", seed=seed)
    assert prep.test is None and set(prep.train["label"]) == {0, 1} and len(prep.valid) > 0


def test_numeric_strings_in_an_object_column_are_converted_before_the_zscore():
    df = make_rows(40, seed=5)
    df["label"] = df["label"].astype(str)  # object dtype holding valid numbers: what validation accepts but cannot use as is
    assert not pd.api.types.is_numeric_dtype(df["label"])  # text (object, or pandas' string dtype): valid numbers, not yet numbers
    prep = prepare(df, "sequence", "label", "regression", seed=1)
    assert prep.train["label"].dtype.kind == "f" and abs(prep.train["label"].mean()) < 1e-9
    assert np.isfinite(prep.target_mean) and prep.target_std > 0


# ---------------------------------------------------------------------------------------------- literal NA spellings in text columns

def test_the_missing_value_list_is_pandas_own_table():
    from data_prep import PANDAS_DEFAULT_NA

    try:
        from pandas._libs.parsers import STR_NA_VALUES
    except ImportError:
        pytest.skip("pandas does not expose its missing-value table in this version")
    assert set(PANDAS_DEFAULT_NA) == set(STR_NA_VALUES)


@pytest.mark.parametrize("names, blank_row", [
    pytest.param(["NA", "None", "null", "binder", "weak"], True, id="missing-value spellings are class names"),
    pytest.param(["001", "1", "01", "2", "2.0"], False, id="numeric formatting is part of the name"),
])
def test_class_names_are_read_as_typed(tmp_path, names, blank_row):
    from data_prep import load_table

    df = pd.DataFrame({"sequence": make_rows(40)["sequence"].tolist(), "label": names * 8})
    if blank_row:
        df.loc[3, "label"] = ""  # a genuinely empty cell is still missing
    table = load_table(write(tmp_path, df), "sequence", "label", "classification")
    assert len(table) == 40 - blank_row and set(table["label"]) == set(names)
    prep = prepare(table, "sequence", "label", "classification", seed=1)
    assert set(prep.classes) == set(names)  # the model can return the labels exactly as they were uploaded


def test_a_sequence_called_na_is_kept(tmp_path):
    from data_prep import load_table, read_label_csv

    df = pd.DataFrame({"sequence": ["NA", "ACDK", "WYVK", "MKLV", "PQRS", "TTAA"], "label": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    path = write(tmp_path, df)
    assert "NA" in load_table(path, "sequence", "label", "regression")["sequence"].tolist()
    assert read_label_csv(path, ["sequence"])["sequence"].tolist()[0] == "NA"  # what the predictor reads


def test_the_real_residue_alphabet_reads_the_same_in_every_case():
    from data_prep import model_input_key, normalize_residues

    assert normalize_residues(pd.Series(["acdeb", "ACDEX", "aCdE"])).tolist() == ["ACDEX", "ACDEX", "ACDE"]
    assert normalize_residues(pd.Series(["stra\u00dfe"])).tolist() == ["STRA\u00dfE"]  # ASCII only: no German sharp s -> SS
    key = model_input_key(pd.Series(["acde", "ACDE", "vwyy", "VWYY", "acdeb"]))
    assert key.tolist()[0] == key.tolist()[1] and key.tolist()[2] == key.tolist()[3]  # lowercase is the same input as uppercase
    assert key.nunique() == 3  # and different sequences stay different (a lowercase run is not one shared unknown token)


def test_characters_the_tokenizer_cannot_read_are_one_unknown_token_per_run():
    from data_prep import model_input_key

    same = ["AC1D", "AC*D", "AC**D", "AC1*2D", "AC\u00e9D"]  # one unreadable run between C and D, whatever it is spelled
    assert model_input_key(pd.Series(same)).nunique() == 1
    assert model_input_key(pd.Series(["ACD", "AC D", "AC\tD", " ACD "])).nunique() == 1  # whitespace is dropped
    other = model_input_key(pd.Series(["AC*D", "ACD", "AC* *D", "A*C*D"]))
    assert other.nunique() == 4  # no run at all, two runs split by whitespace, and two runs split by residues are all different


def test_a_numeric_target_still_treats_na_spellings_as_missing(tmp_path):
    from data_prep import load_table

    df = pd.DataFrame({"sequence": make_rows(10)["sequence"].tolist(),
                       "label": ["1.5", "NA", "N/A", "", "2", "3", "null", "4", "5", "6"]})
    table = load_table(write(tmp_path, df), "sequence", "label", "regression")  # not a "non-numeric" error: those rows are dropped
    assert len(table) == 6 and pd.api.types.is_numeric_dtype(table["label"])

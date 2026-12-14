import numpy as np
import pandas as pd
import pytest

from src.data.clean import (COLUMNS, DataValidationError, add_track_record, clean_split,
                            read_raw, validate)


def test_label_mapping_and_invalid_rows(raw_rows, cfg):
    df = raw_rows.copy()
    df.columns = COLUMNS
    out = clean_split(df, cfg)
    assert len(out) == 5                      # 'nonsense' label dropped
    assert out.set_index("label")["y"].to_dict() == {
        "false": 1, "true": 0, "half-true": 0, "pants-fire": 1, "mostly-true": 0}


def test_wrong_column_count_fails_loudly(tmp_path):
    p = tmp_path / "bad.tsv"
    p.write_text("a\tb\tc\n1\t2\t3\n")
    with pytest.raises(DataValidationError):
        read_raw(p)


def test_too_few_rows_fails_loudly(raw_rows, cfg):
    df = raw_rows.copy()
    df.columns = COLUMNS
    with pytest.raises(DataValidationError):
        validate(df, "train", cfg["labels"]["order"])


def test_quoted_statement_is_not_split(tmp_path):
    """Default CSV quoting keeps a quoted statement containing a newline as ONE row."""
    row = ['0', '1.json', 'false', '"Line one\nline two"'] + ["x"] * 5 + ["1"] * 5 + ["ctx", "just"]
    p = tmp_path / "q.tsv"
    p.write_text("\t".join(row) + "\n")
    assert len(read_raw(p)) == 1


def test_track_record_never_contains_own_label():
    """Flipping a training row's label must not change that row's own history features."""
    rng = np.random.default_rng(0)
    labels = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
    train = pd.DataFrame({"speaker": rng.choice(["a", "b", "c"], 300),
                          "label": rng.choice(labels, 300)})
    t1, _, _ = add_track_record(train, [], folds=5, seed=1)
    flipped = train.copy()
    flipped.loc[0, "label"] = "true" if train.loc[0, "label"] != "true" else "false"
    t2, _, _ = add_track_record(flipped, [], folds=5, seed=1)
    cols = [c for c in t1.columns if c.startswith("hist_")]
    assert (t1.loc[0, cols].to_numpy() == t2.loc[0, cols].to_numpy()).all()


def test_eval_splits_get_counts_from_train_only():
    train = pd.DataFrame({"speaker": ["a"] * 4, "label": ["false"] * 3 + ["true"]})
    test = pd.DataFrame({"speaker": ["a", "new"], "label": ["true", "false"]})
    _, (t,), _ = add_track_record(train, [test], folds=2, seed=0)
    assert t.loc[0, "hist_false"] == 3 and t.loc[0, "hist_true"] == 1
    assert t.loc[1].filter(like="hist_").sum() == 0

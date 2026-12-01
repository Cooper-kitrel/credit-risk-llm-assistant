"""Preprocessing tests: missing values, encoding, scaling, immutability, target, and leakage-safe splitting."""

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    build_preprocessor,
    check_parse_quality,
    clean_chunk,
    credit_history_years,
    feature_columns,
    get_splits,
    map_target,
    parse_emp_length,
    parse_percent,
    parse_term,
)


# ----------------------------------------------------------------------------
# Part 1: row-level cleaning
# ----------------------------------------------------------------------------
def test_target_mapping_keeps_only_final_outcomes(cfg):
    status = pd.Series(["Fully Paid", "Charged Off", "Default", "Current", "In Grace Period", None,
                        "Does not meet the credit policy. Status:Charged Off"], dtype="string")
    t = cfg["target"]
    mapped = map_target(status, t["positive_statuses"], t["negative_statuses"])
    assert mapped.tolist()[:3] == [0, 1, 1]
    assert mapped.iloc[3:6].isna().all()  # open loans and footer rows have no outcome
    assert mapped.iloc[6] == 1


def test_clean_chunk_filters_rows_and_derives_features(cfg, raw_chunk):
    out = clean_chunk(raw_chunk, cfg)
    completed = raw_chunk["loan_status"].isin(cfg["target"]["positive_statuses"] + cfg["target"]["negative_statuses"])
    individual = raw_chunk["application_type"] == "Individual"
    assert len(out) == int((completed & individual).sum())
    assert set(out["default"].unique()) <= {0, 1}
    assert set(out["term_months"].unique()) <= {36.0, 60.0}
    assert (out["fico_score"] == raw_chunk.loc[out.index, "fico_range_low"].astype(float) + 2).all()
    assert set(out["home_ownership"].unique()) <= {"RENT", "MORTGAGE", "OWN", "OTHER"}  # ANY/NONE grouped


def test_parsing_helpers():
    assert parse_term(pd.Series([" 36 months", " 60 months"], dtype="string")).tolist() == [36, 60]
    emp = parse_emp_length(pd.Series(["< 1 year", "10+ years", "3 years", None], dtype="string"))
    assert emp.iloc[:3].tolist() == [0, 10, 3] and np.isnan(emp.iloc[3])
    assert parse_percent(pd.Series(["13.5%", "7", None], dtype="string")).iloc[:2].tolist() == pytest.approx([13.5, 7])
    years = credit_history_years(pd.Series(["Jan-2000"]), pd.Series(["Jan-2010"]))
    assert years.iloc[0] == pytest.approx(10, abs=0.01)


def test_impossible_values_become_missing(cfg, raw_chunk):
    raw = raw_chunk.copy()
    raw["loan_status"] = "Fully Paid"
    raw["application_type"] = "Individual"
    raw.loc[0, "dti"], raw.loc[1, "dti"], raw.loc[2, "annual_inc"] = 999.0, -1.0, 0.0
    out = clean_chunk(raw, cfg)
    assert np.isnan(out.loc[0, "dti"]) and np.isnan(out.loc[1, "dti"]) and np.isnan(out.loc[2, "annual_inc"])


def test_clean_chunk_does_not_modify_input(cfg, raw_chunk):
    before = raw_chunk.copy(deep=True)
    clean_chunk(raw_chunk, cfg)
    pd.testing.assert_frame_equal(raw_chunk, before)


def test_parse_quality_guard_raises_on_format_change():
    with pytest.raises(ValueError, match="failed to parse"):
        check_parse_quality(pd.DataFrame({"issue_d": [pd.NaT] * 10}), ["issue_d"])


# ----------------------------------------------------------------------------
# Part 2: learned preprocessing pipeline
# ----------------------------------------------------------------------------
def test_pipeline_imputes_all_missing_values(cfg, splits):
    pre = build_preprocessor(cfg, "full").set_output(transform="pandas")
    pre.fit(splits["train"])
    messy = splits["val"].head(50).copy()
    messy.loc[messy.index[:10], ["emp_length_years", "revol_util", "dti"]] = np.nan
    messy["home_ownership"] = messy["home_ownership"].astype("object")
    messy.loc[messy.index[:10], "home_ownership"] = None
    out = pre.transform(messy)
    assert not out.isna().any().any()


def test_categoricals_one_hot_encoded(cfg, splits):
    pre = build_preprocessor(cfg, "full").set_output(transform="pandas")
    out = pre.fit_transform(splits["train"])
    purpose_cols = [c for c in out.columns if c.startswith("purpose_")]
    assert len(purpose_cols) == splits["train"]["purpose"].nunique()
    assert set(np.unique(out[purpose_cols].to_numpy())) <= {0.0, 1.0}
    assert (out[purpose_cols].sum(axis=1) == 1).all()  # exactly one category per row
    unseen = splits["val"].head(1).copy()
    unseen["purpose"] = unseen["purpose"].astype("object")
    unseen.loc[unseen.index[0], "purpose"] = "purpose_never_seen"
    assert pre.transform(unseen)[purpose_cols].sum(axis=1).iloc[0] == 0  # ignored, not an error


def test_numeric_features_scaled_to_train_statistics(cfg, splits):
    pre = build_preprocessor(cfg, "full").set_output(transform="pandas")
    out = pre.fit_transform(splits["train"])
    numeric, _ = feature_columns(cfg, "full")
    assert out[numeric].mean().abs().max() < 1e-6
    assert ((out[numeric].std(ddof=0) - 1).abs() < 1e-6).all()
    # annual_inc is log-transformed before scaling (heavy right skew)
    logged = np.log1p(splits["train"]["annual_inc"])
    assert np.corrcoef(out["annual_inc"], logged)[0, 1] == pytest.approx(1.0, abs=1e-6)


def test_pipeline_does_not_modify_input(cfg, splits):
    train = splits["train"].copy(deep=True)
    before = train.copy(deep=True)
    build_preprocessor(cfg, "full").fit_transform(train)
    pd.testing.assert_frame_equal(train, before)


def test_imputer_learns_from_train_only(cfg, splits):
    """Leakage check: imputed medians must come from the training split, not the whole dataset."""
    pre = build_preprocessor(cfg, "full").fit(splits["train"])
    imputer = pre.named_transformers_["num"].named_steps["impute"]
    columns = pre.transformers_[[name for name, *_ in pre.transformers_].index("num")][2]
    learned = dict(zip(columns, imputer.statistics_))
    assert learned["fico_score"] == pytest.approx(splits["train"]["fico_score"].median())


# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------
def test_split_is_60_20_20_stratified_with_no_overlap(cfg, clean_df):
    s = get_splits(cfg, df=clean_df, sample=False)
    total = len(clean_df)
    assert [round(len(s[k]) / total, 2) for k in ("train", "val", "test")] == [0.6, 0.2, 0.2]
    rates = [s[k]["default"].mean() for k in ("train", "val", "test")]
    assert max(rates) - min(rates) < 0.01
    ids = [set(s[k]["id"]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == total


def test_sampling_happens_within_each_split(cfg, clean_df):
    small = {**cfg, "sampling": {"sample_size": 1000}}
    full = get_splits(cfg, df=clean_df, sample=False)
    sampled = get_splits(small, df=clean_df, sample=True)
    assert sum(len(v) for v in sampled.values()) == 1000
    assert set(sampled["test"]["id"]) <= set(full["test"]["id"])  # test rows never leak into train
    assert set(sampled["train"]["id"]) <= set(full["train"]["id"])

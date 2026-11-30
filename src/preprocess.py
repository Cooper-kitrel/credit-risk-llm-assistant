"""Data cleaning and feature engineering for the Lending Club credit risk model.

Part 1: build a clean, compact Parquet file from the raw CSV.
    python -m src.preprocess --config configs/config.yaml

Everything in Part 1 is a deterministic, row-by-row transformation (parsing
strings, fixed mappings, sanity rules). Nothing is learned from the data, so
applying it before the train/val/test split cannot leak information.

Part 2: split and sample (get_splits) and the learned preprocessing pipeline
(build_preprocessor). The split happens FIRST, on the full clean dataset, and
sampling happens inside each split, so test rows are never seen by EDA, the
learning curve, or training. Anything learned from data (imputation values,
scaling, one-hot categories) lives in the pipeline and is fit on train only (D6).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

EMP_LENGTH_MAP = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9,
    "10+ years": 10,
}

# Raw text columns are read as strings so chunks never disagree on dtype.
STRING_COLUMNS = [
    "id", "loan_status", "application_type", "issue_d", "term", "purpose",
    "emp_length", "home_ownership", "earliest_cr_line", "revol_util", "int_rate",
]


# ----------------------------------------------------------------------------
# Config and paths
# ----------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config (defaults to configs/config.yaml)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative: str | Path) -> Path:
    """Resolve a config path relative to the project root, not the current folder."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ----------------------------------------------------------------------------
# Row-level parsing helpers (pure functions: they never modify their input)
# ----------------------------------------------------------------------------
def map_target(status: pd.Series, positive: list[str], negative: list[str]) -> pd.Series:
    """Map loan_status to 1 (default), 0 (repaid) or NaN (outcome unknown / footer row)."""
    mapping = {s: 1 for s in positive} | {s: 0 for s in negative}
    return status.map(mapping).astype("float32")


def parse_term(term: pd.Series) -> pd.Series:
    """' 36 months' -> 36.0"""
    return pd.to_numeric(term.str.extract(r"(\d+)")[0], errors="coerce").astype("float32")


def parse_emp_length(emp_length: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, missing -> NaN."""
    return emp_length.str.strip().map(EMP_LENGTH_MAP).astype("float32")


def parse_percent(values: pd.Series) -> pd.Series:
    """Accept '13.5%', '13.5' or 13.5 and return 13.5 as float."""
    cleaned = values.astype("string").str.replace(
        "%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").astype("float32")


def credit_history_years(earliest_cr_line: pd.Series, issue_d: pd.Series) -> pd.Series:
    """Years between the borrower's first credit line and the loan application date."""
    first = pd.to_datetime(earliest_cr_line, format="%b-%Y", errors="coerce")
    issued = pd.to_datetime(issue_d, format="%b-%Y", errors="coerce")
    years = (issued - first).dt.days / 365.25
    return years.where(years >= 0).astype("float32")


# ----------------------------------------------------------------------------
# Chunk cleaning
# ----------------------------------------------------------------------------
def clean_chunk(chunk: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Filter one raw chunk to completed individual loans and derive model features.

    Returns a NEW dataframe; the input chunk is never modified.
    """
    df = chunk.copy()
    tcfg, ccfg = cfg["target"], cfg["cleaning"]

    # Target: keep only loans with a final outcome (D1)
    df[tcfg["name"]] = map_target(
        df[tcfg["source_column"]], tcfg["positive_statuses"], tcfg["negative_statuses"]
    )
    df = df[df[tcfg["name"]].notna()]

    # Individual applications only (D19)
    is_individual = df["application_type"].str.strip().eq(
        cfg["data"]["application_type"])
    df = df[is_individual.fillna(False).astype(bool)]

    out = pd.DataFrame(index=df.index)
    out["id"] = df["id"].astype("string")
    out["issue_d"] = pd.to_datetime(
        df["issue_d"], format="%b-%Y", errors="coerce")
    out[tcfg["name"]] = df[tcfg["name"]].astype("int8")

    out["loan_amnt"] = pd.to_numeric(
        df["loan_amnt"], errors="coerce").astype("float32")
    out["term_months"] = parse_term(df["term"])

    income = pd.to_numeric(df["annual_inc"], errors="coerce").astype("float32")
    out["annual_inc"] = income.where(income >= ccfg["annual_inc_min_valid"])

    fico_low = pd.to_numeric(df["fico_range_low"], errors="coerce")
    fico_high = pd.to_numeric(df["fico_range_high"], errors="coerce")
    out["fico_score"] = ((fico_low + fico_high) / 2).astype("float32")

    dti = pd.to_numeric(df["dti"], errors="coerce").astype("float32")
    lo, hi = ccfg["dti_valid_range"]
    out["dti"] = dti.where(dti.between(lo, hi))

    out["emp_length_years"] = parse_emp_length(df["emp_length"])
    out["revol_util"] = parse_percent(df["revol_util"])
    for col in ["open_acc", "delinq_2yrs", "inq_last_6mths", "pub_rec"]:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    out["credit_history_years"] = credit_history_years(
        df["earliest_cr_line"], df["issue_d"])
    out["int_rate"] = parse_percent(df["int_rate"])

    out["purpose"] = df["purpose"].str.strip().str.lower()
    home = df["home_ownership"].str.strip().str.upper()
    out["home_ownership"] = home.where(
        ~home.isin(ccfg["home_ownership_other"]), "OTHER")

    return out


# Columns that must parse for (almost) every row. If one doesn't, the raw format
# has changed and we stop loudly instead of silently writing NaNs.
MUST_PARSE = ["issue_d", "loan_amnt", "term_months", "fico_score"]


def check_parse_quality(df: pd.DataFrame, columns: list[str], max_missing: float = 0.01) -> None:
    """Raise if any must-parse column is missing for more than max_missing of rows."""
    for col in columns:
        share = float(df[col].isna().mean())
        if share > max_missing:
            raise ValueError(
                f"{share:.1%} of '{col}' failed to parse (limit {max_missing:.0%}). "
                "The raw file format may differ from what preprocess.py expects."
            )


# ----------------------------------------------------------------------------
# Build the clean dataset
# ----------------------------------------------------------------------------
def build_clean_dataset(cfg: dict) -> pd.DataFrame:
    """Read the raw CSV in chunks, clean each chunk, de-duplicate, and save to Parquet."""
    dcfg = cfg["data"]
    raw_path = resolve_path(dcfg["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {raw_path}. See README 'Get the data' (Kaggle download)."
        )

    usecols = dcfg["raw_columns"]
    dtypes = {c: "string" for c in STRING_COLUMNS if c in usecols}

    raw_rows = 0
    cleaned_chunks = []
    reader = pd.read_csv(raw_path, usecols=usecols,
                         dtype=dtypes, chunksize=dcfg["chunksize"])
    for i, chunk in enumerate(reader, start=1):
        raw_rows += len(chunk)
        cleaned_chunks.append(clean_chunk(chunk, cfg))
        print(f"  chunk {i}: {raw_rows:,} raw rows read", end="\r")
    print()

    df = pd.concat(cleaned_chunks, ignore_index=True)
    check_parse_quality(df, MUST_PARSE)
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset="id").reset_index(drop=True)

    for col in cfg["features"]["categorical"]:
        df[col] = df[col].astype("category")

    out_path = resolve_path(dcfg["processed_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    target = cfg["target"]["name"]
    summary = {
        "raw_rows": int(raw_rows),
        "rows_after_target_and_individual_filter": int(rows_before_dedup),
        "duplicate_ids_removed": int(rows_before_dedup - len(df)),
        "final_rows": int(len(df)),
        "default_rate": round(float(df[target].mean()), 4),
        "issue_date_range": [str(df["issue_d"].min().date()), str(df["issue_d"].max().date())],
        "missing_share_by_column": {
            c: round(float(df[c].isna().mean()), 4) for c in df.columns if df[c].isna().any()
        },
        "processed_path": str(dcfg["processed_path"]),
    }
    summary_path = resolve_path(dcfg["summary_path"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved {len(df):,} rows to {out_path}")
    return df


# ============================================================================
# Part 2: split, sample, and the learned preprocessing pipeline
# ============================================================================
def load_clean_data(cfg: dict) -> pd.DataFrame:
    """Load the Parquet file written by Part 1."""
    path = resolve_path(cfg["data"]["processed_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.preprocess` first.")
    return pd.read_parquet(path)


def split_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split of the FULL clean dataset (60/20/20 by default)."""
    target = cfg["target"]["name"]
    seed = cfg["project"]["random_state"]
    test_size = cfg["split"]["test_size"]
    val_size = cfg["split"]["val_size"]

    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[target], random_state=seed
    )
    # val_size is a fraction of the whole dataset, so rescale it for the remainder
    train, val = train_test_split(
        train_val, test_size=val_size / (1 - test_size),
        stratify=train_val[target], random_state=seed,
    )
    return train, val, test


def stratified_sample(df: pd.DataFrame, n: int, target: str, seed: int) -> pd.DataFrame:
    """Return a stratified random sample of n rows (or df unchanged if n >= len(df))."""
    if n >= len(df):
        return df
    sample, _ = train_test_split(
        df, train_size=n, stratify=df[target], random_state=seed)
    return sample


def get_splits(cfg: dict, df: pd.DataFrame | None = None, sample: bool = True) -> dict:
    """Split first, then (optionally) sample within each split.

    With sample=True, each split is downsampled so the total is sampling.sample_size
    while keeping the 60/20/20 proportions and the default rate.
    Returns {"train": ..., "val": ..., "test": ...}.
    """
    df = load_clean_data(cfg) if df is None else df
    target = cfg["target"]["name"]
    seed = cfg["project"]["random_state"]
    train, val, test = split_data(df, cfg)

    if sample and cfg["sampling"].get("sample_size"):
        total = cfg["sampling"]["sample_size"]
        n_test = round(total * cfg["split"]["test_size"])
        n_val = round(total * cfg["split"]["val_size"])
        n_train = total - n_test - n_val
        train = stratified_sample(train, n_train, target, seed)
        val = stratified_sample(val, n_val, target, seed)
        test = stratified_sample(test, n_test, target, seed)

    splits = {"train": train, "val": val, "test": test}
    assert_no_overlap(splits)
    return {k: v.reset_index(drop=True) for k, v in splits.items()}


def assert_no_overlap(splits: dict) -> None:
    """Fail loudly if any loan id appears in more than one split."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(splits[a]["id"]) & set(splits[b]["id"])
            if shared:
                raise AssertionError(
                    f"{len(shared)} loan ids appear in both {a} and {b}")


def feature_columns(cfg: dict, feature_set: str = "full") -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column lists for a named feature set."""
    features = cfg["features"]["feature_sets"][feature_set]
    categorical = [f for f in features if f in cfg["features"]["categorical"]]
    numeric = [f for f in features if f not in categorical]
    return numeric, categorical


def _to_object(X):
    """Convert categoricals to plain strings (sklearn imputers don't accept pandas 'category')."""
    return X.astype("object").where(X.notna(), np.nan)


def build_preprocessor(cfg: dict, feature_set: str = "full") -> ColumnTransformer:
    """Unfitted ColumnTransformer. Fit it on the training split only.

    - log1p columns: median impute -> log1p -> standardize
    - other numeric: median impute -> standardize
      (no missing-value indicators: in the app, "missing" means the user didn't
      mention a field, which is not the same signal as leaving it blank on a
      Lending Club application, so the model must not learn from missingness)
    - categorical:   most-frequent impute -> one-hot (unknown categories ignored)
    """
    numeric, categorical = feature_columns(cfg, feature_set)
    log_cols = [c for c in cfg["features"]["log_transform"] if c in numeric]
    plain_numeric = [c for c in numeric if c not in log_cols]

    transformers = []
    if log_cols:
        transformers.append(("log_num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), log_cols))
    if plain_numeric:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), plain_numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("to_object", FunctionTransformer(
                _to_object, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the clean Lending Club dataset.")
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG), help="Path to config.yaml")
    args = parser.parse_args()
    build_clean_dataset(load_config(args.config))


if __name__ == "__main__":
    main()

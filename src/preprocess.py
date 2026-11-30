"""Data cleaning and feature engineering for the Lending Club credit risk model.

Part 1 (this stage): build a clean, compact Parquet file from the raw CSV.
    python -m src.preprocess --config configs/config.yaml

Everything in Part 1 is a deterministic, row-by-row transformation (parsing
strings, fixed mappings, sanity rules). Nothing is learned from the data, so
applying it before the train/val/test split cannot leak information.
Anything that IS learned from data (imputation values, scaling, encoding
categories) happens later, inside an sklearn Pipeline fit on train only (D6).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the clean Lending Club dataset.")
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG), help="Path to config.yaml")
    args = parser.parse_args()
    build_clean_dataset(load_config(args.config))


if __name__ == "__main__":
    main()

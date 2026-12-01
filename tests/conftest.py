"""Shared fixtures for the test suite.

Everything here is synthetic, so `pytest tests/ -v` runs in seconds on any machine:
no Lending Club download, no trained model file, and no LLM API key are needed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from src.assistant import ModelBundle
from src.finalize import imputation_defaults, input_ranges
from src.preprocess import build_preprocessor, get_splits, load_config
from src.train import make_model

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "car", "other"]
HOMES = ["RENT", "MORTGAGE", "OWN", "OTHER"]


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


# ----------------------------------------------------------------------------
# Synthetic data
# ----------------------------------------------------------------------------
def make_raw_chunk(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Rows shaped like the raw Lending Club CSV, including its quirks."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "id": [str(i) for i in range(n)],
        "loan_status": rng.choice(["Fully Paid", "Charged Off", "Current", "Late (31-120 days)", "Default",
                                   "Does not meet the credit policy. Status:Fully Paid"], n),
        "application_type": rng.choice(["Individual", "Joint App"], n, p=[0.9, 0.1]),
        "issue_d": rng.choice(["Dec-2015", "Mar-2012", "Jul-2018"], n),
        "loan_amnt": rng.integers(1000, 40000, n).astype(float),
        "term": rng.choice([" 36 months", " 60 months"], n),
        "annual_inc": rng.lognormal(11, 0.5, n).round(0),
        "fico_range_low": rng.integers(660, 840, n).astype(float),
        "dti": rng.uniform(0, 45, n).round(2),
        "purpose": rng.choice(PURPOSES, n),
        "emp_length": rng.choice(["< 1 year", "1 year", "5 years", "10+ years", None], n),
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN", "ANY", "NONE"], n),
        "revol_util": [f"{v:.1f}%" for v in rng.uniform(0, 100, n)],
        "open_acc": rng.integers(1, 30, n).astype(float),
        "delinq_2yrs": rng.integers(0, 3, n).astype(float),
        "inq_last_6mths": rng.integers(0, 5, n).astype(float),
        "pub_rec": rng.integers(0, 2, n).astype(float),
        "earliest_cr_line": rng.choice(["Aug-2003", "Jan-1995", "Dec-2010"], n),
        "int_rate": [f"{v:.2f}%" for v in rng.uniform(5, 30, n)],
    })
    df["fico_range_high"] = df["fico_range_low"] + 4
    df = df.astype({c: "string" for c in ["id", "loan_status", "application_type", "issue_d", "term", "purpose",
                                          "emp_length", "home_ownership", "earliest_cr_line", "revol_util", "int_rate"]})
    return df


def make_clean_df(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Rows shaped like the cleaned Parquet file, with a real signal so models can learn."""
    rng = np.random.default_rng(seed)
    fico = rng.normal(700, 30, n).clip(612, 847)
    dti = rng.uniform(0, 45, n)
    term = rng.choice([36.0, 60.0], n, p=[0.75, 0.25])
    logit = -1.4 + (700 - fico) / 30 + (dti - 18) / 15 + (term == 60) * 0.6
    default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    df = pd.DataFrame({
        "id": pd.array([f"L{i}" for i in range(n)], dtype="string"),
        "issue_d": pd.to_datetime(rng.choice(["2012-03-01", "2014-06-01", "2015-12-01"], n)),
        "default": default,
        "loan_amnt": rng.integers(1000, 40000, n).astype("float32"),
        "term_months": term.astype("float32"),
        "annual_inc": rng.lognormal(11, 0.5, n).astype("float32"),
        "fico_score": fico.astype("float32"),
        "dti": dti.astype("float32"),
        "emp_length_years": rng.integers(0, 11, n).astype("float32"),
        "revol_util": rng.uniform(0, 100, n).astype("float32"),
        "open_acc": rng.integers(1, 30, n).astype("float32"),
        "delinq_2yrs": rng.integers(0, 3, n).astype("float32"),
        "inq_last_6mths": rng.integers(0, 5, n).astype("float32"),
        "pub_rec": rng.integers(0, 2, n).astype("float32"),
        "credit_history_years": rng.uniform(1, 30, n).astype("float32"),
        "int_rate": rng.uniform(5, 30, n).astype("float32"),
        "purpose": pd.Categorical(rng.choice(PURPOSES, n)),
        "home_ownership": pd.Categorical(rng.choice(HOMES, n)),
    })
    # sprinkle missing values like the real data
    df.loc[df.sample(frac=0.06, random_state=seed).index, "emp_length_years"] = np.nan
    df.loc[df.sample(frac=0.01, random_state=seed + 1).index, "revol_util"] = np.nan
    return df


@pytest.fixture
def raw_chunk() -> pd.DataFrame:
    return make_raw_chunk()


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    return make_clean_df()


@pytest.fixture(scope="session")
def splits(cfg, clean_df) -> dict:
    """60/20/20 split of the synthetic data (no sampling)."""
    return get_splits(cfg, df=clean_df, sample=False)


# ----------------------------------------------------------------------------
# A small trained model + metadata, built exactly like the real pipeline
# ----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def trained_pipeline(cfg, splits):
    """XGBoost pipeline trained on synthetic data with the selected experiment's settings."""
    from sklearn.pipeline import Pipeline

    spec = next(e for e in cfg["experiments"] if e["name"] == "xgb_shallow_weighted")
    spec = {**spec, "params": {**spec["params"], "scale_pos_weight": 1, "n_estimators": 150}}
    features = cfg["features"]["feature_sets"]["full"]
    model, _ = make_model(spec, splits["train"]["default"], seed=42)
    pipe = Pipeline([("preprocess", build_preprocessor(cfg, "full")), ("model", model)])
    pipe.fit(splits["train"][features], splits["train"]["default"])
    return pipe


@pytest.fixture(scope="session")
def bundle(cfg, splits, trained_pipeline) -> ModelBundle:
    """A ModelBundle like the one src/finalize.py exports, but built from synthetic data."""
    features = cfg["features"]["feature_sets"]["full"]
    categorical = [f for f in features if f in cfg["features"]["categorical"]]
    metadata = {
        "model_name": "test_model",
        "features": features,
        "categorical_features": categorical,
        "required_features": cfg["features"]["required_for_prediction"],
        "decision_threshold": 0.25,
        "imputation_defaults": imputation_defaults(trained_pipeline),
        "input_ranges": input_ranges(splits["train"], features, categorical),
        "test_metrics": {"observed_default_rate": float(splits["test"]["default"].mean())},
    }
    return ModelBundle(trained_pipeline, metadata)


# ----------------------------------------------------------------------------
# A fake OpenAI-compatible client (no network, no API key)
# ----------------------------------------------------------------------------
class FakeLLM:
    """Returns scripted extraction results as tool calls; records every request.

    explanation: dict returned for the explanation tool call (or a function of the request facts).
    """

    def __init__(self, extractions=(), explanation=None, raise_error=False, text_mode=False):
        self.extractions = list(extractions)
        self.explanation, self.raise_error, self.text_mode = explanation, raise_error, text_mode
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))
        self.models = NS(list=lambda: [NS(id="test-model")])

    def _reply(self, payload: dict):
        if self.text_mode:  # the model ignored the tool and answered in text, with reasoning noise
            return NS(choices=[NS(message=NS(tool_calls=None,
                                             content="<think>reasoning...</think> Sure: " + json.dumps(payload)))])
        return NS(choices=[NS(message=NS(tool_calls=[NS(function=NS(arguments=json.dumps(payload)))],
                                         content=None))])

    def _create(self, **request):
        self.requests.append(request)
        if self.raise_error:
            raise TimeoutError("LLM unavailable")
        tool_name = request["tools"][0]["function"]["name"]
        if tool_name == "record_borrower_details":
            return self._reply(self.extractions.pop(0))
        facts = json.loads(request["messages"][-1]["content"])
        explanation = self.explanation(facts) if callable(self.explanation) else (self.explanation or {})
        return self._reply(explanation)


@pytest.fixture
def fake_llm():
    return FakeLLM

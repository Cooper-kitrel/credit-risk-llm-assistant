"""Model tests.

The first group trains a model with the project's own training code on synthetic data, so it always runs.
The second group checks the real exported model (models/credit_risk_model.joblib); it runs wherever the
model has been built (`python -m src.finalize` or `dvc pull`) and is skipped cleanly otherwise.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.compare_runs import select_best
from src.evaluate import compute_metrics, expected_calibration_error, find_best_threshold
from src.preprocess import get_splits, resolve_path

MIN_SYNTHETIC_AUC = 0.75   # the synthetic data has a strong, known signal
MIN_REAL_TEST_AUC = 0.68   # lower end of the expected range for application-time features (D3)


# ----------------------------------------------------------------------------
# Always run: model trained by the project's code on synthetic data
# ----------------------------------------------------------------------------
def test_predictions_have_correct_type_and_shape(cfg, splits, trained_pipeline):
    X = splits["test"][cfg["features"]["feature_sets"]["full"]]
    proba = trained_pipeline.predict_proba(X)
    assert isinstance(proba, np.ndarray)
    assert proba.shape == (len(X), 2)
    assert np.issubdtype(proba.dtype, np.floating)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1)
    labels = trained_pipeline.predict(X)
    assert labels.shape == (len(X),) and set(np.unique(labels)) <= {0, 1}


def test_model_meets_minimum_performance_on_known_sample(cfg, splits, trained_pipeline):
    X, y = splits["test"][cfg["features"]["feature_sets"]["full"]], splits["test"]["default"]
    auc = roc_auc_score(y, trained_pipeline.predict_proba(X)[:, 1])
    assert auc >= MIN_SYNTHETIC_AUC, f"ROC-AUC {auc:.3f} below {MIN_SYNTHETIC_AUC}"


def test_model_handles_missing_optional_inputs(cfg, trained_pipeline):
    """A chat user may give only the required fields; the pipeline must still predict."""
    features = cfg["features"]["feature_sets"]["full"]
    row = {f: np.nan for f in features}
    row.update(loan_amnt=15000, term_months=36, annual_inc=65000, fico_score=700, dti=16.6,
               purpose="credit_card", home_ownership=None)
    p = trained_pipeline.predict_proba(pd.DataFrame([row])[features])[0, 1]
    assert 0 <= p <= 1


def test_threshold_and_metrics_utilities():
    y = np.array([0, 0, 1, 1, 0, 1])
    proba = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.6])
    threshold = find_best_threshold(y, proba)
    m = compute_metrics(y, proba, threshold)
    assert m["roc_auc"] == 1.0 and m["f1"] == 1.0 and m["tp"] + m["fn"] == 3
    assert expected_calibration_error(np.array([0, 1] * 50), np.full(100, 0.5)) == pytest.approx(0)


def test_selection_rule_breaks_auc_ties_on_calibration(cfg):
    """D22: ineligible feature sets are excluded; near-identical AUCs are tied; lower Brier wins."""
    table = pd.DataFrame([
        {"run_name": "int_rate_run", "feature_set": "full_plus_int_rate", "model_type": "xgboost",
         "val_roc_auc": 0.712, "val_brier": 0.21, "run_id": "a"},
        {"run_name": "weighted", "feature_set": "full", "model_type": "xgboost",
         "val_roc_auc": 0.6968, "val_brier": 0.2158, "run_id": "b"},
        {"run_name": "unweighted", "feature_set": "full", "model_type": "xgboost",
         "val_roc_auc": 0.6967, "val_brier": 0.1462, "run_id": "c"},
        {"run_name": "logreg", "feature_set": "full", "model_type": "logistic_regression",
         "val_roc_auc": 0.6892, "val_brier": 0.1473, "run_id": "d"},
    ])
    selection = select_best(table, cfg)
    assert selection["selected_run_name"] == "unweighted"
    assert {c["run_name"] for c in selection["tied_candidates"]} == {"weighted", "unweighted"}
    assert selection["excluded_runs"][0]["run_name"] == "int_rate_run"


# ----------------------------------------------------------------------------
# Run when the real exported model exists
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def exported(cfg):
    model_path = resolve_path(cfg["finalize"]["model_path"])
    meta_path = resolve_path(cfg["finalize"]["metadata_path"])
    if not model_path.exists() or not meta_path.exists():
        pytest.skip("Exported model not built here (run `python -m src.finalize` or `dvc pull`).")
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))


def _applicant(features, **values):
    row = {f: np.nan for f in features}
    row.update(purpose="debt_consolidation", home_ownership=None, loan_amnt=15000, term_months=36,
               annual_inc=65000, fico_score=700, dti=17)
    row.update(values)
    return pd.DataFrame([row])[features]


def test_exported_model_output_shape_and_range(exported):
    model, meta = exported
    X = pd.concat([_applicant(meta["features"]), _applicant(meta["features"], fico_score=780)], ignore_index=True)
    proba = model.predict_proba(X)
    assert proba.shape == (2, 2) and ((proba >= 0) & (proba <= 1)).all()
    assert 0 < meta["decision_threshold"] < 1


def test_exported_model_behaves_sensibly(exported):
    """All else equal, a much better credit score and a shorter term should mean lower default risk."""
    model, meta = exported
    p = lambda **kw: model.predict_proba(_applicant(meta["features"], **kw))[0, 1]
    assert p(fico_score=800) < p(fico_score=670)
    assert p(term_months=36) < p(term_months=60)


def test_exported_model_meets_minimum_auc_on_test_split(cfg, exported):
    path = resolve_path(cfg["data"]["processed_path"])
    if not path.exists():
        pytest.skip("Processed data not available (run `python -m src.preprocess`).")
    model, meta = exported
    test = get_splits(cfg)["test"]  # the same held-out split used in finalize.py
    auc = roc_auc_score(test[cfg["target"]["name"]], model.predict_proba(test[meta["features"]])[:, 1])
    assert auc >= MIN_REAL_TEST_AUC, f"test ROC-AUC {auc:.3f} below {MIN_REAL_TEST_AUC}"

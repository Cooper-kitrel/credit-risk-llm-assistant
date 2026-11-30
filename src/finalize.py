"""Finalize the selected model for the app.

    python -m src.finalize        (run after `python -m src.compare_runs`)

Steps (D7, D8, D5):
  1. Load the run chosen by compare_runs (reports/model_selection.json) from MLflow.
  2. Check calibration on VALIDATION. If ECE exceeds the configured limit, fit a
     sigmoid calibrator on validation (monotonic, so ROC-AUC is unchanged).
  3. Re-tune the decision threshold on VALIDATION.
  4. Score the TEST split exactly once with the final model and threshold.
  5. Out-of-time check: retrain the same configuration on 36-month loans issued
     2012-2014 and score 2015 loans. Uses only train+val rows; test is never touched.
  6. Export the model + metadata the app needs (threshold, features, input ranges,
     default values used for missing inputs) and log a final MLflow run.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.evaluate import (
    compute_metrics,
    expected_calibration_error,
    find_best_threshold,
    prefixed,
    save_evaluation_plots,
)
from src.preprocess import DEFAULT_CONFIG, PROJECT_ROOT, get_splits, load_config, resolve_path
from src.train import setup_mlflow


def load_selection(cfg: dict) -> dict:
    path = resolve_path(cfg["reports"]["selection_json"])
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python -m src.compare_runs` first.")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Out-of-time robustness check (D5)
# ----------------------------------------------------------------------------
def out_of_time_check(pipeline, features: list[str], cfg: dict) -> dict:
    """Retrain the selected configuration on older loans and score a later year.

    Built only from the train+val partitions of the full split, so the test split
    is never used. 'In-time' = a random holdout from the same 2012-2014 years,
    for an apples-to-apples comparison with the 2015 'out-of-time' score.
    """
    ocfg = cfg["finalize"]["out_of_time"]
    target = cfg["target"]["name"]
    seed = cfg["project"]["random_state"]

    full = get_splits(cfg, sample=False)
    pool = pd.concat([full["train"], full["val"]], ignore_index=True)
    pool = pool[pool["term_months"] == ocfg["term_months"]]
    year = pool["issue_d"].dt.year
    first, last = ocfg["train_years"]
    older = pool[year.between(first, last)]
    later = pool[year == ocfg["test_year"]]
    if older.empty or later.empty:
        return {"oot_status": "skipped: not enough loans in the configured years"}

    fit_part, in_time = train_test_split(older, test_size=0.25, stratify=older[target], random_state=seed)
    fit_part = fit_part.sample(n=min(len(fit_part), ocfg["train_rows"]), random_state=seed)
    in_time = in_time.sample(n=min(len(in_time), ocfg["test_rows"]), random_state=seed)
    later = later.sample(n=min(len(later), ocfg["test_rows"]), random_state=seed)

    model = clone(pipeline)
    est = pipeline.named_steps["model"]
    if hasattr(est, "best_iteration") and est.get_params().get("early_stopping_rounds"):
        # reuse the tree count early stopping found; no validation set is needed here
        model.set_params(model__n_estimators=int(est.best_iteration) + 1,
                         model__early_stopping_rounds=None)
    model.fit(fit_part[features], fit_part[target])

    auc_in = roc_auc_score(in_time[target], model.predict_proba(in_time[features])[:, 1])
    auc_out = roc_auc_score(later[target], model.predict_proba(later[features])[:, 1])
    return {
        "oot_train_years": f"{first}-{last}",
        "oot_test_year": ocfg["test_year"],
        "oot_term_months": ocfg["term_months"],
        "oot_train_rows": len(fit_part),
        "oot_in_time_roc_auc": round(float(auc_in), 4),
        "oot_out_of_time_roc_auc": round(float(auc_out), 4),
        "oot_auc_drop": round(float(auc_in - auc_out), 4),
        "oot_in_time_default_rate": round(float(in_time[target].mean()), 4),
        "oot_out_of_time_default_rate": round(float(later[target].mean()), 4),
    }


# ----------------------------------------------------------------------------
# Metadata the app needs
# ----------------------------------------------------------------------------
def imputation_defaults(pipeline) -> dict:
    """Values the pipeline fills in for missing inputs (learned from train)."""
    pre = pipeline.named_steps["preprocess"]
    defaults = {}
    for name, transformer, columns in pre.transformers_:
        if name == "remainder" or not hasattr(transformer, "named_steps"):
            continue
        stats = transformer.named_steps["impute"].statistics_
        for col, value in zip(columns, stats):
            value = value.item() if hasattr(value, "item") else value
            defaults[col] = round(value, 4) if isinstance(value, float) else value
    return defaults


def input_ranges(train: pd.DataFrame, features: list[str], categorical: list[str]) -> dict:
    """Observed training ranges, used by the app to validate user inputs."""
    numeric = {}
    for col in [f for f in features if f not in categorical]:
        s = train[col].dropna()
        numeric[col] = {k: round(float(v), 2) for k, v in
                        {"min": s.min(), "p01": s.quantile(0.01), "median": s.median(),
                         "p99": s.quantile(0.99), "max": s.max()}.items()}
    categories = {col: sorted(train[col].dropna().astype(str).unique().tolist()) for col in categorical}
    return {"numeric": numeric, "categorical": categories}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def finalize(cfg: dict) -> dict:
    fcfg, rcfg = cfg["finalize"], cfg["reports"]
    target = cfg["target"]["name"]
    selection = load_selection(cfg)
    run_id = selection["selected_run_id"]
    feature_set = selection["selected_feature_set"]
    features = cfg["features"]["feature_sets"][feature_set]
    categorical = [f for f in features if f in cfg["features"]["categorical"]]

    setup_mlflow(cfg)
    print(f"Loading selected run {selection['selected_run_name']} ({run_id})...")
    pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    splits = get_splits(cfg)  # identical splits to training (same seed and config)
    X_val, y_val = splits["val"][features], splits["val"][target]
    X_test, y_test = splits["test"][features], splits["test"][target]

    # 2. calibration check on validation
    raw_val = pipeline.predict_proba(X_val)[:, 1]
    ece_before = expected_calibration_error(y_val, raw_val)
    calibrated = ece_before > fcfg["calibration_ece_threshold"]
    if calibrated:
        model = CalibratedClassifierCV(pipeline, method=fcfg["calibration_method"], cv="prefit")
        model.fit(X_val, y_val)
    else:
        model = pipeline
    val_proba = model.predict_proba(X_val)[:, 1]
    ece_after = expected_calibration_error(y_val, val_proba)
    print(f"Validation ECE {ece_before:.4f} -> "
          f"{'calibrated (' + fcfg['calibration_method'] + ')' if calibrated else 'no calibration needed'}"
          f"{f' -> {ece_after:.4f}' if calibrated else ''}")

    # 3. threshold on validation
    threshold = find_best_threshold(y_val, val_proba, cfg["evaluation"]["threshold_metric"])
    val_metrics = compute_metrics(y_val, val_proba, threshold)

    # 4. the single final test evaluation
    test_proba = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold)
    plot_path = save_evaluation_plots(y_test, test_proba, threshold,
                                      f"Final model: {selection['selected_run_name']} (test split)",
                                      resolve_path(rcfg["final_plot"]))
    print(f"Test ROC-AUC {test_metrics['roc_auc']:.4f} | PR-AUC {test_metrics['pr_auc']:.4f} | "
          f"F1 {test_metrics['f1']:.4f} | Brier {test_metrics['brier']:.4f} | ECE {test_metrics['ece']:.4f}")

    # 5. out-of-time robustness
    print("Running out-of-time check...")
    oot = out_of_time_check(pipeline, features, cfg)
    print(json.dumps(oot, indent=2))

    # 6. export for the app
    metadata = {
        "model_name": selection["selected_run_name"],
        "mlflow_run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_set": feature_set,
        "features": features,
        "categorical_features": categorical,
        "required_features": cfg["features"]["required_for_prediction"],
        "target": {"name": target, "positive_class": "default (charged off)",
                   "app_reports": "P(repaid) = 1 - P(default)"},
        "decision_threshold": round(threshold, 4),
        "calibration": {"applied": bool(calibrated), "method": fcfg["calibration_method"] if calibrated else None,
                        "val_ece_before": round(ece_before, 4), "val_ece_after": round(ece_after, 4)},
        "imputation_defaults": imputation_defaults(pipeline),
        "input_ranges": input_ranges(splits["train"], features, categorical),
        "validation_metrics": {k: round(float(v), 4) for k, v in val_metrics.items()},
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "out_of_time": oot,
        "library_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    model_path, meta_path = resolve_path(fcfg["model_path"]), resolve_path(fcfg["metadata_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    final_report = {k: metadata[k] for k in
                    ["model_name", "mlflow_run_id", "decision_threshold", "calibration",
                     "validation_metrics", "test_metrics", "out_of_time"]}
    resolve_path(rcfg["final_metrics_json"]).write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    # final MLflow run
    with mlflow.start_run(run_name=f"FINAL_{selection['selected_run_name']}"):
        mlflow.set_tags({"stage": "final", "selected_from_run": run_id})
        mlflow.log_params({"selected_run_name": selection["selected_run_name"], "feature_set": feature_set,
                           "calibration_applied": calibrated,
                           "calibration_method": fcfg["calibration_method"] if calibrated else "none"})
        mlflow.log_metrics({"decision_threshold": threshold, "val_ece_before_calibration": ece_before,
                            **prefixed(val_metrics, "val"), **prefixed(test_metrics, "test"),
                            **{k: v for k, v in oot.items() if isinstance(v, float)}})
        for path in [plot_path, resolve_path(rcfg["selection_json"]), resolve_path(rcfg["comparison_md"]), meta_path]:
            mlflow.log_artifact(str(path))
        example = X_val.head(5).astype({c: "object" for c in categorical})
        mlflow.sklearn.log_model(
            model, artifact_path="model",
            signature=infer_signature(example, model.predict_proba(example)[:, 1]),
            input_example=example,
            pip_requirements=str(PROJECT_ROOT / "requirements.txt"),
            registered_model_name=fcfg["registered_model_name"],
        )

    print(f"\nSaved model    -> {fcfg['model_path']}")
    print(f"Saved metadata -> {fcfg['metadata_path']}")
    print(f"Saved report   -> {rcfg['final_metrics_json']} and {rcfg['final_plot']}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate, test, and export the selected model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    finalize(load_config(args.config))


if __name__ == "__main__":
    main()

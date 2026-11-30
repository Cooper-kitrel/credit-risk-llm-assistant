from __future__ import annotations
import argparse
import json
import tempfile
import time
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.evaluate import compute_metrics, find_best_threshold, prefixed, save_evaluation_plots
from src.preprocess import (
    DEFAULT_CONFIG,
    PROJECT_ROOT,
    build_preprocessor,
    get_splits,
    load_config,
    resolve_path,
)

"""Train every experiment in configs/config.yaml and log each one to MLflow.
 
    python -m src.train                      # run all experiments
    python -m src.train --only xgb_shallow_weighted logreg_baseline
 
For each experiment (one MLflow run):
  1. Fit the preprocessing pipeline on the TRAIN split only (D6).
  2. Fit the model on the transformed train split. XGBoost early stopping
     watches the validation split (validation is for tuning; test is untouched).
  3. Tune the decision threshold on VALIDATION (max F1 for the default class).
  4. Score validation and test with that threshold; log every metric.
  5. Log hyperparameters, data version, evaluation plots, and the fitted
     pipeline (preprocessing + model) as the run's model artifact.
"""


# ----------------------------------------------------------------------------
# MLflow setup
# ----------------------------------------------------------------------------
def tracking_uri(cfg: dict) -> str:
    """Make a relative sqlite URI absolute so runs land in the project's mlflow.db."""
    uri = cfg["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        return prefix + (PROJECT_ROOT / uri[len(prefix):]).as_posix()
    return uri


def setup_mlflow(cfg: dict) -> str:
    mlflow.set_tracking_uri(tracking_uri(cfg))
    name = cfg["mlflow"]["experiment_name"]
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        artifact_root = (PROJECT_ROOT / "mlartifacts").as_uri()
        experiment_id = mlflow.create_experiment(
            name, artifact_location=artifact_root)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


# ----------------------------------------------------------------------------
# Data version
# ----------------------------------------------------------------------------
def data_version(cfg: dict, splits: dict) -> dict:
    """Describe exactly which data a run used (rubric: 'data version or description')."""
    raw_path = resolve_path(cfg["data"]["raw_path"])
    dvc_file = raw_path.with_name(raw_path.name + ".dvc")
    raw_md5 = "unknown"
    if dvc_file.exists():
        outs = yaml.safe_load(dvc_file.read_text(
            encoding="utf-8")).get("outs", [{}])
        raw_md5 = outs[0].get("md5", "unknown")
    target = cfg["target"]["name"]
    return {
        "data_source": "Lending Club accepted loans 2007-2018Q4 (Kaggle wordsforthewise/lending-club)",
        "data_raw_dvc_md5": raw_md5,
        "data_sample_size": cfg["sampling"]["sample_size"],
        "data_split": f"train/val/test = {1 - cfg['split']['test_size'] - cfg['split']['val_size']:.2f}/"
        f"{cfg['split']['val_size']:.2f}/{cfg['split']['test_size']:.2f} (stratified, split-then-sample)",
        "data_random_state": cfg["project"]["random_state"],
        "data_train_rows": len(splits["train"]),
        "data_val_rows": len(splits["val"]),
        "data_test_rows": len(splits["test"]),
        "data_train_default_rate": round(float(splits["train"][target].mean()), 4),
    }


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def make_model(spec: dict, y_train: pd.Series, seed: int):
    """Build an unfitted estimator from a config entry. Returns (model, resolved_params)."""
    params = dict(spec.get("params", {}))
    kind = spec["model"]

    if kind == "logistic_regression":
        return LogisticRegression(random_state=seed, **params), params
    if kind == "random_forest":
        return RandomForestClassifier(random_state=seed, **params), params
    if kind == "xgboost":
        if params.get("scale_pos_weight") == "auto":
            # computed on the TRAINING split only (D8)
            params["scale_pos_weight"] = round(
                float((y_train == 0).sum() / (y_train == 1).sum()), 4)
        params.setdefault("eval_metric", "auc")
        return XGBClassifier(random_state=seed, **params), params
    if kind == "mlp":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        return MLPClassifier(random_state=seed, **params), params
    raise ValueError(f"Unknown model type: {kind}")


# ----------------------------------------------------------------------------
# One experiment = one MLflow run
# ----------------------------------------------------------------------------
def run_experiment(spec: dict, cfg: dict, splits: dict, version: dict) -> dict:
    target = cfg["target"]["name"]
    seed = cfg["project"]["random_state"]
    feature_set = spec["feature_set"]
    features = cfg["features"]["feature_sets"][feature_set]
    categorical = [f for f in features if f in cfg["features"]["categorical"]]

    X_train, y_train = splits["train"][features], splits["train"][target]
    X_val, y_val = splits["val"][features], splits["val"][target]
    X_test, y_test = splits["test"][features], splits["test"][target]

    with mlflow.start_run(run_name=spec["name"]) as run:
        start = time.perf_counter()

        # 1. preprocessing fit on train only
        preprocessor = build_preprocessor(cfg, feature_set)
        Xt_train = preprocessor.fit_transform(X_train)
        Xt_val = preprocessor.transform(X_val)

        # 2. model
        model, resolved = make_model(spec, y_train, seed)
        if spec["model"] == "xgboost" and resolved.get("early_stopping_rounds"):
            model.fit(Xt_train, y_train, eval_set=[
                      (Xt_val, y_val)], verbose=False)
        else:
            model.fit(Xt_train, y_train)
        pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
        train_seconds = time.perf_counter() - start

        # 3. threshold on validation only
        val_proba = pipeline.predict_proba(X_val)[:, 1]
        threshold = find_best_threshold(
            y_val, val_proba, cfg["evaluation"]["threshold_metric"])

        # 4. metrics (same threshold for val and test)
        test_proba = pipeline.predict_proba(X_test)[:, 1]
        val_metrics = compute_metrics(y_val, val_proba, threshold)
        test_metrics = compute_metrics(y_test, test_proba, threshold)

        # 5. log everything
        mlflow.set_tags(
            {"stage": "experiment", "model_type": spec["model"], "feature_set": feature_set})
        mlflow.log_params({
            "model_type": spec["model"],
            "feature_set": feature_set,
            "n_input_features": len(features),
            "n_model_features": int(Xt_train.shape[1]),
            **{f"model__{k}": v for k, v in resolved.items()},
            **version,
        })
        if spec["model"] == "xgboost" and resolved.get("early_stopping_rounds"):
            mlflow.log_metric("best_iteration", int(model.best_iteration))
        if spec["model"] == "mlp":
            mlflow.log_metric("mlp_n_iter", int(model.n_iter_))
        mlflow.log_metrics({
            "decision_threshold": threshold,
            "train_seconds": train_seconds,
            **prefixed(val_metrics, "val"),
            **prefixed(test_metrics, "test"),
        })

        with tempfile.TemporaryDirectory() as tmp:
            for split, y, proba in [("val", y_val, val_proba), ("test", y_test, test_proba)]:
                plot = save_evaluation_plots(y, proba, threshold, f"{spec['name']} ({split})",
                                             Path(tmp) / f"evaluation_{split}.png")
                mlflow.log_artifact(str(plot), artifact_path="plots")
        mlflow.log_artifact(
            str(resolve_path(cfg["data"]["summary_path"])), artifact_path="data")
        mlflow.log_dict(spec, "experiment_spec.json")

        # model signature uses plain strings for categoricals (what the app will send)
        example = X_val.head(5).astype({c: "object" for c in categorical})
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=infer_signature(
                example, pipeline.predict_proba(example)[:, 1]),
            input_example=example,
            pip_requirements=str(PROJECT_ROOT / "requirements.txt"),
        )

        result = {"run_name": spec["name"], "run_id": run.info.run_id,
                  "val_roc_auc": val_metrics["roc_auc"], "val_pr_auc": val_metrics["pr_auc"],
                  "val_f1": val_metrics["f1"], "val_brier": val_metrics["brier"],
                  "test_roc_auc": test_metrics["roc_auc"], "seconds": round(train_seconds, 1)}
        print(f"  {spec['name']:<34} val AUC {val_metrics['roc_auc']:.4f} | "
              f"val F1 {val_metrics['f1']:.4f} | {train_seconds:6.1f}s")
        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train all configured experiments with MLflow tracking.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--only", nargs="*",
                        help="Run only these experiment names")
    args = parser.parse_args()

    cfg = load_config(args.config)
    experiments = cfg["experiments"]
    if args.only:
        unknown = set(args.only) - {e["name"] for e in experiments}
        if unknown:
            raise SystemExit(f"Unknown experiment name(s): {sorted(unknown)}")
        experiments = [e for e in experiments if e["name"] in args.only]

    print("Loading data and building splits (split first, then sample)...")
    splits = get_splits(cfg)
    version = data_version(cfg, splits)
    print(json.dumps({k: v for k, v in version.items()
          if k.startswith("data_") and "rows" in k}, indent=2))

    setup_mlflow(cfg)
    print(f"MLflow tracking: {tracking_uri(cfg)}")
    print(f"Running {len(experiments)} experiment(s)...")
    results = [run_experiment(spec, cfg, splits, version)
               for spec in experiments]

    table = pd.DataFrame(results).sort_values("val_roc_auc", ascending=False)
    print("\nResults (sorted by validation ROC-AUC; test shown for reference only):")
    metric_cols = [c for c in table.columns if c.startswith(("val_", "test_"))]
    table[metric_cols] = table[metric_cols].round(4)
    print(table.drop(columns="run_id").to_string(index=False))


if __name__ == "__main__":
    main()

"""Compare MLflow experiment runs and pick the best model programmatically.

    python -m src.compare_runs

Uses mlflow.search_runs() to query every experiment run, applies the selection
rule from configs/config.yaml (D22), and writes:
  - reports/experiment_comparison.csv / .md   (all runs, key metrics)
  - reports/model_selection.json              (the winner and the reasoning)

Selection rule (validation metrics only; test metrics are shown for reference):
  1. Only runs whose feature set is in selection.eligible_feature_sets.
  2. Rank by evaluation.selection_metric (validation ROC-AUC).
  3. Runs within selection.auc_tie_tolerance of the best are treated as tied.
  4. Ties are broken by the lowest selection.tie_breaker (validation Brier score).
"""

from __future__ import annotations

import argparse
import json

import mlflow
import pandas as pd

from src.preprocess import DEFAULT_CONFIG, load_config, resolve_path
from src.train import tracking_uri

REPORT_COLUMNS = {
    "tags.mlflow.runName": "run_name",
    "params.model_type": "model_type",
    "params.feature_set": "feature_set",
    "metrics.val_roc_auc": "val_roc_auc",
    "metrics.val_pr_auc": "val_pr_auc",
    "metrics.val_f1": "val_f1",
    "metrics.val_precision": "val_precision",
    "metrics.val_recall": "val_recall",
    "metrics.val_brier": "val_brier",
    "metrics.val_ece": "val_ece",
    "metrics.decision_threshold": "threshold",
    "metrics.test_roc_auc": "test_roc_auc",
    "metrics.test_pr_auc": "test_pr_auc",
    "metrics.test_f1": "test_f1",
    "metrics.train_seconds": "train_seconds",
    "run_id": "run_id",
}


def fetch_runs(cfg: dict) -> pd.DataFrame:
    """All experiment runs, newest run per name, sorted by validation ROC-AUC."""
    mlflow.set_tracking_uri(tracking_uri(cfg))
    metric = cfg["evaluation"]["selection_metric"]  # e.g. val_roc_auc
    runs = mlflow.search_runs(
        experiment_names=[cfg["mlflow"]["experiment_name"]],
        filter_string="tags.stage = 'experiment' and attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} DESC"],
    )
    if runs.empty:
        raise SystemExit("No finished experiment runs found. Run `python -m src.train` first.")
    # if an experiment was trained more than once, keep only its latest run
    runs = (runs.sort_values("start_time", ascending=False)
                .drop_duplicates(subset="tags.mlflow.runName", keep="first"))
    table = runs[list(REPORT_COLUMNS)].rename(columns=REPORT_COLUMNS)
    return table.sort_values(metric, ascending=False).reset_index(drop=True)


def select_best(table: pd.DataFrame, cfg: dict) -> dict:
    """Apply the D22 selection rule and return the winner plus the reasoning."""
    scfg = cfg["selection"]
    metric = cfg["evaluation"]["selection_metric"]
    eligible = table[table["feature_set"].isin(scfg["eligible_feature_sets"])]
    if eligible.empty:
        raise SystemExit(f"No runs use an eligible feature set {scfg['eligible_feature_sets']}.")

    best_auc = eligible[metric].max()
    tied = eligible[eligible[metric] >= best_auc - scfg["auc_tie_tolerance"]]
    winner = tied.sort_values([scfg["tie_breaker"], metric], ascending=[True, False]).iloc[0]

    excluded = table[~table["feature_set"].isin(scfg["eligible_feature_sets"])]
    return {
        "selected_run_name": winner["run_name"],
        "selected_run_id": winner["run_id"],
        "selected_model_type": winner["model_type"],
        "selected_feature_set": winner["feature_set"],
        "selected_val_roc_auc": round(float(winner["val_roc_auc"]), 4),
        "selected_val_brier": round(float(winner[scfg["tie_breaker"]]), 4),
        "rule": {
            "eligible_feature_sets": scfg["eligible_feature_sets"],
            "auc_tie_tolerance": scfg["auc_tie_tolerance"],
            "tie_breaker": scfg["tie_breaker"],
        },
        "best_eligible_val_roc_auc": round(float(best_auc), 4),
        "tied_candidates": [
            {"run_name": r.run_name, "val_roc_auc": round(float(r.val_roc_auc), 4),
             scfg["tie_breaker"]: round(float(r[scfg["tie_breaker"]]), 4)}
            for _, r in tied.iterrows()
        ],
        "excluded_runs": [
            {"run_name": r.run_name, "feature_set": r.feature_set,
             "val_roc_auc": round(float(r.val_roc_auc), 4),
             "reason": "feature set not eligible for the app (measurement run)"}
            for _, r in excluded.iterrows()
        ],
    }


def write_reports(table: pd.DataFrame, selection: dict, cfg: dict) -> None:
    rcfg = cfg["reports"]
    shown = table.drop(columns="run_id").copy()
    metric_cols = shown.columns.difference(["run_name", "model_type", "feature_set", "train_seconds"])
    shown[metric_cols] = shown[metric_cols].round(4)
    shown["train_seconds"] = shown["train_seconds"].round(1)
    shown.insert(0, "selected", (table["run_name"] == selection["selected_run_name"]).map({True: "<- selected", False: ""}))

    csv_path = resolve_path(rcfg["comparison_csv"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    shown.to_csv(csv_path, index=False)

    lines = ["# Experiment comparison", "",
             "Generated by `python -m src.compare_runs` from MLflow (`mlflow.search_runs`). "
             "Sorted by validation ROC-AUC. Selection uses validation metrics only; test metrics "
             "are shown for reference.", "",
             "| " + " | ".join(shown.columns) + " |",
             "|" + "|".join(["---"] * len(shown.columns)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    tied = ", ".join(f"`{c['run_name']}`" for c in selection["tied_candidates"])
    lines += ["", "## Selection", "",
              f"- Eligible feature sets: {selection['rule']['eligible_feature_sets']}",
              f"- Best eligible validation ROC-AUC: {selection['best_eligible_val_roc_auc']}",
              f"- Tied within {selection['rule']['auc_tie_tolerance']}: {tied}",
              f"- Tie-breaker: lowest `{selection['rule']['tie_breaker']}`",
              f"- **Selected: `{selection['selected_run_name']}`** "
              f"(val ROC-AUC {selection['selected_val_roc_auc']}, "
              f"{selection['rule']['tie_breaker']} {selection['selected_val_brier']})"]
    resolve_path(rcfg["comparison_md"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    resolve_path(rcfg["selection_json"]).write_text(json.dumps(selection, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MLflow runs and select the best model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)

    table = fetch_runs(cfg)
    selection = select_best(table, cfg)
    write_reports(table, selection, cfg)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.drop(columns="run_id").round(4).to_string(index=False))
    print(f"\nTied within {selection['rule']['auc_tie_tolerance']} AUC of the best eligible run:")
    for c in selection["tied_candidates"]:
        print(f"  {c['run_name']:<34} val AUC {c['val_roc_auc']:.4f} | "
              f"{selection['rule']['tie_breaker']} {c[selection['rule']['tie_breaker']]:.4f}")
    print(f"\nSelected: {selection['selected_run_name']} (run {selection['selected_run_id']})")
    print(f"Reports written to {cfg['reports']['comparison_csv']}, "
          f"{cfg['reports']['comparison_md']}, {cfg['reports']['selection_json']}")


if __name__ == "__main__":
    main()

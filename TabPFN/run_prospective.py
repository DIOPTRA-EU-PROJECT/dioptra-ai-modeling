"""
Prospective-cohort experiments for the TabPFN benchmark.

Grid: {binary, 4-class} x {cohort 199, cohort 226} x {risk-only, matched}
= 8 experiment cells, each benchmarking TabPFN / RandomForest / XGBoost / SVM
with stratified k-fold cross-validation.

Run from the project root (dioptra-ai-modeling/):

    # everything (8 cells, saves all figures + a markdown results block)
    python TabPFN/run_prospective.py --save_fig

    # a single cell
    python TabPFN/run_prospective.py --cohort 199 --variables matched --classes 2 --save_fig

Outputs land in TabPFN/prospective/<cohort>/<variables>/<binary|multiclass>/:
    model_comparison_grouped.png
    model_comparison_subplots.png
    feature_importance_rf.png
    results.txt / results.csv
And a combined markdown table block at TabPFN/prospective/results_tables.md.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for headless / WSL)
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, make_scorer,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from tabpfn import TabPFNClassifier

from prospective_data import load_dataset, COHORTS

RANDOM_STATE = 42
ROOT_OUT = os.path.join("TabPFN", "prospective")


# ---------------------------------------------------------------------------
# Models / metrics
# ---------------------------------------------------------------------------

def build_models():
    return [
        ("TabPFN", TabPFNClassifier(random_state=RANDOM_STATE)),
        ("RandomForest", RandomForestClassifier(random_state=RANDOM_STATE)),
        ("XGBoost", XGBClassifier(random_state=RANDOM_STATE)),
        ("SVM", SVC(probability=True, random_state=RANDOM_STATE)),
    ]


def build_scoring(classes):
    if classes == 2:
        scoring = {
            "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
            "balanced_accuracy": "balanced_accuracy",
            "accuracy": "accuracy",
            "recall": make_scorer(recall_score, average="binary", zero_division=0),
            "precision": make_scorer(precision_score, average="binary", zero_division=0),
            "f1": make_scorer(f1_score, average="binary", zero_division=0),
        }
        metrics = ["roc_auc", "balanced_accuracy", "accuracy", "recall", "precision", "f1"]
    else:
        scoring = {
            "roc_auc_ovr": make_scorer(roc_auc_score, response_method="predict_proba",
                                       multi_class="ovr", average="macro"),
            "balanced_accuracy": "balanced_accuracy",
            "accuracy": "accuracy",
            "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
            "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
            "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
        }
        metrics = ["roc_auc_ovr", "balanced_accuracy", "accuracy",
                   "recall_macro", "precision_macro", "f1_macro"]
    return scoring, metrics


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def run_cv(models, X, y, scoring, cv=5):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in models:
        cv_res = cross_validate(model, X, y, cv=skf, scoring=scoring,
                                n_jobs=1, verbose=0, return_train_score=False)
        results[name] = {}
        for metric in scoring:
            vals = cv_res[f"test_{metric}"]
            results[name][metric] = np.mean(vals)
            results[name][f"{metric}_std"] = np.std(vals)
    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(results, metrics, cv, title, output_path, save_fig):
    models = results["Model"].tolist()
    x = np.arange(len(models))
    n_metrics = len(metrics)
    bar_width = 0.8 / n_metrics

    # grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, metric in enumerate(metrics):
        means = results[metric].values
        stds = results[f"{metric}_std"].values
        offset = (i - n_metrics / 2 + 0.5) * bar_width
        ax.bar(x + offset, means, bar_width, yerr=stds, label=metric, capsize=3)
    ax.set_title(f"{title}\nModel Comparison ({cv}-fold CV, mean ± std)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(title="Metric", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    if save_fig:
        fig.savefig(os.path.join(output_path, "model_comparison_grouped.png"), dpi=300)
    plt.close(fig)

    # per-metric subplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for i, metric in enumerate(metrics):
        ax = axes[i]
        means = results[metric].values
        stds = results[f"{metric}_std"].values
        ax.bar(range(len(models)), means, yerr=stds, capsize=4, color="C0")
        ax.set_title(metric)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=15, ha="right")
        best = means.max()
        ax.axhline(y=best, color="red", linestyle="dotted", linewidth=1)
        ax.text(0.5, best + 0.02, f"Best: {best:.2f}", color="red",
                ha="center", va="bottom", transform=ax.get_yaxis_transform())
    fig.suptitle(title)
    plt.tight_layout()
    if save_fig:
        fig.savefig(os.path.join(output_path, "model_comparison_subplots.png"), dpi=300)
    plt.close(fig)


def plot_importance_rf(X, y, title, output_path, save_fig):
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    rf.fit(X, y)
    df_imp = (pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_})
              .sort_values("importance", ascending=False).reset_index(drop=True))
    plt.figure(figsize=(8, max(5, 0.3 * len(df_imp))))
    plt.barh(df_imp["feature"], df_imp["importance"], color="C0")
    plt.gca().invert_yaxis()
    plt.title(f"{title}\nRandomForest Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    if save_fig:
        plt.savefig(os.path.join(output_path, "feature_importance_rf.png"), dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Markdown table (bold best per metric)
# ---------------------------------------------------------------------------

def results_to_markdown(results, metrics, header_labels):
    # best (max) value per metric -> bold
    best = {m: results[m].max() for m in metrics}
    head = "| Model | " + " | ".join(header_labels) + " |"
    sep = "|" + "---|" * (len(metrics) + 1)
    lines = [head, sep]
    for _, row in results.iterrows():
        cells = [f"{row['Model']}"]
        for m in metrics:
            val = f"{row[m]:.3f} ± {row[f'{m}_std']:.3f}"
            if np.isclose(row[m], best[m]):
                val = f"**{val}**"
            cells.append(val)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


METRIC_LABELS = {
    "roc_auc": "ROC-AUC", "roc_auc_ovr": "ROC-AUC (OvR)",
    "balanced_accuracy": "Balanced Acc", "accuracy": "Accuracy",
    "recall": "Recall", "recall_macro": "Recall (macro)",
    "precision": "Precision", "precision_macro": "Precision (macro)",
    "f1": "F1", "f1_macro": "F1 (macro)",
}


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------

def run_cell(cohort, variables, classes, cv, save_fig):
    class_label = "binary" if classes == 2 else "multiclass"
    X, y, class_names = load_dataset(cohort, variables=variables, classes=classes)
    title = (f"Cohort {cohort} — {variables} — "
             f"{'Binary (Healthy vs Not Healthy)' if classes == 2 else '4-class'} "
             f"({X.shape[0]} subjects, {X.shape[1]} features)")
    print("\n" + "#" * 78)
    print(title)
    print("class distribution:", dict(zip(*np.unique(y, return_counts=True))),
          "->", class_names)

    output_path = os.path.join(ROOT_OUT, cohort, variables, class_label)
    os.makedirs(output_path, exist_ok=True)

    models = build_models()
    scoring, metrics = build_scoring(classes)
    results = run_cv(models, X, y, scoring, cv=cv)
    print(results.to_string(index=False))

    # save txt + csv
    with open(os.path.join(output_path, "results.txt"), "w", encoding="utf-8") as f:
        f.write(title + "\n" + "=" * 78 + "\n")
        f.write(results.to_string(index=False) + "\n")
    results.to_csv(os.path.join(output_path, "results.csv"), index=False)

    plot_results(results, metrics, cv, title, output_path, save_fig)
    plot_importance_rf(X, y, title, output_path, save_fig)

    header_labels = [METRIC_LABELS[m] for m in metrics]
    md = results_to_markdown(results, metrics, header_labels)
    return title, md, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run prospective-cohort TabPFN experiments.")
    parser.add_argument("--cohort", choices=list(COHORTS) + ["all"], default="all")
    parser.add_argument("--variables", choices=["risk", "matched", "all"], default="all")
    parser.add_argument("--classes", type=int, choices=[2, 4, 0], default=0,
                        help="2=binary, 4=multiclass, 0=both (default)")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--save_fig", action="store_true", help="Save figures to disk.")
    args = parser.parse_args()

    cohorts = list(COHORTS) if args.cohort == "all" else [args.cohort]
    varsets = ["risk", "matched"] if args.variables == "all" else [args.variables]
    class_sets = [2, 4] if args.classes == 0 else [args.classes]

    os.makedirs(ROOT_OUT, exist_ok=True)
    md_blocks = []
    for classes in class_sets:
        section = "Binary Classification (Healthy vs. Not Healthy)" if classes == 2 \
                  else "Multiclass Classification (Healthy / NAA / AA / CRC)"
        md_blocks.append(f"### {section}")
        for cohort in cohorts:
            for variables in varsets:
                title, md, _ = run_cell(cohort, variables, classes, args.cv, args.save_fig)
                md_blocks.append(f"#### {title}\n\n{md}\n")

    combined = "\n".join(md_blocks) + "\n"
    with open(os.path.join(ROOT_OUT, "results_tables.md"), "w", encoding="utf-8") as f:
        f.write("<!-- Auto-generated by TabPFN/run_prospective.py -->\n\n")
        f.write(combined)
    print("\n" + "=" * 78)
    print(f"Markdown results written to {os.path.join(ROOT_OUT, 'results_tables.md')}")


if __name__ == "__main__":
    main()

"""
Compare TabPFN benchmark results across datasets.

Reads results.txt files from:
  - TabPFN/{binary,multiclass}/protein/          (original 39 proteins, 314 rows)
  - TabPFN/final_concentrations/{binary,multiclass}/protein/  (15 proteins, concentrations)
  - TabPFN/final_netmfi/{binary,multiclass}/protein/          (15 proteins, NetMFI)

Prints a markdown comparison table per target (binary / multiclass)
and saves it to TabPFN/comparison_tables.md.

Run from project root:
    python TabPFN/compare_results.py
"""

import os
import re
import pandas as pd

RESULT_SPECS = [
    {
        "label": "Original (39 proteins, n=314)",
        "binary":     "TabPFN/binary/protein/results.txt",
        "multiclass": "TabPFN/multiclass/protein/results.txt",
    },
    {
        "label": "Concentrations (15 proteins, n≈1656)",
        "binary":     "TabPFN/final_concentrations/binary/protein/results.txt",
        "multiclass": "TabPFN/final_concentrations/multiclass/protein/results.txt",
    },
    {
        "label": "NetMFI (15 proteins, n≈1656)",
        "binary":     "TabPFN/final_netmfi/binary/protein/results.txt",
        "multiclass": "TabPFN/final_netmfi/multiclass/protein/results.txt",
    },
]

BINARY_METRICS     = ["roc_auc", "balanced_accuracy", "accuracy", "recall", "precision", "f1"]
MULTICLASS_METRICS = ["roc_auc_ovr", "balanced_accuracy", "accuracy", "recall_macro", "precision_macro", "f1_macro"]

METRIC_LABELS = {
    "roc_auc":           "ROC-AUC",
    "roc_auc_ovr":       "ROC-AUC (OvR)",
    "balanced_accuracy": "Bal. Acc",
    "accuracy":          "Accuracy",
    "recall":            "Recall",
    "recall_macro":      "Recall (macro)",
    "precision":         "Precision",
    "precision_macro":   "Precision (macro)",
    "f1":                "F1",
    "f1_macro":          "F1 (macro)",
}

KEY_METRICS_BINARY     = ["roc_auc", "balanced_accuracy", "f1"]
KEY_METRICS_MULTICLASS = ["roc_auc_ovr", "balanced_accuracy", "f1_macro"]


def parse_results(path):
    """Parse a results.txt file into a dict: model -> {metric: (mean, std)}."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        lines = f.readlines()

    # Find the header line (contains 'Model')
    header_idx = next((i for i, l in enumerate(lines) if "Model" in l), None)
    if header_idx is None:
        return None

    header = lines[header_idx].split()
    data_lines = [l for l in lines[header_idx + 1:] if l.strip() and not l.startswith("=")]

    results = {}
    for line in data_lines:
        parts = line.split()
        if not parts:
            continue
        model = parts[0]
        values = parts[1:]
        row = {}
        for i, col in enumerate(header[1:]):
            if i < len(values):
                try:
                    row[col] = float(values[i])
                except ValueError:
                    pass
        results[model] = row
    return results


def bold_best(values):
    """Return list of strings, bolding the max value."""
    try:
        best = max(float(v) for v in values if v != "—")
    except ValueError:
        return values
    out = []
    for v in values:
        try:
            if abs(float(v) - best) < 1e-6:
                out.append(f"**{v}**")
            else:
                out.append(v)
        except ValueError:
            out.append(v)
    return out


def build_table(specs, mode, metrics):
    """Build a markdown table comparing all datasets for one mode."""
    rows = []

    for spec in specs:
        path = spec[mode]
        parsed = parse_results(path)
        if parsed is None:
            rows.append({"Dataset": spec["label"], "Model": "*(not run yet)*",
                         **{METRIC_LABELS[m]: "—" for m in metrics}})
            continue
        for model, vals in parsed.items():
            row = {"Dataset": spec["label"], "Model": model}
            for m in metrics:
                mean = vals.get(m)
                std  = vals.get(f"{m}_std")
                if mean is not None and std is not None:
                    row[METRIC_LABELS[m]] = f"{mean:.3f} ± {std:.3f}"
                else:
                    row[METRIC_LABELS[m]] = "—"
            rows.append(row)

    if not rows:
        return ""

    df = pd.DataFrame(rows)

    # Bold best value per metric column, per model
    metric_col_names = [METRIC_LABELS[m] for m in metrics]
    for col in metric_col_names:
        col_vals = df[col].tolist()
        mean_vals = []
        for v in col_vals:
            try:
                mean_vals.append(float(v.split(" ")[0]))
            except (ValueError, AttributeError):
                mean_vals.append(float("-inf"))
        best = max(mean_vals)
        df[col] = [
            f"**{v}**" if abs(mv - best) < 1e-6 and v != "—" else v
            for v, mv in zip(df[col], mean_vals)
        ]

    # Markdown
    header = "| " + " | ".join(df.columns) + " |"
    sep    = "|" + "---|" * len(df.columns)
    lines  = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main():
    output_path = os.path.join("TabPFN", "comparison_tables.md")

    sections = []
    for mode, metrics, title in [
        ("binary",     BINARY_METRICS,     "Binary Classification (Healthy vs Not Healthy)"),
        ("multiclass", MULTICLASS_METRICS, "Multiclass Classification (Healthy / NAA / AA / CRC)"),
    ]:
        table = build_table(RESULT_SPECS, mode, metrics)
        sections.append(f"### {title}\n\n{table}\n")

    combined = "<!-- Auto-generated by TabPFN/compare_results.py -->\n\n"
    combined += "## Cross-dataset comparison: protein-only benchmark\n\n"
    combined += "\n".join(sections)

    print(combined)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(combined)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()

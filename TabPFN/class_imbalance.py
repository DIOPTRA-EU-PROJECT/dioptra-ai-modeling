"""
Count class values and report class imbalance for the prospective cohorts.

Run from the project root (dioptra-ai-modeling/):

    python TabPFN/class_imbalance.py                 # print + save figures/csv
    python TabPFN/class_imbalance.py --no_save_fig   # print only

Reports, for each cohort (199 / 226):
  * 4-class counts (Healthy / NAA / AA / CRC) with percentages and imbalance ratio
  * binary counts (Healthy vs Not Healthy)
  * how many rows match the protein table (for the 'matched' feature set)
  * any id whose prospective label disagrees with the protein table's Group

Outputs land in TabPFN/prospective/class_imbalance/.
"""

import os
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for headless / WSL)
import matplotlib.pyplot as plt

from prospective_data import (
    COHORTS,
    LABEL_MAP,
    CLASS_ORDER,
    load_cohort_raw,
    check_label_consistency,
    load_dataset,
)

OUT_DIR = os.path.join("TabPFN", "prospective", "class_imbalance")


def _imbalance_ratio(counts):
    """majority / minority; higher = more imbalanced."""
    counts = counts[counts > 0]
    return float(counts.max() / counts.min()) if len(counts) else float("nan")


def summarize_cohort(cohort, save_fig=True):
    lines = []
    df = load_cohort_raw(cohort)
    n = len(df)
    lines.append("=" * 70)
    lines.append(f"COHORT {cohort}  ({n} subjects, file: {os.path.basename(COHORTS[cohort])})")
    lines.append("=" * 70)

    # ---- 4-class counts ---------------------------------------------------
    named = df["dioptra_group_diagnosis"].map(LABEL_MAP)
    counts4 = named.value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    lines.append("\n4-class distribution (Healthy / NAA / AA / CRC):")
    for cls in CLASS_ORDER:
        c = int(counts4[cls])
        lines.append(f"    {cls:<8} {c:>4}  ({100*c/n:5.1f}%)")
    lines.append(f"    {'total':<8} {n:>4}")
    lines.append(f"    imbalance ratio (max/min class) = {_imbalance_ratio(counts4):.2f}")

    # ---- binary counts ----------------------------------------------------
    binary = named.apply(lambda g: "Healthy" if g == "Healthy" else "Not Healthy")
    countsb = binary.value_counts().reindex(["Healthy", "Not Healthy"]).fillna(0).astype(int)
    lines.append("\nBinary distribution (Healthy vs Not Healthy):")
    for cls in ["Healthy", "Not Healthy"]:
        c = int(countsb[cls])
        lines.append(f"    {cls:<12} {c:>4}  ({100*c/n:5.1f}%)")
    lines.append(f"    imbalance ratio (max/min class) = {_imbalance_ratio(countsb):.2f}")

    # ---- matched-set integrity -------------------------------------------
    Xr, _, _ = load_dataset(cohort, variables="risk", classes=4)
    Xm, ym, _ = load_dataset(cohort, variables="matched", classes=4)
    lines.append("\nFeature sets:")
    lines.append(f"    risk    : {Xr.shape[0]} rows x {Xr.shape[1]} features")
    lines.append(f"    matched : {Xm.shape[0]} rows x {Xm.shape[1]} features "
                 f"(risk + protein biomarkers, joined by id)")

    mism = check_label_consistency(cohort)
    if len(mism) == 0:
        lines.append("\nLabel check vs protein table: all labels agree.")
    else:
        lines.append(f"\n[!] Label check vs protein table: {len(mism)} disagreement(s) "
                     f"(prospective label kept):")
        for _, r in mism.iterrows():
            lines.append(f"    {r['dioptra_id']}: prospective={r['mapped']} "
                         f"protein_table={r['Group']}")

    report = "\n".join(lines)
    print(report)

    # ---- figure -----------------------------------------------------------
    if save_fig:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].bar(CLASS_ORDER, [counts4[c] for c in CLASS_ORDER], color="C0")
        axes[0].set_title(f"Cohort {cohort} — 4-class counts")
        axes[0].set_ylabel("subjects")
        for i, c in enumerate(CLASS_ORDER):
            axes[0].text(i, counts4[c], str(int(counts4[c])), ha="center", va="bottom")

        axes[1].bar(["Healthy", "Not Healthy"],
                    [countsb["Healthy"], countsb["Not Healthy"]], color="C1")
        axes[1].set_title(f"Cohort {cohort} — binary counts")
        for i, c in enumerate(["Healthy", "Not Healthy"]):
            axes[1].text(i, countsb[c], str(int(countsb[c])), ha="center", va="bottom")

        fig.suptitle(f"Class imbalance — cohort {cohort}")
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"class_imbalance_{cohort}.png"), dpi=300)
        plt.close(fig)

    return report, counts4, countsb


def main():
    parser = argparse.ArgumentParser(description="Class imbalance report for prospective cohorts.")
    parser.add_argument("--no_save_fig", action="store_true",
                        help="Do not save figures / csv (print only).")
    args = parser.parse_args()
    save_fig = not args.no_save_fig

    all_reports = []
    rows = []
    for cohort in COHORTS:
        report, counts4, countsb = summarize_cohort(cohort, save_fig=save_fig)
        all_reports.append(report)
        for cls in CLASS_ORDER:
            rows.append({"cohort": cohort, "target": "4-class", "class": cls,
                         "count": int(counts4[cls])})
        for cls in ["Healthy", "Not Healthy"]:
            rows.append({"cohort": cohort, "target": "binary", "class": cls,
                         "count": int(countsb[cls])})

    if save_fig:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, "class_imbalance_report.txt"), "w") as f:
            f.write("\n\n".join(all_reports) + "\n")
        pd.DataFrame(rows).to_csv(
            os.path.join(OUT_DIR, "class_counts.csv"), index=False)
        print(f"\nSaved report, counts csv and figures to {OUT_DIR}")


if __name__ == "__main__":
    main()

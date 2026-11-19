"""
Preprocess the finalised protein measurement files into the format
expected by TabPFN.py (--variables protein), and produce descriptive
statistics and plots for the new data.

Input files (Data/protein_files_final/):
  - Protein Dataset DIOPTRA - Concentrations.csv
  - Protein Dataset DIOPTRA - NetMFI.csv

Output files (Data/processed/):
  - data_protein_concentrations.csv
  - data_protein_netmfi.csv

Plots saved to documents/images/final/:
  - class_distribution_concentrations.png
  - class_distribution_netmfi.png
  - class_distribution_comparison.png
  - kde_boxplots_<protein>_concentrations.png  (one per protein, raw scale)
  - kde_boxplots_<protein>_netmfi.png
  - correlation_concentrations.png
  - correlation_netmfi.png
  - imbalance_summary.png

Run from project root:
    python 1b_Create_dataset_final.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for headless / no-display runs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

FINAL_DIR = "Data/protein_files_final"
OUT_DIR = "Data/processed"
PLOT_DIR = os.path.join("documents", "images", "final")
DPI = 300

SOURCES = {
    "concentrations": os.path.join(FINAL_DIR, "Protein Dataset DIOPTRA - Concentrations.csv"),
    "netmfi":         os.path.join(FINAL_DIR, "Protein Dataset DIOPTRA - NetMFI.csv"),
}

OUTPUTS = {
    "concentrations": os.path.join(OUT_DIR, "data_protein_concentrations.csv"),
    "netmfi":         os.path.join(OUT_DIR, "data_protein_netmfi.csv"),
}

GROUP_MAP = {
    "Healthy": "Healthy",
    "NAA":     "NAA",
    "AA":      "AA",
    "CRC":     "CRC",
}

CLASS_ORDER = ["Healthy", "NAA", "AA", "CRC"]
CLASS_COLORS = {"Healthy": "#22a06b", "NAA": "#2e6fdb", "AA": "#e06c35", "CRC": "#7b2d8b"}
NON_PROTEIN = {"DIOPTRAID", "Group"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _imbalance_ratio(counts):
    counts = counts[counts > 0]
    return float(counts.max() / counts.min()) if len(counts) else float("nan")


def load_and_clean(source_path):
    df = pd.read_csv(source_path)
    df = df.rename(columns={"DIOPTRA ID": "DIOPTRAID", "Clinical Group": "Group"})
    df["Group"] = df["Group"].map(GROUP_MAP)
    df = df.dropna(subset=["Group"])
    protein_cols = [c for c in df.columns if c not in NON_PROTEIN]
    df = df.dropna(subset=protein_cols)
    return df, protein_cols


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_class_distribution(df, label, protein_cols):
    counts = df["Group"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    total = len(df)
    colors = [CLASS_COLORS[c] for c in CLASS_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart
    bars = axes[0].bar(CLASS_ORDER, counts.values, color=colors, edgecolor="white", linewidth=0.5)
    axes[0].set_title(f"{label} — class counts", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("subjects")
    for bar, cnt in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     str(int(cnt)), ha="center", va="bottom", fontsize=10)
    axes[0].set_ylim(0, counts.max() * 1.15)

    # Pie chart
    pct_labels = [f"{c}\n{cnt} ({100*cnt/total:.1f}%)" for c, cnt in zip(CLASS_ORDER, counts.values) if cnt > 0]
    non_zero = [(c, cnt) for c, cnt in zip(CLASS_ORDER, counts.values) if cnt > 0]
    axes[1].pie(
        [cnt for _, cnt in non_zero],
        labels=pct_labels,
        colors=[CLASS_COLORS[c] for c, _ in non_zero],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    axes[1].set_title(f"{label} — class proportions\nimbalance ratio: {_imbalance_ratio(counts):.2f}", fontsize=13, fontweight="bold")

    fig.suptitle(f"Class distribution — {label} ({total} subjects, {len(protein_cols)} proteins)", fontsize=14)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, f"class_distribution_{label.lower()}.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return counts


def plot_class_distribution_comparison(counts_dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(CLASS_ORDER))
    width = 0.35
    labels = list(counts_dict.keys())

    for i, (label, counts) in enumerate(counts_dict.items()):
        offset = (i - 0.5) * width
        bars = axes[0].bar(x + offset, [counts[c] for c in CLASS_ORDER],
                           width, label=label, alpha=0.85)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_ORDER)
    axes[0].set_ylabel("subjects")
    axes[0].set_title("Class counts: Concentrations vs NetMFI", fontsize=13, fontweight="bold")
    axes[0].legend()

    # Imbalance ratios
    ratios = {lbl: _imbalance_ratio(cnts) for lbl, cnts in counts_dict.items()}
    axes[1].bar(ratios.keys(), ratios.values(), color=["#2e6fdb", "#e06c35"])
    axes[1].set_ylabel("max / min class ratio")
    axes[1].set_title("Imbalance ratio (lower = more balanced)", fontsize=13, fontweight="bold")
    for i, (lbl, r) in enumerate(ratios.items()):
        axes[1].text(i, r + 0.05, f"{r:.2f}", ha="center", fontsize=11)
    axes[1].set_ylim(0, max(ratios.values()) * 1.2)

    fig.suptitle("Concentrations vs NetMFI: class distribution comparison", fontsize=14)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "class_distribution_comparison.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_kde_boxplots(df_raw, protein_cols, label):
    for protein in protein_cols:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # KDE per class
        for cls in CLASS_ORDER:
            subset = df_raw.loc[df_raw["Group"] == cls, protein].dropna()
            if len(subset) < 5:
                continue
            subset.plot.kde(ax=axes[0], label=cls, color=CLASS_COLORS[cls], linewidth=1.8)
        axes[0].set_title(f"{protein} — density by class", fontsize=11)
        axes[0].set_xlabel(protein)
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)

        # Boxplot per class
        data_per_class = [df_raw.loc[df_raw["Group"] == cls, protein].dropna().values
                          for cls in CLASS_ORDER]
        bp = axes[1].boxplot(data_per_class, tick_labels=CLASS_ORDER, patch_artist=True,
                             medianprops={"color": "black", "linewidth": 1.5})
        for patch, cls in zip(bp["boxes"], CLASS_ORDER):
            patch.set_facecolor(CLASS_COLORS[cls])
            patch.set_alpha(0.7)
        axes[1].set_title(f"{protein} — boxplot by class", fontsize=11)
        axes[1].set_ylabel(protein)
        axes[1].grid(True, alpha=0.3, axis="y")

        fig.suptitle(f"{label} — {protein}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        out = os.path.join(PLOT_DIR, f"kde_boxplots_{protein}_{label.lower()}.png")
        fig.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close(fig)

    print(f"  Saved KDE/boxplot PNGs for {len(protein_cols)} proteins ({label})")


def plot_correlation(df_raw, protein_cols, label):
    corr = df_raw[protein_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, linewidths=0.4, ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_title(f"Pearson correlation — {label}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, f"correlation_{label.lower()}.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # Report highly correlated pairs
    high = []
    for i in range(len(protein_cols)):
        for j in range(i + 1, len(protein_cols)):
            r = corr.iloc[i, j]
            if abs(r) >= 0.7:
                high.append((protein_cols[i], protein_cols[j], r))
    if high:
        print(f"  High-correlation pairs (|r| >= 0.7): {len(high)}")
        for a, b, r in sorted(high, key=lambda x: -abs(x[2])):
            print(f"    {a} — {b}: {r:.3f}")
    else:
        print("  No pairs with |r| >= 0.7")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process(source_path, output_path, label):
    print(f"\n{'='*60}")
    print(f"Processing: {label.upper()}")
    print(f"  Source: {source_path}")

    df, protein_cols = load_and_clean(source_path)
    print(f"  Rows after cleaning: {len(df)}  |  Proteins: {len(protein_cols)}")

    # Class distribution (using raw, pre-normalisation df)
    print("\n  Class distribution:")
    total = len(df)
    counts = df["Group"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    for cls, cnt in counts.items():
        print(f"    {cls:<12} {cnt:>5}  ({100*cnt/total:5.1f}%)")
    print(f"    {'total':<12} {total:>5}")
    print(f"    imbalance ratio: {_imbalance_ratio(counts):.2f}")

    # Plots — using raw values for interpretability
    df_raw = df.copy()
    plot_class_distribution(df_raw, label, protein_cols)
    plot_kde_boxplots(df_raw, protein_cols, label)
    plot_correlation(df_raw, protein_cols, label)

    # Normalise protein columns for the saved CSV
    scaler = StandardScaler()
    df[protein_cols] = scaler.fit_transform(df[protein_cols])

    # Save (integer index as column 0 matches data_protein.csv convention)
    df.to_csv(output_path)
    print(f"\n  Saved processed file: {output_path}  ({len(df)} rows)")
    return counts


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    all_counts = {}
    for key in ("concentrations", "netmfi"):
        counts = process(SOURCES[key], OUTPUTS[key], label=key)
        all_counts[key] = counts

    print(f"\n{'='*60}")
    print("Comparison plots")
    plot_class_distribution_comparison(all_counts)

    print("\nAll done.")


if __name__ == "__main__":
    main()

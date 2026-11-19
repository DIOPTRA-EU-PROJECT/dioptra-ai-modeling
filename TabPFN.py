import os
import pandas as pd
import numpy as np
import argparse

from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    make_scorer,
)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.inspection import DecisionBoundaryDisplay

from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder
from IPython.display import display, Markdown, Latex

# Baseline Imports
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from tabpfn import TabPFNClassifier
#try:
#    from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNClassifier, AutoTabPFNRegressor
#except:
#    raise SystemError('Please restart the session to fix this import.')

#if not torch.cuda.is_available():
#    raise SystemError('GPU device not found. For fast training, please enable GPU. See section above for instructions.')

##### A token is required to use TabPFN, you will be guided when you first run the code, but you can also set it here to avoid the prompt:
# os.environ["TABPFN_TOKEN"] = 

def run_cv(models, X, y, cv=5, random_state=42):
    """Run f-fold cross-validation for a list of models."""

    results = {}

    for name, model in models:
        cv_res = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            verbose=1,
            return_train_score=False
        )
        results[name] = {}
        for metric in scoring.keys():
            vals = cv_res[f'test_{metric}']
            results[name][metric] = np.mean(vals)
            results[name][f'{metric}_std'] = np.std(vals)

    df_scores = pd.DataFrame(results).T
    df_scores.reset_index(inplace=True)
    df_scores.rename(columns={'index': 'Model'}, inplace=True)

    return df_scores


def plot_results(results, metrics_to_plot, cv=5, save_fig=False, output_path="TabPFN"):

    models = results['Model'].tolist()
    x = np.arange(len(models))
    n_metrics = len(metrics_to_plot)
    bar_width = 0.8 / n_metrics

    # 1) Grouped bar chart with error bars
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, metric in enumerate(metrics_to_plot):
        means = results[metric].values
        stds = results[f'{metric}_std'].values
        offset = (i - n_metrics / 2 + 0.5) * bar_width
        ax.bar(x + offset, means, bar_width, yerr=stds, label=metric, capsize=3)

    ax.set_title(f'Model Comparison ({cv}-fold CV, mean ± std)')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    if save_fig:
        fig.savefig(os.path.join(output_path, "model_comparison_grouped.png"), dpi=300)
    plt.show()

    # 2) Per-metric subplots with error bars
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        means = results[metric].values
        stds = results[f'{metric}_std'].values
        ax.bar(range(len(models)), means, yerr=stds, capsize=4, color='C0')
        ax.set_title(metric)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=15, ha='right')

        best_score = means.max()
        ax.axhline(y=best_score, color='red', linestyle='dotted', linewidth=1)
        ax.text(0.5, best_score + 0.02, f'Best: {best_score:.2f}', color='red',
                ha='center', va='bottom', transform=ax.get_yaxis_transform())

    plt.tight_layout()
    if save_fig:
        fig.savefig(os.path.join(output_path, "model_comparison_subplots.png"), dpi=300)
    plt.show()

def get_importance_rf(X, y, highlight=None, save_fig=False, output_path="TabPFN"):
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)

    df_imp = (
        pd.DataFrame({'feature': X.columns, 'importance': rf.feature_importances_})
        .sort_values('importance', ascending=False)
        .reset_index(drop=True)
    )

    colors = ['C0'] * len(df_imp)
    title = "RandomForest Feature Importances"

    if highlight is not None:
        highlight_row = df_imp[df_imp['feature'] == highlight]
        if highlight_row.empty:
            print(f"[WARNING] Highlight feature '{highlight}' not found in X.columns — plotting without highlight.")
        else:
            highlight_rank = int(highlight_row.index[0]) + 1
            highlight_importance = float(highlight_row['importance'].iloc[0])
            print(f"{highlight} importance: {highlight_importance:.6f}")
            print(f"{highlight} rank: {highlight_rank} out of {len(df_imp)} features")
            colors[highlight_row.index[0]] = 'C3'
            title = f"RandomForest Feature Importances ({highlight} highlighted)"

    plt.figure(figsize=(8, max(6, 0.3 * len(df_imp))))
    plt.barh(df_imp['feature'], df_imp['importance'], color=colors)
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Importance")

    if highlight is not None and not df_imp[df_imp['feature'] == highlight].empty:
        highlight_row = df_imp[df_imp['feature'] == highlight]
        plt.text(
            float(highlight_row['importance'].iloc[0]),
            highlight_row.index[0],
            f"  rank {int(highlight_row.index[0]) + 1}",
            va='center'
        )

    plt.tight_layout()
    if save_fig:
        fname = f"feature_importance_rf_{highlight}.png" if highlight else "feature_importance_rf.png"
        plt.savefig(os.path.join(output_path, fname), dpi=300)
    plt.show()

    
def compare_data_use(X, y, models, scoring, score_label=None, cv=5, save_fig=False, random_state=42, output_path="TabPFN"):
    """
    Evaluate how model performance scales with training set size.
    - scoring: either a dict {metric_name: scorer} or a single scorer (string/callable).
    - score_label: if provided, only plot/return results for that metric; otherwise all metrics in scoring are used.
    Returns a DataFrame with columns: Model, Fraction, Metric, Score.
    """
    # Stratified CV so class balance is kept in folds
    cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    # Fractions of data to use (5% to 100%)
    fractions = np.linspace(0.05, 1.0, 20)

    class_counts = pd.Series(y).value_counts()
    rarest_count = class_counts.min()
    n_splits = cv.get_n_splits()
    # Normalize scoring into a dict: metric_name -> scorer
    if isinstance(scoring, dict):
        scorers = scoring
    else:
        # single scorer provided: use provided score_label or default name 'score'
        key = score_label if score_label is not None else "score"
        scorers = {key: scoring}

    rows = []
    for metric_name, scorer in scorers.items():
        for frac in fractions:
            # Skip fractions too small to keep all classes populated across folds
            if frac < 1.0 and int(np.floor(rarest_count * frac)) < n_splits:
                for name, _ in models:
                    rows.append({'Model': name, 'Fraction': frac, 'Metric': metric_name, 'Score': np.nan})
                continue

            # Subsample data (stratified)
            if frac < 1.0:
                X_sub, _, y_sub, _ = train_test_split(
                    X, y,
                    train_size=frac,
                    stratify=y,
                    random_state=random_state
                )
            else:
                X_sub, y_sub = X, y

            for name, model in models:
                scores = cross_val_score(
                    model,
                    X_sub,
                    y_sub,
                    cv=cv,
                    scoring=scorer,
                    n_jobs=1,
                    verbose=0
                )
                rows.append({'Model': name, 'Fraction': frac, 'Metric': metric_name, 'Score': scores.mean()})

    df_curve = pd.DataFrame(rows)

    # Determine which metrics to plot
    metrics_to_plot = [score_label] if score_label is not None else df_curve['Metric'].unique()

    # Plot one figure per metric
    for metric in metrics_to_plot:
        subset = df_curve[df_curve['Metric'] == metric]
        plt.figure(figsize=(10, 6))
        for name, grp in subset.groupby('Model'):
            plt.plot(
                grp['Fraction'] * 100,
                grp['Score'],
                marker='o',
                label=name
            )

        plt.xlabel('Training data used (%)')
        plt.ylabel(f'{metric} (CV)')
        plt.title(f'{metric} vs Training Set Size')
        # Set y-limits only if scores fall in [0,1]
        if subset['Score'].dropna().size and subset['Score'].min() >= 0 and subset['Score'].max() <= 1:
            plt.ylim(0.0, 1.0)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_fig:
            safe_name = str(metric).replace(" ", "_").replace("/", "_")
            plt.savefig(os.path.join(output_path, f"{safe_name}_vs_training_size.png"), dpi=300)

        plt.show()

    return df_curve



if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run TabPFN modeling pipeline.")
    parser.add_argument("--data_path", type=str, default="Data/processed/data.csv", help="Path to the input data file.")
    parser.add_argument("--output_path", type=str, default="TabPFN", help="Path to the output data dir.")
    parser.add_argument("--save_fig", action="store_true", help="Save figures to disk.")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--classes", type=int, default=4, help="4 = All, 2 = Healthy vs Not Healthy")
    parser.add_argument("--variables", type=str, default="all", help="all, risk, protein")
    parser.add_argument("--highlight_feature", type=str, default=None, help="Feature to highlight in the RF importance plot (optional).")
    parser.add_argument("--compare_data_use", action="store_true", help="Run the training-size vs performance curve.")
    parser.add_argument("--balance", action="store_true", help="Class balancing (balanced class weights; TabPFN balance_probabilities).")
    args = parser.parse_args()

    DATA_PATH = args.data_path
    save_fig = args.save_fig
    cv = args.cv

    class_label = "binary" if args.classes == 2 else "multiclass"
    output_path = os.path.join(args.output_path, class_label, args.variables)
    os.makedirs(output_path, exist_ok=True)

    # Load full dataset first so we can report the original size

    if args.variables != "protein":

        df = pd.read_csv(DATA_PATH)
        print(f"Full dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        risk_cols = ['enrollment_age', 'smoking_years', 'sex']
        protein_cols = [c for c in df.columns if c not in ['DIOPTRAID'] + risk_cols + ['class'] + ['Group']]

        # Convert numeric columns before any dropna so non-numeric values become NaN and are caught
        df['enrollment_age'] = pd.to_numeric(df['enrollment_age'], errors='coerce')
        df['smoking_years'] = pd.to_numeric(df['smoking_years'], errors='coerce')

        if args.variables == "risk":
            print("Using only risk factor variables...")
            df = df.dropna(subset=risk_cols + ['class'])
            X = df[risk_cols].copy()

        else:
            print("Using all variables (risk + protein)...")
            df = df.dropna(subset=risk_cols + protein_cols + ['Group'])
            X = df[risk_cols + protein_cols].copy()

        class_mapping = {
            'Healthy': 'Healthy',
            'NAA': 'Adenoma',
            'AA': 'Advanced Adenoma',
            'CRC': 'CRC'
        }
        df['Group'] = df['Group'].map(class_mapping)

        if args.classes == 2:
            print("Using binary classes (Healthy vs Not Healthy)...")
            df['Group'] = df['Group'].apply(lambda x: 'Healthy' if x == 'Healthy' else 'Not Healthy')

        targets = df['Group']
        
        le = LabelEncoder()
        y = le.fit_transform(targets)

    else:
        print("Using only protein variables...")  
        df = pd.read_csv(DATA_PATH, index_col=0)
        df = df.reset_index(drop=True)  

        print(f"Full dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        protein_cols = [c for c in df.columns if c not in ['DIOPTRAID'] + ['Group']]
        class_mapping = {
            'Healthy': 'Healthy',
            'NAA': 'Adenoma',
            'AA': 'Advanced Adenoma',
            'CRC': 'CRC'
        }

        df = df.dropna()

        if args.classes == 2:
            print("Using binary classes (Healthy vs Not Healthy)...")
            df['Group'] = df['Group'].apply(lambda x: 'Healthy' if x == 'Healthy' else 'Not Healthy')

        X = df[protein_cols].copy()
        targets = df['Group'].copy()
        le = LabelEncoder()
        y = le.fit_transform(targets)

    print("Loading finished with data shape:", X.shape)

    if args.balance:
        # Class balancing: reweight the loss (RF/SVM/XGB) or rebalance predicted probabilities (TabPFN)
        print("Using class balancing...")
        xgb_kwargs = {}
        if args.classes == 2:
            counts = np.bincount(y)
            xgb_kwargs['scale_pos_weight'] = counts[0] / counts[1]
            print(f"XGBoost scale_pos_weight = {xgb_kwargs['scale_pos_weight']:.3f} (class counts {counts.tolist()})")
        models = [
            ('TabPFN', TabPFNClassifier(random_state=42, balance_probabilities=True)),
            ('RandomForest', RandomForestClassifier(random_state=42, class_weight='balanced')),
            ('XGBoost', XGBClassifier(random_state=42, **xgb_kwargs)),
            ('SVM', SVC(probability=True, random_state=42, class_weight='balanced')),
        ]
    else:
        models = [
            ('TabPFN', TabPFNClassifier(random_state=42)),
            #('AutoTabPFN', AutoTabPFNClassifier(max_time=30, device="cpu")), # takes 30 seconds to run so excluded previously
            ('RandomForest', RandomForestClassifier(random_state=42)),
            ('XGBoost', XGBClassifier(random_state=42)),
            ('SVM', SVC(probability=True, random_state=42)),
        ]

    if args.classes == 2:
        roc_auc_key = 'roc_auc'
        scoring = {
            'roc_auc': make_scorer(roc_auc_score, response_method='predict_proba'),
            'balanced_accuracy': 'balanced_accuracy',
            'accuracy': 'accuracy',
            'recall': make_scorer(recall_score, average='binary', zero_division=0),
            'precision': make_scorer(precision_score, average='binary', zero_division=0),
            'f1': make_scorer(f1_score, average='binary', zero_division=0),
        }
        metrics_to_plot = ['roc_auc', 'balanced_accuracy', 'accuracy', 'recall', 'precision', 'f1']
    else:
        roc_auc_key = 'roc_auc_ovr'
        scoring = {
            'roc_auc_ovr': make_scorer(
                roc_auc_score, response_method='predict_proba',
                multi_class='ovr', average='macro'
            ),
            'balanced_accuracy': 'balanced_accuracy',
            'accuracy': 'accuracy',
            'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
            'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
            'f1_macro': make_scorer(f1_score, average='macro', zero_division=0),
        }
        metrics_to_plot = ['roc_auc_ovr', 'balanced_accuracy', 'accuracy', 'recall_macro', 'precision_macro', 'f1_macro']

    results = None
    try:
        results = run_cv(models, X, y, cv=cv)
        print(results.to_string(index=False))
        with open(os.path.join(output_path, "results.txt"), "w") as f:
            f.write(f"Classes: {'binary' if args.classes == 2 else 'multiclass'}  |  Variables: {args.variables}  |  CV: {cv}-fold  |  Balanced: {args.balance}\n")
            f.write("=" * 80 + "\n")
            f.write(results.to_string(index=False))
            f.write("\n")
    except Exception as e:
        print(f"[WARNING] Run Cross Val failed: {str(e)}\n")

    if results is not None:
        try:
            plot_results(results, metrics_to_plot, cv=cv, save_fig=save_fig, output_path=output_path)
        except Exception as e:
            print(f"[WARNING] Plotting failed: {str(e)}\n")

    try:
        get_importance_rf(X, y, highlight=args.highlight_feature, save_fig=save_fig, output_path=output_path)
    except Exception as e:
        print(f"[WARNING] RF importance failed: {str(e)}\n")

    if args.compare_data_use:
        print("Comparing data use curve (training size vs performance)...")
        try:
            compare_data_use(X, y, models, scoring[roc_auc_key], score_label=roc_auc_key, cv=cv, save_fig=save_fig, output_path=output_path)
        except Exception as e:
            print(f"[WARNING] Data use curve failed: {str(e)}\n")

        try:
            compare_data_use(X, y, models, scoring['balanced_accuracy'], score_label='balanced_accuracy', cv=cv, save_fig=save_fig, output_path=output_path)
        except Exception as e:
            print(f"[WARNING] Data use curve failed: {str(e)}\n")






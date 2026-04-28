"""
Exploratory Data Analysis (EDA) for Protein-based Classification
Author: Ioannis
Date: 2025-01-23
Description: Professional EDA class for comprehensive analysis including distribution,
             correlation, and multicollinearity detection for protein biomarker classification.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from phik import phik_matrix
from ennemi import estimate_mi
from typing import Optional, List

from utils.multicollinearity import calculateVIF


class ProteinEDA:
    """
    Exploratory Data Analysis class for protein-based classification datasets.
    
    Attributes:
    -----------
    df : pd.DataFrame
        The input dataframe for analysis
    target_col : str
        Name of the target column
    image_dir : str
        Directory to save output figures
    figure_dpi : int
        Resolution for saved figures
    """
    
    def __init__(self, 
                 df: pd.DataFrame, 
                 target_col: str = 'class',
                 image_dir: str = "documents/images",
                 figure_dpi: int = 300):
        """
        Initialize the EDA class.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_col : str
            Name of the target column
        image_dir : str
            Directory to save figures
        figure_dpi : int
            Resolution for saved figures
        """
        self.df = df.copy()
        self.target_col = target_col
        self.image_dir = image_dir
        self.figure_dpi = figure_dpi
        
        # Create output directory
        os.makedirs(self.image_dir, exist_ok=True)
        
        # Set plotting style
        sns.set_style("whitegrid")
        plt.rcParams['figure.facecolor'] = 'white'
        plt.rcParams['savefig.facecolor'] = 'white'
        plt.rcParams['savefig.edgecolor'] = 'none'
        
        # Get feature columns
        self.features = [col for col in self.df.columns if col != self.target_col]
        
        print("="*80)
        print("Protein EDA initialized")
        print("="*80)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Features: {len(self.features)}")
        print(f"Target column: {self.target_col}")
        print(f"Output directory: {self.image_dir}")
        print("="*80 + "\n")
    
    def _save_figure(self, filename: str):
        """
        Save figure with consistent parameters.
        
        Parameters:
        -----------
        filename : str
            Name of the file to save
        """
        filepath = os.path.join(self.image_dir, filename)
        plt.savefig(filepath, dpi=self.figure_dpi, bbox_inches='tight')
        print(f"✓ Saved: {filepath}")
    
    def data_summary(self):
        """
        Display basic data summary statistics.
        """
        print("\n" + "="*80)
        print("Data summary")
        print("="*80)
        print(f"Shape: {self.df.shape}")
        print(f"Missing values: {self.df.isna().sum().sum()}")
        print(f"\nData types:\n{self.df.dtypes.value_counts()}")
        print("\n" + "-"*80)
        print("Descriptive statistics")
        print("-"*80)
        print(self.df.describe())
        print("="*80 + "\n")
    
    def plot_class_distribution(self):
        """
        Plot the distribution of target classes.
        """
        print("\n" + "="*80)
        print("Class distribution analysis")
        print("="*80)
        
        fig, ax = plt.subplots(figsize=(15, 5))
        
        class_counts = self.df[self.target_col].value_counts()
        sns.countplot(data=self.df, x=self.target_col, order=class_counts.index, 
                      palette="Set2", ax=ax)
        
        # Styling
        ax.set_title("Distribution of Classes", fontsize=16, fontweight="bold", pad=20)
        ax.set_xlabel("Class", fontsize=13)
        ax.set_ylabel("Count", fontsize=13)
        
        # Add count labels on bars
        for container in ax.containers:
            ax.bar_label(container, fontsize=11, padding=3)
        
        # Add percentage labels inside bars
        total = len(self.df)
        for i, (idx, count) in enumerate(class_counts.items()):
            percentage = 100 * count / total
            ax.text(i, count/2, f'{percentage:.1f}%', 
                    ha='center', va='center', fontsize=10, 
                    fontweight='bold', color='white')
        
        plt.tight_layout()
        self._save_figure("class_distribution.png")
        plt.show()
        
        # Print summary
        print("\nClass distribution:")
        for cls, count in class_counts.items():
            print(f"  {cls}: {count} ({100*count/total:.2f}%)")
        print("="*80 + "\n")
    
    def plot_feature_distributions(self, features: Optional[List[str]] = None):
        """
        Create KDE and boxplot visualizations for features.
        
        Parameters:
        -----------
        features : Optional[List[str]]
            List of features to plot. If None, plots all features.
        """
        if features is None:
            features = self.features
        
        print("\n" + "="*80)
        print("Feature distribution analysis")
        print("="*80)
        print(f"Generating distributions for {len(features)} features...")
        
        for i, feature in enumerate(features, 1):
            fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 4))
            
            # KDE Plot
            sns.kdeplot(
                data=self.df,
                x=feature,
                hue=self.target_col,
                fill=True,
                alpha=0.3,
                linewidth=2,
                palette="Set2",
                ax=axes[0]
            )
            axes[0].set_title(f"Distribution of {feature} by Class", 
                             fontsize=12, fontweight="bold")
            axes[0].set_xlabel(feature, fontsize=11)
            axes[0].set_ylabel("Density", fontsize=11)
            axes[0].legend(title="Class", fontsize=9)
            
            # Boxplot
            sns.boxplot(data=self.df, x=feature, color="lightblue", ax=axes[1])
            axes[1].set_title(f"Boxplot of {feature}", fontsize=12, fontweight="bold")
            axes[1].set_xlabel(feature, fontsize=11)
            
            plt.tight_layout()
            self._save_figure(f"KDE-Boxplots_{feature}.png")
            plt.close()
        
        print(f"✓ Completed: All {len(features)} feature distributions generated")
        print("="*80 + "\n")
    
    def plot_pearson_correlation(self):
        """
        Plot Pearson correlation matrix for numerical features.
        """
        print("\n" + "="*80)
        print("Pearson correlation analysis")
        print("="*80)
        
        # Calculate correlation matrix
        corr = self.df[self.features].corr()
        
        fig, ax = plt.subplots(figsize=(18, 16))
        
        sns.heatmap(
            data=corr,
            cbar=True,
            annot=False,
            square=True,
            cmap="RdYlGn",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
            ax=ax
        )
        
        ax.set_title("Pearson Correlation Matrix", fontsize=16, fontweight="bold", pad=20)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        
        plt.tight_layout()
        self._save_figure("Pearson_correlation.png")
        plt.show()
        
        # Identify highly correlated feature pairs
        high_corr_pairs = []
        for i in range(len(corr.columns)):
            for j in range(i+1, len(corr.columns)):
                if abs(corr.iloc[i, j]) > 0.7:
                    high_corr_pairs.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))
        
        if high_corr_pairs:
            print(f"\n⚠ Highly correlated feature pairs (|r| > 0.7): {len(high_corr_pairs)}")
            for feat1, feat2, corr_val in sorted(high_corr_pairs, key=lambda x: abs(x[2]), reverse=True)[:10]:
                print(f"  {feat1} ↔ {feat2}: {corr_val:.3f}")
        else:
            print("\n✓ No highly correlated feature pairs detected (|r| > 0.7)")
        
        print("="*80 + "\n")
    
    def analyze_multicollinearity(self):
        """
        Calculate and display Variance Inflation Factors (VIF).
        """
        print("\n" + "="*80)
        print("Multicollinearity analysis (VIF)")
        print("="*80)
        
        vif_results = calculateVIF(self.df, self.features)
        print(vif_results)
        
        # Identify features with high VIF
        high_vif = vif_results[vif_results['VIF'] > 10]
        if not high_vif.empty:
            print(f"\n⚠ Features with VIF > 10 (multicollinearity concern): {len(high_vif)}")
            for feature in high_vif.columns:
                print(high_vif[[feature, 'VIF']].to_string(index=True))
        else:
            print("\n✓ No features with VIF > 10 detected")

        print("="*80 + "\n")
        
        return vif_results
    
    def plot_phik_correlation(self):
        """
        Plot Phi-K correlation matrix.
        """
        print("\n" + "="*80)
        print("Phi-K correlation analysis")
        print("="*80)
        
        # Compute phi-k correlation matrix
        phik_overview = self.df.phik_matrix()
        
        fig, ax = plt.subplots(figsize=(18, 16))
        
        sns.heatmap(
            data=phik_overview,
            cbar=True,
            annot=False,
            square=True,
            cmap="YlGnBu",
            vmin=0,
            vmax=1,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Phi-K Correlation"},
            ax=ax
        )
        
        ax.set_title("Phi-K Correlation Matrix", fontsize=16, fontweight="bold", pad=20)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        
        plt.tight_layout()
        self._save_figure("PhiK_correlation.png")
        plt.show()
        
        # Top features correlated with target
        top_features = phik_overview[self.target_col].sort_values(ascending=False)[1:11]
        
        print("\nTop 10 features most correlated with 'class':")
        for feat, corr_val in top_features.items():
            print(f"  {feat}: {corr_val:.4f}")
        
        print("="*80 + "\n")
        
        return phik_overview
    
    def plot_mutual_information(self):
        """
        Calculate and plot mutual information between features and target.
        """
        print("\n" + "="*80)
        print("Mutual information analysis")
        print("="*80)
        
        inverse_class_mapping = {
            'Healthy': 0,
            'Adenoma': 1,
            'Advanced Adenoma': 2,
            'CRC': 3
        }
        # Get only numerical features (exclude categorical/string columns)
        numerical_features = self.df[self.features].select_dtypes(include=[np.number]).columns.tolist()
       
        # Compare target variable against all other variables
        mi_estimate = estimate_mi(y=self.df[self.target_col].map(inverse_class_mapping).values, x=self.df[numerical_features], normalize=True)
        fig, ax = plt.subplots(figsize=(10, max(8, len(numerical_features) * 0.4)))
        mi_estimate.T.plot(kind="barh", ax=ax, legend=None, color='steelblue')
        ax.set_title("Normalized Mutual Information with Target Class", 
                    fontsize=14, fontweight="bold", pad=20)
        ax.set_xlabel("Normalized Mutual Information", fontsize=12)
        ax.set_ylabel("Features", fontsize=12)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        self._save_figure("Mutual_Information.png")
        plt.show()
            
        # Top features by MI
        top_n = min(10, len(numerical_features))
        top_mi = mi_estimate.T.nlargest(top_n, 0)
        print(f"\nTop {top_n} features by Mutual Information:")
        for feat, mi_val in top_mi.iterrows():
            print(f"  {feat}: {mi_val[0]:.4f}")

        print("="*80 + "\n")
            
        return mi_estimate
            

    def run_full_analysis(self):
        """
        Run complete EDA pipeline.
        """
        print("\n" + "="*80)
        print("Full EDA pipeline")
        print("="*80 + "\n")
        
        vif_results = None
        phik_results = None
        mi_results = None
        
        # 1. Data Summary
        try:
            self.data_summary()
        except Exception as e:
            print(f"[WARNING] Data summary failed: {str(e)}\n")
        
        # 2. Class Distribution
        try:
            self.plot_class_distribution()
        except Exception as e:
            print(f"[WARNING] Class distribution analysis failed: {str(e)}\n")
        
        # 3. Feature Distributions
        try:
            self.plot_feature_distributions()
        except Exception as e:
            print(f"[WARNING] Feature distribution analysis failed: {str(e)}\n")
        
        # 4. Pearson Correlation
        try:
            self.plot_pearson_correlation()
        except Exception as e:
            print(f"[WARNING] Pearson correlation analysis failed: {str(e)}\n")
        
        # 5. Multicollinearity
        try:
            vif_results = self.analyze_multicollinearity()
        except Exception as e:
            print(f"[WARNING] Multicollinearity analysis failed: {str(e)}\n")
        
        # 6. Phi-K Correlation
        try:
            phik_results = self.plot_phik_correlation()
        except Exception as e:
            print(f"[WARNING] Phi-K correlation analysis failed: {str(e)}\n")
        
        # 7. Mutual Information
        try:
            mi_results = self.plot_mutual_information()
        except Exception as e:
            print(f"[WARNING] Mutual information analysis failed: {str(e)}\n")
        
        print("\n" + "="*80)
        print("EDA pipeline completed")
        print("="*80)
        print(f"All figures saved to: {self.image_dir}")
        print("="*80 + "\n")
        
        return {
            'vif': vif_results,
            'phik': phik_results,
            'mutual_information': mi_results
        }


if __name__ == "__main__":
    # Load data
    DATA_PATH = "Data/processed/data.csv"
    
    print("Loading data...")
    df = pd.read_csv(DATA_PATH).dropna()
    df.drop(["DIOPTRAID"], axis=1, inplace=True)
    
    # Initialize EDA class
    eda = ProteinEDA(
        df=df,
        target_col='class',
        image_dir='documents/images',
        figure_dpi=300
    )
    
    # Run full analysis
    results = eda.run_full_analysis()
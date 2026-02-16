"""
data_exploration.py
====================
Step 1: Exploratory Data Analysis (EDA) of the OSMI Mental Health in Tech 2016 dataset.

This script loads the raw survey data, inspects its structure, computes descriptive
statistics, and produces initial visualisations to build understanding before
pre-processing.

Usage:
    python data_exploration.py --data path/to/mental-health-in-tech-2016.csv
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def load_data(filepath: str) -> pd.DataFrame:
    """Load the CSV and perform minimal initial cleanup."""
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns\n")
    return df


def basic_info(df: pd.DataFrame) -> None:
    """Print column types, non-null counts, and first few rows."""
    print("=" * 60)
    print("COLUMN TYPES AND NON-NULL COUNTS")
    print("=" * 60)
    print(df.info())
    print("\n")
    print("=" * 60)
    print("FIRST 5 ROWS (transposed for readability)")
    print("=" * 60)
    print(df.head().T)
    print("\n")


def missing_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and visualise missing values per feature.
    
    Returns a DataFrame summarising missingness sorted descending.
    This directly informs the pre-processing strategy: features with
    >50 % missing will be dropped (see preprocessing.py).
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    summary = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": missing_pct
    }).sort_values("Missing %", ascending=False)

    # Only show features that actually have missing values
    summary_nonzero = summary[summary["Missing Count"] > 0]
    print("=" * 60)
    print(f"FEATURES WITH MISSING VALUES ({len(summary_nonzero)} of {len(df.columns)})")
    print("=" * 60)
    print(summary_nonzero.to_string())
    print("\n")

    # ── Figure 1: Missing value distribution ──
    fig, ax = plt.subplots(figsize=(12, 8))
    features_to_plot = summary_nonzero.head(25)  # top 25 most-missing
    bars = ax.barh(
        features_to_plot.index[::-1],
        features_to_plot["Missing %"].values[::-1],
        color=sns.color_palette("Reds_r", len(features_to_plot)),
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xlabel("Missing Values (%)", fontsize=12)
    ax.set_title("Figure 1: Distribution of Missing Values Across Survey Features", fontsize=13, fontweight="bold")
    ax.axvline(x=50, color="red", linestyle="--", linewidth=1, label="50 % threshold")
    ax.legend(fontsize=10)

    for bar, pct in zip(bars, features_to_plot["Missing %"].values[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_missing_values.png"))
    plt.close()
    print("→ Saved: fig1_missing_values.png\n")

    return summary


def descriptive_statistics(df: pd.DataFrame) -> None:
    """
    Compute descriptive statistics for key features.
    
    For categorical features: value counts and proportions.
    For numeric features (age): distribution summary.
    """
    print("=" * 60)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 60)

    # ── Age distribution ──
    # The age column may have different names; try common variants
    age_col = None
    for col in df.columns:
        if "age" in col.lower() and df[col].dtype in ["int64", "float64"]:
            age_col = col
            break
    
    if age_col:
        # Filter unrealistic ages
        valid_age = df[age_col][(df[age_col] > 15) & (df[age_col] < 100)]
        print(f"\nAge statistics (column: '{age_col}'):")
        print(f"  Mean:   {valid_age.mean():.1f}")
        print(f"  Median: {valid_age.median():.1f}")
        print(f"  Std:    {valid_age.std():.1f}")
        print(f"  Min:    {valid_age.min():.0f}")
        print(f"  Max:    {valid_age.max():.0f}")
    else:
        print("\nNo numeric age column found.")

    # ── Gender distribution (raw) ──
    gender_col = None
    for col in df.columns:
        if "gender" in col.lower():
            gender_col = col
            break

    if gender_col:
        print(f"\nGender unique values (column: '{gender_col}'): {df[gender_col].nunique()}")
        print("Top 15 entries:")
        print(df[gender_col].value_counts().head(15).to_string())

    print("\n")


def categorical_distributions(df: pd.DataFrame) -> None:
    """
    Plot frequency distributions of selected categorical features.
    
    These plots help the analyst understand the response patterns
    and identify features likely to contribute to clustering.
    """
    # Identify columns with fewer than 15 unique values (likely categorical)
    cat_cols = [c for c in df.columns if df[c].nunique() < 15 and df[c].dtype == "object"]

    # Select up to 9 informative columns for a 3×3 grid
    plot_cols = cat_cols[:9]
    if not plot_cols:
        print("No suitable categorical columns found for plotting.")
        return

    n_cols = 3
    n_rows = (len(plot_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if len(plot_cols) == 1 else axes.flatten()

    for i, col in enumerate(plot_cols):
        counts = df[col].value_counts().head(8)
        sns.barplot(x=counts.values, y=counts.index, ax=axes[i], palette="viridis")
        axes[i].set_title(col[:40], fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Count")
        axes[i].set_ylabel("")

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Frequency Distributions of Key Categorical Features", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_categorical_distributions.png"))
    plt.close()
    print("→ Saved: eda_categorical_distributions.png\n")


def preliminary_correlation(df: pd.DataFrame) -> None:
    """
    Compute a preliminary correlation heatmap using label encoding.
    
    NOTE: This is an approximation. Label encoding imposes ordinal
    relationships on nominal variables, so this heatmap should be
    interpreted with caution. Its purpose is to provide a first
    rough overview of pairwise associations.
    """
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include="object").columns:
        df_encoded[col] = df_encoded[col].astype("category").cat.codes

    # Drop columns that are all NaN after encoding
    df_encoded = df_encoded.dropna(axis=1, how="all")

    corr = df_encoded.corr()

    # ── Figure 2: Correlation heatmap ──
    fig, ax = plt.subplots(figsize=(20, 16))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, cmap="coolwarm", center=0,
        square=True, linewidths=0.3, ax=ax,
        cbar_kws={"shrink": 0.6, "label": "Correlation"},
        xticklabels=True, yticklabels=True,
    )
    ax.set_title("Figure 2: Correlation Heatmap of Encoded Survey Variables",
                 fontsize=14, fontweight="bold", pad=20)
    ax.tick_params(axis="both", labelsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig2_correlation_heatmap.png"))
    plt.close()
    print("→ Saved: fig2_correlation_heatmap.png\n")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main(filepath: str) -> pd.DataFrame:
    print("\n" + "═" * 60)
    print("  STEP 1: EXPLORATORY DATA ANALYSIS")
    print("═" * 60 + "\n")

    df = load_data(filepath)
    basic_info(df)
    missing_value_analysis(df)
    descriptive_statistics(df)
    categorical_distributions(df)
    preliminary_correlation(df)

    print("✓ Exploration complete. Review the output/ folder for figures.\n")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA for Mental Health in Tech 2016")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV file")
    args = parser.parse_args()
    main(args.data)

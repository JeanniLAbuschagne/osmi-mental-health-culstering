"""
visualisation.py
=================
Step 5: Cluster profile visualisations and annotated projection plots.

This script produces the final presentation-quality figures:
  - Figure 5: t-SNE projection coloured by cluster
  - Figure 6: Cluster profiles (key feature distributions)
  - Figure 7: UMAP embedding coloured by cluster

Usage:
    python visualisation.py

Reads:  output/preprocessed_data.csv, output/cluster_labels.csv,
        output/tsne_2d.csv, output/umap_2d.csv
Writes: fig5_tsne_clusters.png, fig6_cluster_profiles.png,
        fig7_umap_clusters.png, cluster_summary_stats.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

# Cluster names for interpretation
CLUSTER_NAMES = {
    0: "Supported & Open",
    1: "At Risk but Unaware",
    2: "Reluctant & Stigmatised",
    3: "Disengaged / Low Relevance",
}

CLUSTER_COLORS = {
    0: "#4CAF50",   # green
    1: "#F44336",   # red
    2: "#FF9800",   # orange
    3: "#2196F3",   # blue
}


def load_all():
    """Load all required files."""
    data = pd.read_csv(os.path.join(OUTPUT_DIR, "preprocessed_data.csv"))
    labels = pd.read_csv(os.path.join(OUTPUT_DIR, "cluster_labels.csv"))["cluster"].values
    
    tsne_path = os.path.join(OUTPUT_DIR, "tsne_2d.csv")
    umap_path = os.path.join(OUTPUT_DIR, "umap_2d.csv")
    
    tsne_df = pd.read_csv(tsne_path) if os.path.exists(tsne_path) else None
    umap_df = pd.read_csv(umap_path) if os.path.exists(umap_path) else None
    
    print(f"Data: {data.shape}, Labels: {len(labels)} unique clusters: {len(set(labels))}")
    return data, labels, tsne_df, umap_df


# ──────────────────────────────────────────────
# Figure 5: t-SNE with cluster labels
# ──────────────────────────────────────────────
def plot_tsne_clusters(tsne_df: pd.DataFrame, labels: np.ndarray) -> None:
    """
    2-D t-SNE scatter plot coloured by K-Means cluster assignment.
    
    This is the primary visualisation for communicating the clustering
    result to a non-technical audience.  The spatial separation of
    clusters provides intuitive evidence for the segmentation.
    """
    if tsne_df is None:
        print("⚠ t-SNE data not found. Skipping Figure 5.")
        return
    
    print("── Figure 5: t-SNE with cluster labels ──")
    
    fig, ax = plt.subplots(figsize=(12, 9))
    
    n_clusters = len(set(labels))
    for c in range(n_clusters):
        mask = labels == c
        name = CLUSTER_NAMES.get(c, f"Cluster {c}")
        color = CLUSTER_COLORS.get(c, f"C{c}")
        ax.scatter(
            tsne_df.loc[mask, "tSNE_1"],
            tsne_df.loc[mask, "tSNE_2"],
            s=20, alpha=0.6, c=color, label=f"{name} (n={mask.sum()})",
            edgecolors="white", linewidths=0.3,
        )
    
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
    ax.set_title("Figure 5: t-SNE Projection with K-Means Cluster Labels",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="best", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig5_tsne_clusters.png"))
    plt.close()
    print("→ Saved: fig5_tsne_clusters.png\n")


# ──────────────────────────────────────────────
# Figure 6: Cluster profiles
# ──────────────────────────────────────────────
def plot_cluster_profiles(data: pd.DataFrame, labels: np.ndarray) -> None:
    """
    Grouped bar charts showing the mean value of key features per cluster.
    
    These profile charts are designed for the HR department to understand
    what distinguishes each cluster.  Features are selected based on
    relevance to mental health programme design.
    """
    print("── Figure 6: Cluster profiles ──")
    
    data_with_labels = data.copy()
    data_with_labels["cluster"] = labels
    
    # Select features to profile (pick up to 8 columns that exist)
    # Prefer engineered features and informative encoded columns
    candidate_features = []
    
    # First: check for engineered features
    for col in data.columns:
        if "stigma" in col.lower() or "resource" in col.lower() or "awareness" in col.lower():
            candidate_features.append(col)
    
    # Then: pick features with moderate variance (informative)
    remaining = [c for c in data.columns if c not in candidate_features]
    variances = data[remaining].var().sort_values(ascending=False)
    candidate_features += variances.head(8 - len(candidate_features)).index.tolist()
    
    # Limit to 8
    features = candidate_features[:8]
    
    if not features:
        print("⚠ No suitable features found for profiling.")
        return
    
    # Compute cluster means
    cluster_means = data_with_labels.groupby("cluster")[features].mean()
    n_clusters = len(cluster_means)
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for i, feat in enumerate(features):
        if i >= len(axes):
            break
        ax = axes[i]
        values = cluster_means[feat].values
        bars = ax.bar(
            range(n_clusters), values,
            color=[CLUSTER_COLORS.get(c, f"C{c}") for c in range(n_clusters)],
            edgecolor="white", linewidth=0.8
        )
        ax.set_xticks(range(n_clusters))
        ax.set_xticklabels([CLUSTER_NAMES.get(c, f"C{c}") for c in range(n_clusters)],
                           rotation=30, ha="right", fontsize=8)
        ax.set_title(feat[:35], fontsize=9, fontweight="bold")
        ax.axhline(y=data[feat].mean(), color="gray", linestyle="--", alpha=0.5, linewidth=1)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", fontsize=7)
    
    # Hide unused axes
    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle("Figure 6: Cluster Profiles — Key Feature Distributions per Cluster",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig6_cluster_profiles.png"))
    plt.close()
    print("→ Saved: fig6_cluster_profiles.png\n")


# ──────────────────────────────────────────────
# Figure 7: UMAP with cluster labels
# ──────────────────────────────────────────────
def plot_umap_clusters(umap_df: pd.DataFrame, labels: np.ndarray) -> None:
    """
    2-D UMAP scatter plot coloured by K-Means cluster assignment.
    
    UMAP complements t-SNE by better preserving global structure.
    This figure provides a second perspective on cluster separability.
    """
    if umap_df is None:
        print("⚠ UMAP data not found. Skipping Figure 7.")
        return
    
    print("── Figure 7: UMAP with cluster labels ──")
    
    fig, ax = plt.subplots(figsize=(12, 9))
    
    n_clusters = len(set(labels))
    for c in range(n_clusters):
        mask = labels == c
        name = CLUSTER_NAMES.get(c, f"Cluster {c}")
        color = CLUSTER_COLORS.get(c, f"C{c}")
        ax.scatter(
            umap_df.loc[mask, "UMAP_1"],
            umap_df.loc[mask, "UMAP_2"],
            s=20, alpha=0.6, c=color, label=f"{name} (n={mask.sum()})",
            edgecolors="white", linewidths=0.3,
        )
    
    ax.set_xlabel("UMAP Dimension 1", fontsize=12)
    ax.set_ylabel("UMAP Dimension 2", fontsize=12)
    ax.set_title("Figure 7: UMAP Embedding Coloured by Cluster Assignment",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="best", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig7_umap_clusters.png"))
    plt.close()
    print("→ Saved: fig7_umap_clusters.png\n")


# ──────────────────────────────────────────────
# Summary statistics table
# ──────────────────────────────────────────────
def compute_summary_stats(data: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Compute and export a summary statistics table per cluster.
    
    This table is referenced in Section 6.3 of the case study
    and provides the quantitative basis for HR recommendations.
    """
    print("── Summary statistics per cluster ──")
    
    data_with_labels = data.copy()
    data_with_labels["cluster"] = labels
    
    summary = data_with_labels.groupby("cluster").agg(
        n_respondents=("cluster", "count"),
    )
    
    # Add percentage
    summary["pct_of_total"] = (summary["n_respondents"] / len(data) * 100).round(1)
    
    # Add mean of all numeric columns
    numeric_means = data_with_labels.groupby("cluster").mean()
    
    # Pick a few representative columns for the summary
    for col in data.columns[:10]:  # first 10 features
        summary[f"mean_{col[:20]}"] = numeric_means[col].round(3)
    
    # Add cluster names
    summary["cluster_name"] = [CLUSTER_NAMES.get(i, f"Cluster {i}") for i in summary.index]
    
    summary.to_csv(os.path.join(OUTPUT_DIR, "cluster_summary_stats.csv"))
    print(summary.to_string())
    print("\n→ Saved: cluster_summary_stats.csv\n")
    
    return summary


# ──────────────────────────────────────────────
# Cluster distribution pie chart
# ──────────────────────────────────────────────
def plot_cluster_distribution(labels: np.ndarray) -> None:
    """Pie chart showing the size of each cluster."""
    print("── Cluster distribution ──")
    
    unique, counts = np.unique(labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = [CLUSTER_COLORS.get(c, f"C{c}") for c in unique]
    names = [f"{CLUSTER_NAMES.get(c, f'Cluster {c}')}\n(n={cnt})" for c, cnt in zip(unique, counts)]
    
    wedges, texts, autotexts = ax.pie(
        counts, labels=names, colors=colors, autopct="%1.1f%%",
        startangle=140, pctdistance=0.8, textprops={"fontsize": 10}
    )
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight("bold")
    
    ax.set_title("Cluster Size Distribution", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_cluster_distribution.png"))
    plt.close()
    print("→ Saved: fig_cluster_distribution.png\n")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    print("\n" + "═" * 60)
    print("  STEP 5: VISUALISATION AND CLUSTER PROFILING")
    print("═" * 60 + "\n")
    
    data, labels, tsne_df, umap_df = load_all()
    
    plot_tsne_clusters(tsne_df, labels)
    plot_cluster_profiles(data, labels)
    plot_umap_clusters(umap_df, labels)
    plot_cluster_distribution(labels)
    compute_summary_stats(data, labels)
    
    print("✓ Visualisation complete. All figures saved to output/\n")


if __name__ == "__main__":
    main()

"""
dimensionality_reduction.py
============================
Step 3: Apply PCA, t-SNE, and UMAP to reduce the preprocessed feature space.

PCA is used for variance-preserving compression before clustering.
t-SNE and UMAP are used for 2-D visualisation of the high-dimensional data.

Usage:
    python dimensionality_reduction.py

Reads:  output/preprocessed_data.csv
Writes: output/pca_data.csv, output/tsne_2d.csv, output/umap_2d.csv,
        fig3_pca_variance.png, fig_tsne_raw.png, fig_umap_raw.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def load_preprocessed() -> pd.DataFrame:
    path = os.path.join(OUTPUT_DIR, "preprocessed_data.csv")
    df = pd.read_csv(path)
    print(f"Loaded preprocessed data: {df.shape}")
    # Replace any remaining NaNs with 0 (safety net)
    df = df.fillna(0)
    return df


# ──────────────────────────────────────────────
# 3.1  Principal Component Analysis
# ──────────────────────────────────────────────
def apply_pca(df: pd.DataFrame, variance_target: float = 0.70) -> tuple:
    """
    Apply PCA and select the number of components that explain at least
    `variance_target` of the total variance.
    
    Returns:
        pca_df:       DataFrame with PCA-transformed data
        n_components: number of components retained
        pca_model:    fitted PCA object
    
    Justification:
        PCA reduces dimensionality by projecting onto orthogonal axes of
        maximum variance.  Retaining ~70% of variance balances information
        preservation against dimensionality.  Note that PCA assumes linear
        relationships and may miss nonlinear structure (Jolliffe & Cadima, 2016).
    """
    print("\n── PRINCIPAL COMPONENT ANALYSIS ──")
    
    # Fit full PCA first to inspect explained variance
    pca_full = PCA(random_state=42)
    pca_full.fit(df.values)
    
    cumulative_var = np.cumsum(pca_full.explained_variance_ratio_)
    
    # Find number of components for target variance
    n_components = np.argmax(cumulative_var >= variance_target) + 1
    # If no single threshold is met, use all
    if cumulative_var[-1] < variance_target:
        n_components = len(cumulative_var)
    
    print(f"Components for {variance_target*100:.0f}% variance: {n_components}")
    print(f"Total features: {df.shape[1]}")
    print(f"Variance explained by {n_components} components: {cumulative_var[n_components-1]*100:.1f}%")
    
    # ── Figure 3: Cumulative explained variance ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: individual explained variance
    n_show = min(25, len(pca_full.explained_variance_ratio_))
    ax1.bar(range(1, n_show + 1), pca_full.explained_variance_ratio_[:n_show],
            color=sns.color_palette("Blues_d", n_show), edgecolor="white")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance Ratio")
    ax1.set_title("Individual Explained Variance")
    
    # Right: cumulative
    ax2.plot(range(1, len(cumulative_var) + 1), cumulative_var, "o-", color="#2196F3", markersize=3)
    ax2.axhline(y=variance_target, color="red", linestyle="--", label=f"{variance_target*100:.0f}% threshold")
    ax2.axvline(x=n_components, color="green", linestyle="--", alpha=0.7, label=f"n = {n_components}")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Explained Variance")
    ax2.set_title("Cumulative Explained Variance")
    ax2.legend()
    ax2.set_ylim(0, 1.05)
    
    fig.suptitle("Figure 3: PCA — Explained Variance Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig3_pca_variance.png"))
    plt.close()
    print("→ Saved: fig3_pca_variance.png")
    
    # Fit reduced PCA
    pca = PCA(n_components=n_components, random_state=42)
    pca_data = pca.fit_transform(df.values)
    pca_df = pd.DataFrame(pca_data, columns=[f"PC{i+1}" for i in range(n_components)])
    
    pca_df.to_csv(os.path.join(OUTPUT_DIR, "pca_data.csv"), index=False)
    print(f"→ Saved: pca_data.csv ({pca_df.shape})")
    
    return pca_df, n_components, pca


# ──────────────────────────────────────────────
# 3.2  t-SNE
# ──────────────────────────────────────────────
def apply_tsne(df: pd.DataFrame, perplexity: int = 30, n_iter: int = 1000) -> pd.DataFrame:
    """
    Apply t-SNE for 2-D visualisation.
    
    Parameters:
        perplexity: Balances local vs global structure (default 30).
        n_iter:     Number of optimisation iterations.
    
    Justification:
        t-SNE is a nonlinear technique that preserves local neighbourhood
        relationships, making it ideal for visualising clusters.  However,
        it distorts global distances, so it is used only for visualisation,
        not as clustering input (van der Maaten & Hinton, 2008).
    """
    print("\n── t-SNE (2-D EMBEDDING) ──")
    print(f"Parameters: perplexity={perplexity}, n_iter={n_iter}")
    
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter,
                random_state=42, init="pca", learning_rate="auto")
    tsne_data = tsne.fit_transform(df.values)
    tsne_df = pd.DataFrame(tsne_data, columns=["tSNE_1", "tSNE_2"])
    
    # Quick scatter (without cluster labels — those come later)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(tsne_df["tSNE_1"], tsne_df["tSNE_2"], s=8, alpha=0.5, c="#607D8B")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_title("t-SNE Projection (before clustering)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_tsne_raw.png"))
    plt.close()
    
    tsne_df.to_csv(os.path.join(OUTPUT_DIR, "tsne_2d.csv"), index=False)
    print(f"→ Saved: tsne_2d.csv, fig_tsne_raw.png")
    
    return tsne_df


# ──────────────────────────────────────────────
# 3.3  UMAP
# ──────────────────────────────────────────────
def apply_umap(df: pd.DataFrame, n_neighbors: int = 15, min_dist: float = 0.1) -> pd.DataFrame:
    """
    Apply UMAP for 2-D visualisation.
    
    Parameters:
        n_neighbors: Size of local neighbourhood (default 15).
        min_dist:    Minimum distance between points in embedding (default 0.1).
    
    Justification:
        UMAP offers a complementary view to t-SNE, often preserving global
        structure better while maintaining local cluster fidelity.  Like t-SNE,
        it is used for visualisation only (McInnes et al., 2018).
    """
    print("\n── UMAP (2-D EMBEDDING) ──")
    print(f"Parameters: n_neighbors={n_neighbors}, min_dist={min_dist}")
    
    try:
        import umap
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors,
                            min_dist=min_dist, random_state=42, metric="euclidean")
        umap_data = reducer.fit_transform(df.values)
        umap_df = pd.DataFrame(umap_data, columns=["UMAP_1", "UMAP_2"])
        
        # Quick scatter
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(umap_df["UMAP_1"], umap_df["UMAP_2"], s=8, alpha=0.5, c="#795548")
        ax.set_xlabel("UMAP Dimension 1")
        ax.set_ylabel("UMAP Dimension 2")
        ax.set_title("UMAP Projection (before clustering)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "fig_umap_raw.png"))
        plt.close()
        
        umap_df.to_csv(os.path.join(OUTPUT_DIR, "umap_2d.csv"), index=False)
        print(f"→ Saved: umap_2d.csv, fig_umap_raw.png")
        return umap_df
    
    except ImportError:
        print("⚠ umap-learn not installed. Skipping UMAP.")
        print("  Install with: pip install umap-learn")
        return None


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    print("\n" + "═" * 60)
    print("  STEP 3: DIMENSIONALITY REDUCTION")
    print("═" * 60 + "\n")
    
    df = load_preprocessed()
    
    pca_df, n_components, pca_model = apply_pca(df, variance_target=0.70)
    tsne_df = apply_tsne(pca_df, perplexity=30, n_iter=1000)
    umap_df = apply_umap(pca_df, n_neighbors=15, min_dist=0.1)
    
    print("\n✓ Dimensionality reduction complete.\n")
    return pca_df, tsne_df, umap_df


if __name__ == "__main__":
    main()

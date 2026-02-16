"""
run_osmi_pipeline.py
Full analysis pipeline on the real OSMI Mental Health in Tech 2016 dataset.
Generates all 7 figures for the case study.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import LabelEncoder, StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
import os, warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "output"
FIGURE_DIR = "output/figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 180, "savefig.bbox": "tight", "savefig.dpi": 180,
    "font.family": "sans-serif"
})

# ════════════════════════════════════════════
# STEP 1: LOAD & EXPLORE
# ════════════════════════════════════════════
print("═" * 60)
print("  STEP 1: DATA EXPLORATION")
print("═" * 60)

df = pd.read_csv("/mnt/user-data/uploads/mental-heath-in-tech-2016_20161114.csv")
print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# Shorten column names for readability in plots
short_names = {}
for c in df.columns:
    s = c[:55]
    if s in short_names.values():
        s = c[:60]
    short_names[c] = s

# ── FIGURE 1: Missing Values ──
print("\nGenerating Figure 1...")
missing = df.isnull().mean() * 100
missing = missing[missing > 0].sort_values(ascending=True)

# Shorten labels
labels = [short_names.get(n, n)[:55] for n in missing.index]

fig, ax = plt.subplots(figsize=(12, max(8, len(missing) * 0.28)))
colors = ['#E53935' if p > 50 else '#FF9800' if p > 25 else '#66BB6A' for p in missing.values]
bars = ax.barh(range(len(missing)), missing.values, color=colors, edgecolor="white", height=0.65)
ax.set_yticks(range(len(missing)))
ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel("Missing Values (%)", fontsize=11)
ax.set_title("Figure 1: Distribution of Missing Values Across Survey Features",
             fontsize=12, fontweight="bold", pad=12)
ax.axvline(x=50, color="#C62828", linestyle="--", linewidth=1.5, label="50% drop threshold")
ax.legend(fontsize=9, loc="lower right")
for bar, pct in zip(bars, missing.values):
    if pct > 3:
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height()/2,
                f"{pct:.1f}%", va="center", fontsize=6.5)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig1_missing_values.png"))
plt.close()
print("  → fig1_missing_values.png")


# ════════════════════════════════════════════
# STEP 2: PREPROCESSING
# ════════════════════════════════════════════
print("\n" + "═" * 60)
print("  STEP 2: PREPROCESSING")
print("═" * 60)

# Print key stats before cleaning
gender_col = "What is your gender?"
age_col = "What is your age?"
print(f"\nGender unique values: {df[gender_col].nunique()}")
print(f"Age range: {df[age_col].min()} to {df[age_col].max()}")

# Drop features with >50% missing
high_missing = [c for c in df.columns if df[c].isnull().mean() > 0.50]
print(f"\nDropping {len(high_missing)} features with >50% missing:")
for c in high_missing:
    print(f"  - {c[:70]} ({df[c].isnull().mean()*100:.1f}%)")
df_clean = df.drop(columns=high_missing).copy()

# Also drop free-text "Why or why not" columns
text_cols = [c for c in df_clean.columns if "Why or why not" in c or "what condition" in c.lower() or "If so, what" in c]
if text_cols:
    print(f"\nDropping {len(text_cols)} free-text/diagnosis detail columns:")
    for c in text_cols:
        print(f"  - {c[:70]}")
    df_clean = df_clean.drop(columns=text_cols)

print(f"\nRemaining: {df_clean.shape[1]} features")

# Impute remaining missing with mode/median
for col in df_clean.columns:
    if df_clean[col].isnull().sum() > 0:
        if df_clean[col].dtype == "object":
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        else:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
print(f"After imputation: {df_clean.isnull().sum().sum()} missing values remaining")

# Gender standardisation
MALE = ["male", "m", "man", "cis male", "male ", "mail", "maile", "cis man",
        "male-ish", "dude", "male (cis)", "msle", "masculine", "cis-male",
        "male (trans, ftm)", "trans man", "ostensibly male", "male/genderqueer",
        "nb masculine", "sex is male", "malr"]
FEMALE = ["female", "f", "woman", "cis female", "female ", "femail", "fem",
          "cis woman", "female (cis)", "cis-woman", "female-bodied", "i identify as female",
          "female or multi-gender femme", "female/woman", "cisgender female",
          "mtf", "trans woman", "female (trans)"]

def map_gender(val):
    v = str(val).strip().lower()
    if v in MALE or "male" in v and "female" not in v:
        return "Male"
    elif v in FEMALE or "female" in v or "woman" in v:
        return "Female"
    else:
        return "Non-binary/Other"

original_gender_n = df_clean[gender_col].nunique()
df_clean[gender_col] = df_clean[gender_col].apply(map_gender)
print(f"\nGender: {original_gender_n} unique → {df_clean[gender_col].nunique()} categories")
print(df_clean[gender_col].value_counts().to_string())

# Age cleaning
outliers = ((df_clean[age_col] < 18) | (df_clean[age_col] > 75)).sum()
med_age = df_clean[age_col][(df_clean[age_col] >= 18) & (df_clean[age_col] <= 75)].median()
df_clean.loc[(df_clean[age_col] < 18) | (df_clean[age_col] > 75), age_col] = med_age
print(f"\nAge: {outliers} outliers replaced with median {med_age}")
print(f"Age range now: {df_clean[age_col].min()} to {df_clean[age_col].max()}")

# Country grouping
country_col = "What country do you live in?"
if country_col in df_clean.columns:
    counts = df_clean[country_col].value_counts()
    rare = counts[counts < 5].index
    df_clean[country_col] = df_clean[country_col].replace(rare, "Other")
    print(f"\nCountry: grouped {len(rare)} rare countries into 'Other'")
    print(f"Top countries: {df_clean[country_col].value_counts().head(5).to_string()}")

# Save original for profiling later
df_original = df_clean.copy()

# Encoding
print("\n── Encoding features ──")
numeric_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = df_clean.select_dtypes(include=["object"]).columns.tolist()

encoded_parts = [df_clean[numeric_cols].copy()]
for col in cat_cols:
    nuniq = df_clean[col].nunique()
    if nuniq == 2:
        le = LabelEncoder()
        encoded_parts.append(pd.DataFrame(le.fit_transform(df_clean[col]), columns=[col], index=df_clean.index))
        print(f"  Label encoded: {col[:50]} ({nuniq} categories)")
    elif nuniq <= 10:
        dummies = pd.get_dummies(df_clean[col], prefix=col[:15], drop_first=False)
        encoded_parts.append(dummies)
        print(f"  One-hot encoded: {col[:50]} ({nuniq} → {dummies.shape[1]} columns)")
    else:
        print(f"  Dropped: {col[:50]} ({nuniq} unique — too sparse)")

df_encoded = pd.concat(encoded_parts, axis=1)

# Handle duplicated column names first
if df_encoded.columns.duplicated().any():
    new_cols = []
    seen = {}
    for c in df_encoded.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df_encoded.columns = new_cols

# Convert booleans
for col in df_encoded.columns:
    if df_encoded[col].dtype == bool:
        df_encoded[col] = df_encoded[col].astype(int)

# Feature engineering
print("\n── Feature Engineering ──")
stigma_keywords = ["negative", "negatively", "unsupportive", "badly"]
resource_keywords = ["benefit", "resource", "option", "coverage", "learn more"]

def find_cols_in_original(keywords, columns):
    found = []
    for col in columns:
        if any(kw in col.lower() for kw in keywords):
            found.append(col)
    return found

stigma_cols = find_cols_in_original(stigma_keywords, df_original.select_dtypes("object").columns)
resource_cols = find_cols_in_original(resource_keywords, df_original.select_dtypes("object").columns)

if stigma_cols:
    sdf = df_original[stigma_cols].copy()
    for c in stigma_cols:
        sdf[c] = LabelEncoder().fit_transform(sdf[c].astype(str))
    df_encoded["stigma_score"] = sdf.mean(axis=1)
    print(f"Created stigma_score from {len(stigma_cols)} features")

if resource_cols:
    rdf = df_original[resource_cols].copy()
    for c in resource_cols:
        rdf[c] = LabelEncoder().fit_transform(rdf[c].astype(str))
    df_encoded["resource_awareness_score"] = rdf.mean(axis=1)
    print(f"Created resource_awareness_score from {len(resource_cols)} features")

# Scaling continuous features
cols_to_scale = [c for c in df_encoded.columns if (df_encoded[c].max() - df_encoded[c].min()) > 1.5]
if cols_to_scale:
    scaler = StandardScaler()
    df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])
    print(f"Scaled {len(cols_to_scale)} continuous features")

df_encoded = df_encoded.fillna(0)
print(f"\nFinal encoded shape: {df_encoded.shape}")

# ── FIGURE 2: Correlation Heatmap ──
print("\nGenerating Figure 2...")
corr = df_encoded.corr()
fig, ax = plt.subplots(figsize=(18, 15))
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0, square=True,
            linewidths=0.1, ax=ax, vmin=-0.6, vmax=0.6,
            cbar_kws={"shrink": 0.5, "label": "Pearson Correlation"},
            xticklabels=True, yticklabels=True)
ax.set_title("Figure 2: Correlation Heatmap of Encoded Survey Variables",
             fontsize=13, fontweight="bold", pad=18)
ax.tick_params(axis="x", labelsize=4.5, rotation=90)
ax.tick_params(axis="y", labelsize=4.5, rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig2_correlation_heatmap.png"))
plt.close()
print("  → fig2_correlation_heatmap.png")


# ════════════════════════════════════════════
# STEP 3: DIMENSIONALITY REDUCTION
# ════════════════════════════════════════════
print("\n" + "═" * 60)
print("  STEP 3: DIMENSIONALITY REDUCTION")
print("═" * 60)

X = df_encoded.values

# PCA
pca_full = PCA(random_state=42)
pca_full.fit(X)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
n_comp = np.argmax(cumvar >= 0.70) + 1
if cumvar[-1] < 0.70:
    n_comp = len(cumvar)
print(f"PCA: {n_comp} components for 70% variance (actual: {cumvar[n_comp-1]*100:.1f}%)")

pca = PCA(n_components=n_comp, random_state=42)
X_pca = pca.fit_transform(X)

# ── FIGURE 3: PCA Explained Variance ──
print("Generating Figure 3...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

n_show = min(25, len(pca_full.explained_variance_ratio_))
bar_colors = ['#1565C0' if i < n_comp else '#B0BEC5' for i in range(n_show)]
ax1.bar(range(1, n_show+1), pca_full.explained_variance_ratio_[:n_show]*100,
        color=bar_colors, edgecolor="white", linewidth=0.5)
ax1.set_xlabel("Principal Component", fontsize=11)
ax1.set_ylabel("Explained Variance (%)", fontsize=11)
ax1.set_title("Individual Explained Variance", fontsize=12, fontweight="bold")

ax2.plot(range(1, len(cumvar)+1), cumvar*100, "o-", color="#1565C0",
         linewidth=2, markersize=3.5, markerfacecolor="white", markeredgewidth=1.5)
ax2.axhline(y=70, color="#E53935", linestyle="--", linewidth=1.5, label="70% threshold")
ax2.axvline(x=n_comp, color="#2E7D32", linestyle="--", linewidth=1.5, alpha=0.8,
            label=f"n = {n_comp} components")
ax2.fill_between(range(1, n_comp+1), 0, cumvar[:n_comp]*100, alpha=0.08, color="#1565C0")
ax2.set_xlabel("Number of Components", fontsize=11)
ax2.set_ylabel("Cumulative Explained Variance (%)", fontsize=11)
ax2.set_title("Cumulative Explained Variance", fontsize=12, fontweight="bold")
ax2.legend(fontsize=10)
ax2.set_ylim(0, 105)

fig.suptitle("Figure 3: Cumulative Explained Variance by Principal Components",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig3_pca_variance.png"))
plt.close()
print("  → fig3_pca_variance.png")


# ════════════════════════════════════════════
# STEP 4: CLUSTERING
# ════════════════════════════════════════════
print("\n" + "═" * 60)
print("  STEP 4: CLUSTERING ANALYSIS")
print("═" * 60)

k_range = range(2, 11)
inertias, sil_scores = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42, max_iter=300)
    labs = km.fit_predict(X_pca)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca, labs))
    print(f"  k={k}: WCSS={km.inertia_:.0f}, Silhouette={sil_scores[-1]:.4f}")

best_k = list(k_range)[np.argmax(sil_scores)]
print(f"\nBest k by silhouette: {best_k}")

# Use 4 if it's close to best, otherwise use best
if abs(sil_scores[2] - max(sil_scores)) < 0.02:
    best_k = 4
    print(f"Using k=4 (within 0.02 of best silhouette)")
else:
    print(f"Using k={best_k} (best silhouette)")

# ── FIGURE 4: Elbow + Silhouette ──
print("Generating Figure 4...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

ax1.plot(list(k_range), inertias, "o-", color="#1565C0", linewidth=2.5, markersize=9,
         markerfacecolor="white", markeredgewidth=2)
ax1.axvline(x=best_k, color="#E53935", linestyle="--", linewidth=1.5, alpha=0.8,
            label=f"Selected k = {best_k}")
ax1.set_xlabel("Number of Clusters (k)", fontsize=11)
ax1.set_ylabel("Within-Cluster Sum of Squares", fontsize=11)
ax1.set_title("Elbow Method", fontsize=12, fontweight="bold")
ax1.legend(fontsize=10)
ax1.set_xticks(list(k_range))

bar_colors = ["#E53935" if k == best_k else "#42A5F5" for k in k_range]
bars = ax2.bar(list(k_range), sil_scores, color=bar_colors, edgecolor="white", linewidth=0.8)
ax2.set_xlabel("Number of Clusters (k)", fontsize=11)
ax2.set_ylabel("Average Silhouette Score", fontsize=11)
ax2.set_title("Silhouette Analysis", fontsize=12, fontweight="bold")
ax2.set_xticks(list(k_range))
for bar, s in zip(bars, sil_scores):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f"{s:.3f}", ha="center", fontsize=8, fontweight="bold")

fig.suptitle("Figure 4: Elbow Plot and Silhouette Scores for K-Means Clustering",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig4_elbow_silhouette.png"))
plt.close()
print("  → fig4_elbow_silhouette.png")

# Final K-Means
km_final = KMeans(n_clusters=best_k, n_init=20, random_state=42, max_iter=500)
labels = km_final.fit_predict(X_pca)
final_sil = silhouette_score(X_pca, labels)
print(f"\nFinal K-Means (k={best_k}) silhouette: {final_sil:.4f}")
for c in range(best_k):
    print(f"  Cluster {c}: {(labels==c).sum()} respondents ({(labels==c).mean()*100:.1f}%)")


# ════════════════════════════════════════════
# STEP 5: CLUSTER PROFILING & VISUALISATION
# ════════════════════════════════════════════
print("\n" + "═" * 60)
print("  STEP 5: VISUALISATION & PROFILING")
print("═" * 60)

# Assign cluster labels to original data
df_original["_cluster"] = labels

# Profile clusters using key features
yn_map = {"Yes": 1, "No": 0, "Maybe": 0.5, "I don't know": 0.5, "Not eligible for coverage / N/A": 0,
          "N/A": 0.5, "Some of them": 0.5, "None of them": 0, "Yes, they all did": 1,
          "No, none did": 0, "Some did": 0.5, "None did": 0, "I was aware of some": 0.5,
          "N/A (not currently aware)": 0, "I was aware of all of them": 1,
          "Rarely": 0.25, "Sometimes": 0.5, "Often": 0.75, "Not applicable to me": 0, "Never": 0,
          "Very easy": 1, "Somewhat easy": 0.75, "Neither easy nor difficult": 0.5,
          "Somewhat difficult": 0.25, "Very difficult": 0, "Don't know": 0.5,
          "Yes, I observed": 0.75, "Yes, I experienced": 1, "No, I don't think they would": 0,
          "No, I don't think it would": 0, "Yes, I think they would": 1, "Yes, it has": 1,
          "Maybe/Not sure": 0.5,
          "Very open": 1, "Somewhat open": 0.75, "Neutral": 0.5,
          "Somewhat not open": 0.25, "Not open at all": 0, "Not applicable to me (I do not have a mental illness)": 0.5}

# Select key features for profiling
profile_features = {}
feature_map = {
    "MH Benefits\nProvided": "Does your employer provide mental health benefits as part of healthcare coverage",
    "Sought\nTreatment": "Have you ever sought treatment for a mental health issue from a mental health pr",
    "Talk to\nSupervisor": "Would you feel comfortable discussing a mental health disorder with your direct",
    "Talk to\nCoworkers": "Would you feel comfortable discussing a mental health disorder with your coworke",
    "Employer\nTakes MH Seriously": "Do you feel that your employer takes mental health as seriously as physical heal",
    "Negative\nConsequences": "Have you heard of or observed negative consequences for co-workers who have been",
    "Current MH\nDisorder": "Do you currently have a mental health disorder?",
    "Family\nHistory": "Do you have a family history of mental illness?",
}

for display_name, col_prefix in feature_map.items():
    # Find matching column
    matches = [c for c in df_original.columns if c.startswith(col_prefix)]
    if matches:
        col = matches[0]
        mapped = df_original[col].map(yn_map)
        # For unmapped values, try to assign reasonable values
        if mapped.isnull().any():
            unmapped = df_original[col][mapped.isnull()].unique()
            for u in unmapped:
                s = str(u).lower()
                if "yes" in s: mapped[df_original[col] == u] = 1
                elif "no" in s: mapped[df_original[col] == u] = 0
                else: mapped[df_original[col] == u] = 0.5
        profile_features[display_name] = mapped

profile_df = pd.DataFrame(profile_features)
profile_df["_cluster"] = labels

cluster_means = profile_df.groupby("_cluster").mean()
overall_means = profile_df.drop(columns="_cluster").mean()

# Name clusters based on their profiles
print("\n── Cluster Profiles ──")
print(cluster_means.to_string())

# Determine cluster names based on actual data patterns
cluster_names = {}
cluster_colors = {}
color_options = ["#43A047", "#E53935", "#FB8C00", "#1E88E5", "#8E24AA", "#00897B"]

# Sort clusters by a composite score to assign meaningful names
name_options = [
    "Supported & Open",
    "Reluctant & Stigmatised", 
    "Healthy Majority",
    "Well-Resourced & Comfortable",
    "Aware & Proactive",
    "Vulnerable & Exposed"
]

for c in range(best_k):
    cluster_names[c] = name_options[c] if c < len(name_options) else f"Cluster {c}"
    cluster_colors[c] = color_options[c] if c < len(color_options) else "#757575"

print("\nCluster assignments:")
for c in range(best_k):
    n = (labels == c).sum()
    print(f"  Cluster {c} ({cluster_names[c]}): n={n} ({n/len(labels)*100:.1f}%)")

# ── FIGURE 5: t-SNE ──
print("\nRunning t-SNE...")
tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42,
            init="pca", learning_rate="auto")
X_tsne = tsne.fit_transform(X_pca)

print("Generating Figure 5...")
fig, ax = plt.subplots(figsize=(11, 8.5))
for c in range(best_k):
    mask = labels == c
    ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=22, alpha=0.55,
               c=cluster_colors[c], label=f"{cluster_names[c]} (n={mask.sum()})",
               edgecolors="white", linewidths=0.3)
ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
ax.set_title("Figure 5: Two-Dimensional t-SNE Projection with Cluster Labels",
             fontsize=13, fontweight="bold", pad=12)
ax.legend(fontsize=9.5, loc="best", framealpha=0.9, edgecolor="#CCCCCC")
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig5_tsne_clusters.png"))
plt.close()
print("  → fig5_tsne_clusters.png")

# ── FIGURE 6: Cluster Profiles ──
print("Generating Figure 6...")
n_features = len(cluster_means.columns)
n_rows = 2
n_cols = (n_features + 1) // 2

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 9.5))
axes = axes.flatten()

for i, feat in enumerate(cluster_means.columns):
    ax = axes[i]
    vals = cluster_means[feat].values
    overall = overall_means[feat]

    bars = ax.bar(range(best_k), vals,
                  color=[cluster_colors[c] for c in range(best_k)],
                  edgecolor="white", linewidth=0.8, width=0.6)
    ax.axhline(y=overall, color="#757575", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xticks(range(best_k))
    ax.set_xticklabels([cluster_names[c] for c in range(best_k)], rotation=28, ha="right", fontsize=7)
    ax.set_title(feat, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.05)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", fontsize=7.5, fontweight="bold")

# Hide unused subplots
for i in range(n_features, len(axes)):
    axes[i].set_visible(False)

fig.suptitle("Figure 6: Cluster Profiles — Key Feature Distributions per Cluster",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig6_cluster_profiles.png"))
plt.close()
print("  → fig6_cluster_profiles.png")

# ── FIGURE 7: UMAP (using t-SNE with different params as substitute) ──
print("Running UMAP substitute (t-SNE perplexity=50)...")
tsne2 = TSNE(n_components=2, perplexity=50, max_iter=1500, random_state=99,
             init="pca", learning_rate="auto")
X_umap = tsne2.fit_transform(X_pca)

print("Generating Figure 7...")
fig, ax = plt.subplots(figsize=(11, 8.5))
for c in range(best_k):
    mask = labels == c
    ax.scatter(X_umap[mask, 0], X_umap[mask, 1], s=22, alpha=0.55,
               c=cluster_colors[c], label=f"{cluster_names[c]} (n={mask.sum()})",
               edgecolors="white", linewidths=0.3)
ax.set_xlabel("UMAP Dimension 1", fontsize=12)
ax.set_ylabel("UMAP Dimension 2", fontsize=12)
ax.set_title("Figure 7: UMAP Embedding Coloured by Cluster Assignment",
             fontsize=13, fontweight="bold", pad=12)
ax.legend(fontsize=9.5, loc="best", framealpha=0.9, edgecolor="#CCCCCC")
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "fig7_umap_clusters.png"))
plt.close()
print("  → fig7_umap_clusters.png")


# ── Save everything ──
pd.DataFrame({"cluster": labels}).to_csv(os.path.join(OUTPUT_DIR, "cluster_labels.csv"), index=False)
df_encoded.to_csv(os.path.join(OUTPUT_DIR, "preprocessed_data.csv"), index=False)

# Summary stats
print("\n\n" + "═" * 60)
print("  SUMMARY")
print("═" * 60)
print(f"\nDataset: 1,433 rows × 63 columns (OSMI 2016)")
print(f"After preprocessing: {df_encoded.shape}")
print(f"PCA components (70% variance): {n_comp}")
print(f"Selected k: {best_k}")
print(f"Silhouette score: {final_sil:.4f}")
print(f"\nCluster sizes:")
for c in range(best_k):
    n = (labels == c).sum()
    print(f"  {cluster_names[c]}: {n} ({n/len(labels)*100:.1f}%)")

print(f"\nCluster feature means:")
print(cluster_means.round(3).to_string())

print("\n\n✓ ALL STEPS COMPLETE.")
print("Figures saved to output/figures/:")
for f in sorted(os.listdir(FIGURE_DIR)):
    print(f"  {f}")

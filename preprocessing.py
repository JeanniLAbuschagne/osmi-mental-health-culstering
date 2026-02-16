"""
preprocessing.py
=================
Step 2: Data cleaning, text standardisation, encoding, scaling, and feature engineering.

This script transforms the raw OSMI 2016 survey data into a numeric matrix suitable
for unsupervised learning algorithms.  Every decision is logged to stdout so the
analyst can trace and justify each step in the case study write-up.

Usage:
    python preprocessing.py --data path/to/mental-health-in-tech-2016.csv

Outputs:
    - output/preprocessed_data.csv     (cleaned, encoded matrix)
    - output/feature_names.txt         (ordered list of final feature names)
    - output/preprocessing_report.txt  (summary of all steps taken)
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import os
import warnings

warnings.filterwarnings("ignore")

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

report_lines = []  # accumulate log for the report file


def log(msg: str) -> None:
    """Print and record a message."""
    print(msg)
    report_lines.append(msg)


# ──────────────────────────────────────────────
# 2.1  Load raw data
# ──────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    log(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns from {filepath}")
    return df


# ──────────────────────────────────────────────
# 2.2  Handle missing values
# ──────────────────────────────────────────────
def handle_missing(df: pd.DataFrame, threshold: float = 50.0) -> pd.DataFrame:
    """
    Strategy:
      - Drop features with > threshold % missing (self-employment branch).
      - Impute remaining missing categoricals with mode.
      - Impute remaining missing numerics with median.
    
    Justification: Features above 50% missing are structurally absent due
    to conditional survey logic and carry more noise than signal.  Mode
    imputation is conservative for low-missingness categoricals.
    """
    log("\n── HANDLING MISSING VALUES ──")
    
    missing_pct = df.isnull().mean() * 100
    high_missing = missing_pct[missing_pct > threshold].index.tolist()
    log(f"Features with >{threshold}% missing ({len(high_missing)} features): {high_missing}")
    
    df = df.drop(columns=high_missing)
    log(f"Shape after dropping high-missing features: {df.shape}")

    # Impute remaining
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == "object":
                mode_val = df[col].mode()[0]
                n_imputed = df[col].isnull().sum()
                df[col] = df[col].fillna(mode_val)
                log(f"  Imputed '{col}' ({n_imputed} values) with mode: '{mode_val}'")
            else:
                median_val = df[col].median()
                n_imputed = df[col].isnull().sum()
                df[col] = df[col].fillna(median_val)
                log(f"  Imputed '{col}' ({n_imputed} values) with median: {median_val}")

    remaining_missing = df.isnull().sum().sum()
    log(f"Remaining missing values: {remaining_missing}")
    return df


# ──────────────────────────────────────────────
# 2.3  Gender standardisation
# ──────────────────────────────────────────────
GENDER_MAP_MALE = [
    "male", "m", "man", "cis male", "male.", "male (cis)", "man ", "mail",
    "maile", "cis man", "make", "guy (-ish) ^_^", "male ", "msle", "mal",
    "malr", "cis male ", "masculine", "male-ish", "dude"
]

GENDER_MAP_FEMALE = [
    "female", "f", "woman", "cis female", "female ", "cis-female/femme",
    "female (cis)", "femail", "femake", "woman ", "cis woman", "female-bodied"
]


def standardise_gender(df: pd.DataFrame) -> pd.DataFrame:
    """
    Consolidate 70+ free-text gender entries into three categories:
    Male, Female, Non-binary/Other.
    
    Justification: Reducing cardinality from 70+ to 3 prevents extreme
    sparsity in one-hot encoding while preserving meaningful variance.
    """
    log("\n── GENDER STANDARDISATION ──")
    
    gender_col = None
    for col in df.columns:
        if "gender" in col.lower():
            gender_col = col
            break
    
    if gender_col is None:
        log("No gender column found. Skipping.")
        return df

    original_unique = df[gender_col].nunique()
    
    df[gender_col] = df[gender_col].astype(str).str.strip().str.lower()

    def map_gender(val):
        val = str(val).strip().lower()
        if val in GENDER_MAP_MALE:
            return "Male"
        elif val in GENDER_MAP_FEMALE:
            return "Female"
        else:
            return "Non-binary/Other"

    df[gender_col] = df[gender_col].apply(map_gender)
    new_unique = df[gender_col].nunique()
    log(f"Gender: {original_unique} unique values → {new_unique} categories")
    log(f"Distribution:\n{df[gender_col].value_counts().to_string()}")
    
    return df


# ──────────────────────────────────────────────
# 2.4  Age cleaning
# ──────────────────────────────────────────────
def clean_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove unrealistic age values (< 18 or > 75) and replace with median.
    
    Justification: Ages outside working range are likely data-entry errors.
    """
    log("\n── AGE CLEANING ──")
    
    age_col = None
    for col in df.columns:
        if "age" in col.lower() and df[col].dtype in ["int64", "float64"]:
            age_col = col
            break
    
    if age_col is None:
        log("No numeric age column found. Skipping.")
        return df

    outliers = ((df[age_col] < 18) | (df[age_col] > 75)).sum()
    median_age = df[age_col][(df[age_col] >= 18) & (df[age_col] <= 75)].median()
    df.loc[(df[age_col] < 18) | (df[age_col] > 75), age_col] = median_age
    log(f"Replaced {outliers} outlier age values with median ({median_age:.0f})")
    
    return df


# ──────────────────────────────────────────────
# 2.5  Country grouping
# ──────────────────────────────────────────────
def group_rare_countries(df: pd.DataFrame, min_count: int = 5) -> pd.DataFrame:
    """
    Countries with fewer than min_count respondents are grouped into 'Other'.
    
    Justification: Prevents extremely sparse one-hot columns that add
    dimensionality without improving cluster separability.
    """
    log("\n── COUNTRY GROUPING ──")
    
    country_col = None
    for col in df.columns:
        col_lower = col.lower()
        if "country" in col_lower and "work" not in col_lower:
            country_col = col
            break
    
    if country_col is None:
        # Try any column with 'country'
        for col in df.columns:
            if "country" in col.lower():
                country_col = col
                break
    
    if country_col is None:
        log("No country column found. Skipping.")
        return df

    original_unique = df[country_col].nunique()
    counts = df[country_col].value_counts()
    rare = counts[counts < min_count].index
    df[country_col] = df[country_col].replace(rare, "Other")
    new_unique = df[country_col].nunique()
    log(f"Country: {original_unique} unique → {new_unique} (grouped {len(rare)} rare countries)")
    
    return df


# ──────────────────────────────────────────────
# 2.6  Feature encoding
# ──────────────────────────────────────────────
def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features into numeric representations:
      - Binary (Yes/No) → 0/1 label encoding
      - Ordinal features → ordinal integer encoding
      - Nominal features (≤10 categories) → one-hot encoding
      - Features with >10 categories → dropped (too sparse)
    
    Justification: Distance-based algorithms (K-Means) require numeric input.
    One-hot encoding is used for nominal variables to avoid imposing false
    ordinal relationships.  High-cardinality features are dropped to prevent
    dimensionality explosion (Potdar et al., 2017).
    """
    log("\n── FEATURE ENCODING ──")
    
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    
    log(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")
    log(f"Categorical columns ({len(cat_cols)}): {cat_cols}")

    encoded_parts = [df[numeric_cols].copy()]
    
    for col in cat_cols:
        unique_vals = df[col].nunique()
        unique_list = df[col].unique().tolist()
        
        # Binary features → label encode
        if unique_vals == 2:
            le = LabelEncoder()
            encoded_parts.append(
                pd.DataFrame(le.fit_transform(df[col]), columns=[col], index=df.index)
            )
            log(f"  Label-encoded '{col}' (binary: {unique_list})")
        
        # Low cardinality nominal → one-hot
        elif unique_vals <= 10:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
            encoded_parts.append(dummies)
            log(f"  One-hot encoded '{col}' ({unique_vals} categories → {dummies.shape[1]} columns)")
        
        # High cardinality → drop
        else:
            log(f"  Dropped '{col}' ({unique_vals} unique values — too sparse for one-hot)")

    df_encoded = pd.concat(encoded_parts, axis=1)
    # Convert boolean columns to int
    for col in df_encoded.columns:
        if df_encoded[col].dtype == bool:
            df_encoded[col] = df_encoded[col].astype(int)
    
    log(f"\nEncoded shape: {df_encoded.shape}")
    return df_encoded


# ──────────────────────────────────────────────
# 2.7  Feature engineering
# ──────────────────────────────────────────────
def engineer_features(df_original: pd.DataFrame, df_encoded: pd.DataFrame) -> pd.DataFrame:
    """
    Create two composite features:
    
    1. Stigma Score: Aggregates responses about perceived negative
       consequences of discussing mental health at work.
    2. Resource Awareness Score: Aggregates responses about knowledge
       of employer-provided mental health resources.
    
    These features condense thematically related survey items into
    single dimensions, reducing redundancy and potentially improving
    cluster separability.
    """
    log("\n── FEATURE ENGINEERING ──")
    
    # Identify columns related to stigma and resources by keyword matching
    # (column names in the OSMI dataset are long question-text strings)
    all_cols_lower = {c: c.lower() for c in df_original.columns}
    
    stigma_keywords = ["consequence", "negative", "coworker", "supervisor", "discuss", "mention"]
    resource_keywords = ["benefit", "resource", "option", "program", "employer provide", "coverage"]
    
    def find_relevant_cols(keywords, columns_map):
        relevant = []
        for col, col_lower in columns_map.items():
            if any(kw in col_lower for kw in keywords):
                if col in df_original.select_dtypes(include="object").columns:
                    relevant.append(col)
        return relevant
    
    stigma_cols = find_relevant_cols(stigma_keywords, all_cols_lower)
    resource_cols = find_relevant_cols(resource_keywords, all_cols_lower)
    
    if stigma_cols:
        # Create stigma score: encode each column as ordinal and average
        stigma_df = df_original[stigma_cols].copy()
        for col in stigma_cols:
            le = LabelEncoder()
            stigma_df[col] = le.fit_transform(stigma_df[col].astype(str))
        
        df_encoded["stigma_score"] = stigma_df.mean(axis=1)
        log(f"Created 'stigma_score' from {len(stigma_cols)} features: {stigma_cols[:3]}...")
    else:
        log("No stigma-related columns identified. Skipping stigma_score.")
    
    if resource_cols:
        resource_df = df_original[resource_cols].copy()
        for col in resource_cols:
            le = LabelEncoder()
            resource_df[col] = le.fit_transform(resource_df[col].astype(str))
        
        df_encoded["resource_awareness_score"] = resource_df.mean(axis=1)
        log(f"Created 'resource_awareness_score' from {len(resource_cols)} features: {resource_cols[:3]}...")
    else:
        log("No resource-related columns identified. Skipping resource_awareness_score.")

    log(f"Final shape after feature engineering: {df_encoded.shape}")
    return df_encoded


# ──────────────────────────────────────────────
# 2.8  Feature scaling
# ──────────────────────────────────────────────
def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply z-score standardisation to continuous features (age, engineered scores).
    Binary/one-hot features (0/1) are left unscaled to preserve interpretability.
    
    Justification: Without scaling, features with larger numerical ranges
    dominate Euclidean distance calculations in K-Means (Jain et al., 1999).
    """
    log("\n── FEATURE SCALING ──")
    
    scaler = StandardScaler()
    
    # Identify columns to scale: those with range > 1 (not binary/one-hot)
    cols_to_scale = []
    for col in df.columns:
        col_range = df[col].max() - df[col].min()
        if col_range > 1.5:  # not binary
            cols_to_scale.append(col)
    
    if cols_to_scale:
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        log(f"Scaled {len(cols_to_scale)} continuous features: {cols_to_scale}")
    else:
        log("No continuous features found to scale.")
    
    return df


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────
def preprocess(filepath: str) -> pd.DataFrame:
    print("\n" + "═" * 60)
    print("  STEP 2: PRE-PROCESSING AND FEATURE ENGINEERING")
    print("═" * 60 + "\n")

    df = load_data(filepath)
    df = handle_missing(df, threshold=50.0)
    df = standardise_gender(df)
    df = clean_age(df)
    df = group_rare_countries(df)
    
    df_original = df.copy()  # keep pre-encoding copy for feature engineering
    df_encoded = encode_features(df)
    df_encoded = engineer_features(df_original, df_encoded)
    df_encoded = scale_features(df_encoded)

    # Save outputs
    df_encoded.to_csv(os.path.join(OUTPUT_DIR, "preprocessed_data.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "feature_names.txt"), "w") as f:
        for col in df_encoded.columns:
            f.write(col + "\n")
    with open(os.path.join(OUTPUT_DIR, "preprocessing_report.txt"), "w") as f:
        f.write("\n".join(report_lines))

    log(f"\n✓ Pre-processing complete.")
    log(f"  Saved: preprocessed_data.csv ({df_encoded.shape})")
    log(f"  Saved: feature_names.txt")
    log(f"  Saved: preprocessing_report.txt")

    return df_encoded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-process OSMI 2016 data")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV file")
    args = parser.parse_args()
    preprocess(args.data)

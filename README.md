# Unsupervised Learning for Mental Health Insights in Technology-Related Jobs

This repository contains the complete analysis pipeline for a case study applying unsupervised learning techniques to the OSMI Mental Health in Tech Survey 2016.

## Overview

The analysis follows the Knowledge Discovery in Databases (KDD) process to identify distinct employee segments based on their mental health experiences, workplace support, and attitudes towards disclosure. The pipeline produces four interpretable clusters that can inform targeted HR interventions.

## Dataset

The OSMI Mental Health in Tech Survey 2016 dataset is publicly available at:
https://www.kaggle.com/osmi/mental-health-in-tech-2016

- 1,433 survey responses
- 63 features covering demographics, workplace conditions, and mental health attitudes

**To run the pipeline**, download the CSV file and place it in the same directory as the scripts.

## Repository Structure

| File | Description |
|------|-------------|
| `run_osmi_pipeline.py` | Complete end-to-end pipeline (Steps 1–5) |
| `data_exploration.py` | Exploratory data analysis module |
| `preprocessing.py` | Data cleaning, encoding, and feature engineering |
| `dimensionality_reduction.py` | PCA, t-SNE, and UMAP |
| `clustering.py` | K-Means clustering and evaluation |
| `visualisation.py` | Cluster profiling and projection plots |
| `requirements.txt` | Python dependencies |

## How to Run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Place the dataset CSV in the project directory.

3. Run the full pipeline:
   ```
   python run_osmi_pipeline.py
   ```

4. Output figures and cluster profiles will be saved to the `output/` directory.

## Methods

- **Pre-processing**: Missing value handling, gender standardisation (70 → 3 categories), age outlier correction, one-hot encoding, composite feature engineering (stigma score, resource awareness score)
- **Dimensionality Reduction**: PCA (30 components, 70.3% variance retained)
- **Clustering**: K-Means (k=4), validated with silhouette analysis, elbow method, and hierarchical clustering
- **Visualisation**: t-SNE and UMAP projections, cluster profile bar charts, dendrogram

## Results

Four distinct clusters were identified:
- **Healthy Majority** (34.3%) — Low mental health burden, moderate support
- **Supported & Open** (23.1%) — High support, high mental health burden, high treatment-seeking
- **Reluctant & Stigmatised** (22.1%) — High stigma, low openness, highest negative consequences
- **Well-Resourced & Comfortable** (20.5%) — Near-perfect employer support, zero negative consequences

## Course

DLBDSMLUSL01 – Machine Learning – Unsupervised Learning and Feature Engineering

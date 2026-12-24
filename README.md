# Wholesale Customer Segmentation — Clustering, PCA & Streamlit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SU2yniowutvB-OAXiVduc3eMu8vu6qBg?ouid=103164083284769835360)

![Project Title Card](screenshots/01_title_card.png)

## Overview
An end-to-end **unsupervised learning & customer segmentation** project on `Wholesale customers data.csv` (**440 commercial clients × 8 spending/channel features**, zero missing values). Features visual scaling comparisons, outlier diagnostics, Elbow Method selection, `PCA` 2D projection, and a ready-to-run **Streamlit web app (`app.py`)**.

## Pipeline Stages
1. **Stage 1 — Setup & Data Loading:** Loads the 440-record dataset and confirms zero missing values.
2. **Stage 2 — EDA & Skewness Inspection:** Visualizes spending distributions across Fresh, Milk, Grocery, Frozen, Detergents_Paper, and Delicassen.
3. **Stage 3 — Feature Scaling Comparison:** Side-by-side visual evaluation of `StandardScaler`, `MinMaxScaler`, and `RobustScaler`.
4. **Stage 4 — Outlier Handling:** Inspects and compares distributions after outlier treatment.
5. **Stage 5 — Clustering & Elbow Selection:** Uses the Elbow Method to select `k = 2`, fits `KMeans`, and explores `AgglomerativeClustering` and `DBSCAN`.
6. **Stage 6 — Evaluation & PCA Visualization:** Evaluates cluster quality with `silhouette_score` and projects clusters into 2D using `PCA`.
7. **Stage 7 — Deployment Prep (`Streamlit`):** Serializes `kmeans_model.pkl` and `feature_names.pkl` and generates `app.py` for interactive segment prediction.

![PCA Cluster Visualization](screenshots/02_results_visual.png)

## Repository Structure
```
06-customer-clustering-pca/
├── wholesale_customer_segmentation.ipynb   # Cleaned, staged Colab notebook
├── README.md
├── requirements.txt
├── FREELANCE_DESCRIPTION.md
└── screenshots/
    ├── 01_title_card.png
    └── 02_results_visual.png
```

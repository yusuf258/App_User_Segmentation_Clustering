# App User Segmentation | Clustering Analysis

Unsupervised clustering pipeline to segment mobile app users based on behavioral usage patterns, combining K-Means and a Deep Learning Autoencoder.

## Problem Statement
Identify distinct **user segments** from app usage data to enable targeted marketing, personalized experiences, and product optimization — without any predefined labels.

## Dataset
| Attribute | Detail |
|---|---|
| Features | App usage metrics (session count, duration, activity type, etc.) |
| Task | Unsupervised clustering (no target column) |

## Methodology
1. **EDA & Visualization** — Feature distributions, pairplots, correlation heatmap
2. **Preprocessing** — `StandardScaler` normalization
3. **Optimal Cluster Selection** — Elbow method + Silhouette Score analysis
4. **K-Means Clustering** — `n_clusters=4`, segment assignment
5. **Autoencoder (Deep Learning)** — `encoding_dim=3` for compressed feature representation
6. **Cluster Visualization** — PCA/2D projection of clusters
7. **Segment Profiling** — Mean feature values per cluster for business interpretation

## Results
| Model | Clusters | Notes |
|---|---|---|
| **K-Means** | k = 4 | Optimal by Elbow + Silhouette |
| **Autoencoder** | encoding_dim = 3 | Compressed latent representation |

> 4 distinct user segments identified with varying usage intensity and engagement patterns.

## Technologies
`Python` · `scikit-learn` · `TensorFlow/Keras` · `Pandas` · `NumPy` · `Seaborn` · `Matplotlib` · `joblib`

## File Structure
```
03_App_User_Segmentation_Clustering/
├── project_notebook.ipynb   # Main notebook
├── dataset.csv              # Dataset
└── models/                  # Saved model files
```

## How to Run
```bash
cd 03_App_User_Segmentation_Clustering
jupyter notebook project_notebook.ipynb
```

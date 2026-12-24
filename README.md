# Music Genre Classification with Machine Learning

Predict one of ten music genres using track-level audio features, with exploratory PCA and K-means clustering and supervised classification.

## Objective

Electronic, Anime, Jazz, Alternative, Country, Rap, Blues, Rock, Classical, Hip-Hop.

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, JupyterLab, joblib.

## Repository structure

```text
music-genre-classification/
├── README.md
├── music_genre_classification.ipynb
├── train.py
├── requirements.txt
├── .gitignore
├── data/README.md
├── notebooks/original_experiment.ipynb
└── results/
    ├── README.md
    └── original_metrics.csv
```

## Historical experiment results

| Model | Test accuracy | Cross-validation accuracy |
|---|---:|---:|
| Decision tree | 46.77% | 46.685% (5-fold) |
| Logistic regression | 47.85% | 48.4975% (10-fold) |

The original notebook displayed 50,005 raw rows, then used 50,000 complete records and an 80/20 split (10,000 test rows). It reported a silhouette score of 0.4225 for three clusters. Genre-conditioned tempo imputation uses target information unavailable at inference; scaling, PCA, and clustering were fitted before splitting. The original ROC curves may also mismatch class labels and probability columns. The revised script replaces missing tempos using training medians, handles negative durations as missing, fits preprocessing within cross-validation, and keeps PCA/K-means exploratory rather than using cluster labels as predictors. It adds a majority baseline and macro-F1. Original metrics are historical, not independently verified; they may be optimistic.

## Installation and use

Open a terminal in the extracted repository folder, then run:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

See [dataset instructions](data/README.md). The CSV files are not included. Once the dataset is in place:

```bash
python train.py
```

Alternatively, launch `jupyter lab` and open `music_genre_classification.ipynb` from the repository root.

## Outputs and next steps

The output includes trained classifiers, classification reports, confusion matrices, PCA cluster scatter plot, elbow curve and sampled silhouette score. A production evaluation should split by artist or track group when identifiers are available to reduce duplicate-track leakage.

The revised pipeline is a new implementation; its results must be generated using the original data. No production performance or dataset license is claimed. Only load joblib files from trusted sources. The archived notebook is provided for transparency, not as the recommended runnable workflow.

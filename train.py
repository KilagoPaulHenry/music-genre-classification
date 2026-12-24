import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier


def evaluate(name, estimator, X_test, y_test, output):
    pred = estimator.predict(X_test)
    scores = {"model": name, "accuracy": accuracy_score(y_test, pred),
              "balanced_accuracy": balanced_accuracy_score(y_test, pred),
              "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)}
    pd.DataFrame(classification_report(y_test, pred, output_dict=True,
                 zero_division=0)).T.to_csv(output / f"{name}_report.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=45)
    fig.tight_layout()
    fig.savefig(output / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return scores


def preprocessor(numeric, categorical, scale=False):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(steps), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical)
    ])


def validate_columns(df, columns):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

NUMERIC = ["popularity", "acousticness", "danceability", "duration_ms", "energy",
           "instrumentalness", "liveness", "loudness", "speechiness", "tempo", "valence"]
CATEGORICAL = ["key", "mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "music_genre"


def prepare(df):
    validate_columns(df, FEATURES)
    X = df[FEATURES].copy().replace("?", np.nan)
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X.loc[X["duration_ms"] < 0, "duration_ms"] = np.nan
    return X


def run(data, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data)
    validate_columns(df, FEATURES + [TARGET])
    df = df.dropna(subset=[TARGET]).copy()
    X, y = prepare(df), df[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "majority_baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "decision_tree": (DecisionTreeClassifier(random_state=42),
                          {"model__max_depth": [3, 5, 10], "model__min_samples_leaf": [1, 3]}),
        "logistic_regression": (LogisticRegression(max_iter=1500), {"model__C": [0.1, 1, 10]})
    }
    scores = []
    for name, (model, params) in candidates.items():
        pipe = Pipeline([("preprocess", preprocessor(NUMERIC, CATEGORICAL, scale=True)), ("model", model)])
        if params:
            search = GridSearchCV(pipe, params, scoring="f1_macro", cv=cv, n_jobs=1)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
        else:
            pipe.fit(X_train, y_train)
        scores.append(evaluate(name, pipe, X_test, y_test, output))
        if params:
            joblib.dump(pipe, output / f"{name}.joblib")
    # Exploratory clustering on training data only; not a classifier input.
    Z = preprocessor(NUMERIC, CATEGORICAL, scale=True).fit_transform(X_train)
    projected = PCA(n_components=2, whiten=True, random_state=42).fit_transform(Z)
    inertia = []
    for k in range(1, min(10, len(projected)) + 1):
        inertia.append(KMeans(n_clusters=k, n_init=10, random_state=42).fit(projected).inertia_)
    fig, ax = plt.subplots()
    ax.plot(range(1, len(inertia)+1), inertia, marker="o")
    ax.set(xlabel="Clusters", ylabel="Inertia", title="Training-data elbow curve")
    fig.savefig(output / "elbow.png", dpi=150); plt.close(fig)
    labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(projected)
    silhouette = silhouette_score(projected, labels, sample_size=min(5000, len(labels)), random_state=42)
    fig, ax = plt.subplots()
    scatter = ax.scatter(projected[:, 0], projected[:, 1], c=labels, s=5, alpha=.5)
    ax.set(xlabel="PC1", ylabel="PC2", title="Training-data PCA and K-means")
    fig.colorbar(scatter, ax=ax); fig.savefig(output / "pca_clusters.png", dpi=150); plt.close(fig)
    (output / "clustering.json").write_text(json.dumps({"silhouette_sampled": silhouette}, indent=2))
    results = pd.DataFrame(scores)
    results.to_csv(output / "metrics.csv", index=False)
    print(results.to_string(index=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train music genre classifiers")
    parser.add_argument("--data", default="data/musicData.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    run(args.data, args.output)

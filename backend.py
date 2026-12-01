"""
backend.py — Who Said It? The Office NLP Classifier (100% Pure ML & Slide-Aligned)
===================================================================================
Pure backend implementing strictly course-aligned machine learning topics:
  - Bias-Variance Tradeoff: Stratified Train/Test split, Learning Curves
  - KNN & Distance Metrics: Cosine, Euclidean (L2), Manhattan (L1), K-tuning curve
  - Ensemble Methods: Diverse base learners (LR, Calibrated SVM, NB, KNN),
    Random Forest (Bagging + OOB evaluation), Hard vs. Soft Voting,
    3-Fold CV Stacking + XGBoost with Early Stopping, Permutation Importance
  - Unsupervised Learning: TruncatedSVD + K-Means (Elbow & Silhouette)
  - Recommender Systems: Content-based Cosine Similarity Quote Recommender
    (strictly informational — NEVER modifies classification predictions)
  - Evaluation Metrics: Confusion Matrix, Precision, Recall, F1, PR Curves, ROC-AUC

No UI dependencies (no Streamlit, no Plotly).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import warnings
from collections.abc import Callable
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import mode as scipy_mode
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOP_N_CHARACTERS = 8
N_CLUSTERS       = 5
WORD_MAX_FEATS   = 30000
CHAR_MAX_FEATS   = 25000
SVD_COMPONENTS   = 50
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR       = os.path.join(BASE_DIR, "models")


def _import_plotting():
    """Lazy-import plotting libraries only when generating diagnostic figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    return matplotlib, plt, sns

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "tfidf_vectorizer.joblib",
    "label_encoder.joblib",
    "logistic_regression.joblib",
    "linear_svc.joblib",
    "complement_nb.joblib",
    "knn_model.joblib",
    "random_forest.joblib",
    "svd_scaler.joblib",
    "xgboost_model.joblib",
    "kmeans_model.joblib",
    "pca_50.joblib",
    "quote_index.joblib",
    "metrics.json",
)


def artifacts_ready(models_dir: str = MODELS_DIR) -> bool:
    """Return True if all required trained artifacts exist on disk."""
    return all(os.path.exists(os.path.join(models_dir, fname)) for fname in REQUIRED_ARTIFACTS)

BRIANBUIE_URL = "https://raw.githubusercontent.com/brianbuie/the-office/master/the-office.json"

VIBE_LABELS: dict[int, str] = {
    0: "Scranton Bullpen Chatter",
    1: "Conference Room Q&A",
    2: "Hesitation & Doubt",
    3: "High-Energy Exclamation",
    4: "Panic & Denial",
}

PREVIOUS_BASELINE_METRICS: dict[str, float] = {
    "lr_acc": 0.3644,
    "lr_f1": 0.2240,
    "xgb_acc": 0.3511,
    "xgb_f1": 0.2106,
}

_STAGE_BRACKETS_RE = re.compile(r"\[[^\]]*\]")
_STAGE_PARENS_RE   = re.compile(r"\([^\)]*\)")
_WHITESPACE_RE     = re.compile(r"\s+")


# ===========================================================================
# Section 1 — Dual-Source Data Ingestion & Cleaning
# ===========================================================================

def preprocess(text: str) -> str:
    """
    Clean spoken dialogue while preserving stopwords, contractions, pronouns,
    and punctuation cues (! / ?) that carry speaker identity.
    """
    if not isinstance(text, str):
        return ""
    cleaned = _STAGE_BRACKETS_RE.sub(" ", text)
    cleaned = _STAGE_PARENS_RE.sub(" ", cleaned)
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " ")
        .replace("\u2013", " ")
    )
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return ""
    return cleaned


def _norm_key(speaker: str, clean_line: str) -> tuple[str, str]:
    norm_txt = re.sub(r"[^a-z0-9']+", " ", clean_line.lower()).strip()
    return (speaker, norm_txt)


def _fetch_brianbuie_data() -> tuple[pd.DataFrame, dict[tuple[int, int], str]]:
    """Fetch supplementary script lines (including deleted scenes & episode titles)."""
    import requests

    resp = requests.get(BRIANBUIE_URL, timeout=15)
    resp.raise_for_status()
    raw = resp.json()

    rows: list[dict] = []
    ep_titles: dict[tuple[int, int], str] = {}
    for ep in raw:
        season = int(ep.get("season", 0) or 0)
        episode = int(ep.get("episode", 0) or 0)
        title = str(ep.get("title", "") or "").strip()
        if season and episode and title:
            ep_titles[(season, episode)] = title

        for key in ("scenes", "deleted_scenes"):
            for scene in (ep.get(key) or []):
                if not isinstance(scene, list):
                    continue
                for item in scene:
                    if not isinstance(item, dict):
                        continue
                    char = str(item.get("character", "") or "").strip().title()
                    line = str(item.get("line", "") or "").strip()
                    if char and line:
                        rows.append({
                            "season": season,
                            "episode": episode,
                            "title": title,
                            "speaker": char,
                            "line_text": line,
                            "deleted": key == "deleted_scenes",
                            "source": "brianbuie/the-office",
                        })

    return pd.DataFrame(rows), ep_titles


def load_data() -> pd.DataFrame:
    """
    Load all splits of HuggingFace `jxm/the_office_lines` and merge extra unique
    lines + episode titles from `brianbuie/the-office`.
    """
    cols = ["season", "episode", "title", "speaker", "line_text", "deleted", "source"]
    df_hf = pd.DataFrame(columns=cols)
    try:
        from datasets import load_dataset

        dataset = load_dataset("jxm/the_office_lines")
        hf_parts = []
        for split_name in dataset.keys():
            part = dataset[split_name].to_pandas()
            part = part.rename(columns={"character": "speaker", "text": "line_text"}, errors="ignore")
            part["source"] = f"jxm/{split_name}"
            hf_parts.append(part)

        df_hf = pd.concat(hf_parts, ignore_index=True)
        df_hf = df_hf.dropna(subset=["line_text", "speaker"]).copy()
        df_hf["speaker"] = df_hf["speaker"].astype(str).str.strip().str.title()
        df_hf["line_text"] = df_hf["line_text"].astype(str).str.strip()
        df_hf = df_hf[df_hf["line_text"].ne("")].copy()
        if "deleted" not in df_hf.columns:
            df_hf["deleted"] = False
        if "season" not in df_hf.columns:
            df_hf["season"] = 0
        if "episode" not in df_hf.columns:
            df_hf["episode"] = 0
        df_hf["title"] = ""
    except Exception as exc:
        print(f"Warning: could not load HuggingFace jxm/the_office_lines ({exc}). Falling back to brianbuie/the-office.")

    df_extra = pd.DataFrame()
    try:
        df_bb, ep_titles = _fetch_brianbuie_data()
        print(f"Fetched supplementary brianbuie/the-office dataset: {len(df_bb):,} rows across {len(ep_titles)} episodes.")
        if len(df_hf):
            df_hf["title"] = [
                ep_titles.get((int(s or 0), int(e or 0)), "")
                for s, e in zip(df_hf["season"], df_hf["episode"])
            ]
            hf_keys = set(
                _norm_key(spk, preprocess(txt))
                for spk, txt in zip(df_hf["speaker"], df_hf["line_text"])
            )
            bb_keys = [
                _norm_key(spk, preprocess(txt))
                for spk, txt in zip(df_bb["speaker"], df_bb["line_text"])
            ]
            keep_mask = [k[1] != "" and k not in hf_keys for k in bb_keys]
            df_extra = df_bb[keep_mask].copy()
            print(f"Added {len(df_extra):,} unique supplementary lines (incl. deleted scenes).")
        else:
            df_extra = df_bb.copy()
            print(f"Using full brianbuie/the-office fallback ({len(df_extra):,} rows).")
    except Exception as exc:
        if len(df_hf) == 0:
            raise RuntimeError(f"Failed to load both HuggingFace and brianbuie datasets: {exc}") from exc
        print(f"Warning: could not fetch supplementary dataset ({exc}). Proceeding with HuggingFace dataset only.")

    parts = [p[cols] for p in (df_hf, df_extra) if len(p) > 0]
    if not parts:
        raise RuntimeError("No Office script rows were loaded from any dataset source.")
    df = pd.concat(parts, ignore_index=True)
    df["clean_text"] = df["line_text"].apply(preprocess)
    df = df[df["clean_text"].ne("")].copy().reset_index(drop=True)

    print(f"Combined cleaned corpus: {len(df):,} rows, {df['speaker'].nunique()} unique speakers.")
    return df


def eda_class_imbalance(df: pd.DataFrame, save_path: str | None = None) -> pd.Series:
    """Plot top-15 character line counts to inspect class imbalance."""
    _, plt, _ = _import_plotting()
    if save_path is None:
        save_path = os.path.join(BASE_DIR, "eda_line_counts.png")
    line_counts = df["speaker"].value_counts()
    fig, ax = plt.subplots(figsize=(13, 5))
    line_counts.head(15).plot(kind="bar", ax=ax, color="#0F2A44", edgecolor="white")
    ax.set_title("Class Imbalance: Line Counts per Character (Top 15)", fontsize=14)
    ax.set_xlabel("Character")
    ax.set_ylabel("Number of Lines")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return line_counts


def filter_top_characters(df: pd.DataFrame, top_n: int = TOP_N_CHARACTERS) -> pd.DataFrame:
    """Keep top-N speakers and deduplicate identical normalized (speaker, line) rows."""
    top_chars = df["speaker"].value_counts().head(top_n).index.tolist()
    print(f"Modeling {top_n} characters: {top_chars}")
    df_f = df[df["speaker"].isin(top_chars)].copy()
    df_f["_dedup_key"] = [
        _norm_key(spk, txt)[1] + "||" + spk
        for spk, txt in zip(df_f["speaker"], df_f["clean_text"])
    ]
    before = len(df_f)
    df_f = df_f.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"]).reset_index(drop=True)
    print(f"Rows after filtering & deduplication: {len(df_f):,} (deduped from {before:,})")
    print(df_f["speaker"].value_counts().to_string())
    return df_f


# ===========================================================================
# Section 2 — TF-IDF Feature Representation
# ===========================================================================

def build_tfidf(
    df: pd.DataFrame,
    word_max_features: int = WORD_MAX_FEATS,
    char_max_features: int = CHAR_MAX_FEATS,
) -> tuple[FeatureUnion, object, LabelEncoder, np.ndarray]:
    """Fit multi-view word (1-3) + char_wb (3-5) TF-IDF FeatureUnion and LabelEncoder."""
    word_vec = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=word_max_features,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b[\w']+\b|[!?]",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=char_max_features,
        min_df=3,
        sublinear_tf=True,
        dtype=np.float32,
    )
    tfidf = FeatureUnion([
        ("word", word_vec),
        ("char", char_vec),
    ])

    X = tfidf.fit_transform(df["clean_text"])
    le = LabelEncoder()
    y = le.fit_transform(df["speaker"])

    print(f"Multi-view TF-IDF shape: {X.shape}")
    print(f"Classes ({len(le.classes_)}): {list(le.classes_)}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"), compress=3)
    joblib.dump(le,    os.path.join(MODELS_DIR, "label_encoder.joblib"))
    print("Saved: tfidf_vectorizer.joblib, label_encoder.joblib")
    return tfidf, X, le, y


# ===========================================================================
# Section 3 — Unsupervised Learning (SVD + K-Means Clustering)
# ===========================================================================

def reduce_svd(X_word, n_components: int = SVD_COMPONENTS) -> tuple[TruncatedSVD, np.ndarray]:
    """Fit TruncatedSVD (A ≈ U Σ V^T) on word TF-IDF matrix."""
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_svd = svd.fit_transform(X_word)
    print(f"SVD explained variance ({n_components} components): {svd.explained_variance_ratio_.sum():.2%}")
    joblib.dump(svd, os.path.join(MODELS_DIR, "pca_50.joblib"))
    print("Saved: pca_50.joblib (TruncatedSVD)")
    return svd, X_svd


def elbow_and_silhouette(
    X_svd: np.ndarray,
    k_range: range = range(2, 11),
    save_path: str | None = None,
) -> tuple[list[float], list[float]]:
    """Compute Elbow inertia and Silhouette score across k=2..10."""
    _, plt, _ = _import_plotting()
    if save_path is None:
        save_path = os.path.join(BASE_DIR, "clustering_elbow.png")
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_svd)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_svd, labels, sample_size=2500, random_state=42)
        silhouettes.append(sil)
        print(f"k={k:2d}  inertia={km.inertia_:,.0f}  silhouette={sil:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(list(k_range), inertias, "o-", color="#0F2A44", markersize=7)
    axes[0].set_title("Elbow Method (Inertia vs. k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.3)
    axes[1].plot(list(k_range), silhouettes, "s-", color="#B45309", markersize=7)
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(alpha=0.3)
    plt.suptitle("Choosing Optimal k for K-Means (TruncatedSVD-50)", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return inertias, silhouettes


def fit_kmeans(
    X_svd: np.ndarray,
    X_word,
    word_vec: TfidfVectorizer,
    n_clusters: int = N_CLUSTERS,
) -> tuple[KMeans, np.ndarray]:
    """Fit K-Means on SVD coordinates and print top terms per cluster."""
    km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = km_final.fit_predict(X_svd)

    feature_names = word_vec.get_feature_names_out()
    print(f"Top 8 terms per cluster (k={n_clusters}):\n")
    for c in range(n_clusters):
        mask = (cluster_labels == c)
        cluster_mean = np.asarray(X_word[mask].mean(axis=0)).ravel()
        top_idx = cluster_mean.argsort()[-8:][::-1]
        terms = [feature_names[i] for i in top_idx]
        print(f"  Cluster {c} ({mask.sum():5d} lines): {terms}")

    joblib.dump(km_final, os.path.join(MODELS_DIR, "kmeans_model.joblib"))
    print("\nSaved: kmeans_model.joblib")
    return km_final, cluster_labels


def save_cluster_plot(
    X_svd: np.ndarray,
    cluster_labels: np.ndarray,
    vibe_labels: dict[int, str] = VIBE_LABELS,
    save_path: str | None = None,
) -> None:
    """Save 2D SVD scatter plot of dialogue vibe clusters."""
    _, plt, _ = _import_plotting()
    if save_path is None:
        save_path = os.path.join(BASE_DIR, "clusters_pca_static.png")
    X_2d = X_svd[:, :2]
    vibes = np.array([vibe_labels.get(c, f"Cluster {c}") for c in cluster_labels])

    sample_idx = np.random.default_rng(42).choice(len(X_2d), size=min(2500, len(X_2d)), replace=False)
    X_s, v_s = X_2d[sample_idx], vibes[sample_idx]

    palette = ["#0F766E", "#B45309", "#6D28D9", "#0F2A44", "#B91C1C"]
    colors_map = {v: c for v, c in zip(np.unique(v_s), palette)}
    fig, ax = plt.subplots(figsize=(10, 6))
    for vibe in np.unique(v_s):
        mask = (v_s == vibe)
        ax.scatter(
            X_s[mask, 0], X_s[mask, 1],
            label=vibe, alpha=0.5, s=15, color=colors_map.get(vibe, "gray"),
        )
    ax.set_title(f"K-Means Vibe Clusters (k={len(np.unique(cluster_labels))}) — SVD 2D Projection")
    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")
    ax.legend(title="Vibe", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f"Saved: {save_path}")


# ===========================================================================
# Section 4 — KNN Tuning, Ensemble Training, Stacking & Interpretability
# ===========================================================================

def split_data(X, X_svd: np.ndarray, y: np.ndarray, texts: pd.Series, test_size: float = 0.15) -> tuple:
    """Stratified train/test split keeping aligned sparse TF-IDF, dense SVD, and texts."""
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=test_size, random_state=42, stratify=y)
    print(f"Train samples: {len(idx_tr):,} | Test samples: {len(idx_te):,}")
    return (
        X[idx_tr], X[idx_te],
        X_svd[idx_tr], X_svd[idx_te],
        y[idx_tr], y[idx_te],
        texts.iloc[idx_tr].reset_index(drop=True),
        texts.iloc[idx_te].reset_index(drop=True),
    )


def _knn_predict_proba_batched(
    model: KNeighborsClassifier,
    X,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict KNN probabilities in bounded slices to avoid multi-GB distance matrices."""
    chunks = []
    n_rows = X.shape[0]
    for start in range(0, n_rows, batch_size):
        chunks.append(model.predict_proba(X[start:start + batch_size]).astype(np.float32))
    return np.vstack(chunks)


def run_knn_distance_study(
    X_tr,
    X_svd_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    save_path: str | None = None,
    n_jobs: int = -1,
) -> dict:
    """
    Evaluate KNN across k ∈ [1, 5, 11, 25, 51, 101] and Distance Metrics
    (Euclidean L2, Manhattan L1 on scaled SVD-50, plus Cosine on TF-IDF)
    using a stratified validation holdout from training data.
    """
    matplotlib, plt, _ = _import_plotting()
    if save_path is None:
        save_path = os.path.join(BASE_DIR, "knn_tuning.png")
    idx = np.arange(len(y_tr))
    tr_sub, val_sub = train_test_split(idx, test_size=2500, random_state=42, stratify=y_tr)
    # Cap training reference for fast Euclidean/Manhattan sweep on dense SVD
    if len(tr_sub) > 12000:
        rng = np.random.default_rng(42)
        tr_sub_fast = rng.choice(tr_sub, size=12000, replace=False)
    else:
        tr_sub_fast = tr_sub

    k_values = [1, 5, 11, 25, 51, 101]
    results: dict[str, list[float]] = {
        "k": k_values,
        "Cosine (TF-IDF)": [],
        "Euclidean L2 (Scaled SVD)": [],
        "Manhattan L1 (Scaled SVD)": [],
    }

    for k in k_values:
        # Cosine on sparse TF-IDF (batched to keep RAM bounded)
        m_cos = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance", n_jobs=n_jobs)
        m_cos.fit(X_tr[tr_sub], y_tr[tr_sub])
        cos_preds = _knn_predict_proba_batched(m_cos, X_tr[val_sub]).argmax(axis=1)
        results["Cosine (TF-IDF)"].append(round(float(accuracy_score(y_tr[val_sub], cos_preds)), 4))

        # Euclidean L2 on scaled SVD-50
        m_l2 = KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="distance", n_jobs=n_jobs)
        m_l2.fit(X_svd_tr_scaled[tr_sub_fast], y_tr[tr_sub_fast])
        results["Euclidean L2 (Scaled SVD)"].append(round(float(accuracy_score(y_tr[val_sub], m_l2.predict(X_svd_tr_scaled[val_sub]))), 4))

        # Manhattan L1 on scaled SVD-50
        m_l1 = KNeighborsClassifier(n_neighbors=k, metric="manhattan", weights="distance", n_jobs=n_jobs)
        m_l1.fit(X_svd_tr_scaled[tr_sub_fast], y_tr[tr_sub_fast])
        results["Manhattan L1 (Scaled SVD)"].append(round(float(accuracy_score(y_tr[val_sub], m_l1.predict(X_svd_tr_scaled[val_sub]))), 4))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(k_values, results["Cosine (TF-IDF)"], "o-", lw=2.3, color="#0F2A44", label="Cosine Distance (TF-IDF)")
    ax.plot(k_values, results["Euclidean L2 (Scaled SVD)"], "s--", lw=2, color="#0F766E", label="Euclidean L2 (Scaled SVD-50)")
    ax.plot(k_values, results["Manhattan L1 (Scaled SVD)"], "^:", lw=2, color="#B45309", label="Manhattan L1 (Scaled SVD-50)")
    ax.set_xscale("log")
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("KNN Tuning: Influence of K (Overfit vs. Underfit) & Distance Metrics", fontsize=13)
    ax.set_xlabel("Number of Neighbors (K)")
    ax.set_ylabel("Validation Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return results


def train_slide_models(
    X_train,
    X_svd_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    n_jobs: int = -1,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple:
    """
    Train all slide-aligned models:
      1. Logistic Regression (High-Bias Linear Baseline)
      2. Calibrated SVM (LinearSVC + Calibration)
      3. Complement Naive Bayes
      4. KNN Classifier (k=25, Cosine distance)
      5. Random Forest (Bagging + Out-of-Bag evaluation on scaled SVD-50)
      6. Stacked XGBoost (3-Fold CV OOF stacking + Early Stopping)
    """
    def _log(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb is not None:
            progress_cb(msg)

    scaler = StandardScaler()
    X_svd_tr_scaled = scaler.fit_transform(X_svd_train)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "svd_scaler.joblib"))
    print("Saved: svd_scaler.joblib", flush=True)

    # 3-fold stratified out-of-fold probabilities (prevents stacking overfitting)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_lr  = np.zeros((len(y_train), n_classes), dtype=np.float32)
    oof_svc = np.zeros((len(y_train), n_classes), dtype=np.float32)
    oof_cnb = np.zeros((len(y_train), n_classes), dtype=np.float32)
    oof_knn = np.zeros((len(y_train), n_classes), dtype=np.float32)

    _log("Generating 3-fold out-of-fold probabilities for Stacking (LR, SVM, NB, KNN)...")
    for fold, (tr_i, va_i) in enumerate(skf.split(X_train, y_train), start=1):
        f_lr  = LogisticRegression(C=1.5, max_iter=1000, solver="lbfgs", random_state=42).fit(X_train[tr_i], y_train[tr_i])
        f_svc = CalibratedClassifierCV(LinearSVC(C=0.35, random_state=42), cv=3).fit(X_train[tr_i], y_train[tr_i])
        f_cnb = ComplementNB(alpha=0.4).fit(X_train[tr_i], y_train[tr_i])
        f_knn = KNeighborsClassifier(n_neighbors=25, metric="cosine", weights="distance", n_jobs=n_jobs).fit(X_train[tr_i], y_train[tr_i])
        oof_lr[va_i]  = f_lr.predict_proba(X_train[va_i])
        oof_svc[va_i] = f_svc.predict_proba(X_train[va_i])
        oof_cnb[va_i] = f_cnb.predict_proba(X_train[va_i])
        oof_knn[va_i] = _knn_predict_proba_batched(f_knn, X_train[va_i])
        _log(f"  OOF fold {fold}/3 complete")
        del f_lr, f_svc, f_cnb, f_knn
        gc.collect()

    _log("Fitting final base models on full training split...")
    lr_model  = LogisticRegression(C=1.5, max_iter=1000, solver="lbfgs", random_state=42).fit(X_train, y_train)
    svc_model = CalibratedClassifierCV(LinearSVC(C=0.35, random_state=42), cv=3).fit(X_train, y_train)
    cnb_model = ComplementNB(alpha=0.4).fit(X_train, y_train)
    knn_model = KNeighborsClassifier(n_neighbors=25, metric="cosine", weights="distance", n_jobs=n_jobs).fit(X_train, y_train)

    _log("Fitting Random Forest (Bagging + Out-of-Bag score) on scaled SVD-50...")
    rf_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=5,
        oob_score=True,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        random_state=42,
    ).fit(X_svd_tr_scaled, y_train)
    _log(f"Random Forest Out-of-Bag (OOB) Accuracy: {rf_model.oob_score_:.4f}")

    # Stacking Meta-Learner: XGBoost with Early Stopping
    meta_tr = np.hstack([oof_lr, oof_svc, oof_cnb, oof_knn])
    m_idx = np.arange(len(y_train))
    m_tr_i, m_val_i = train_test_split(m_idx, test_size=0.10, random_state=42, stratify=y_train)
    sw_tr = compute_sample_weight("balanced", y_train[m_tr_i]) ** 0.30

    xgb_meta = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=25,
        eval_metric="mlogloss",
        random_state=42,
        tree_method="hist",
        n_jobs=n_jobs,
        verbosity=0,
    )
    xgb_meta.fit(
        meta_tr[m_tr_i], y_train[m_tr_i],
        sample_weight=sw_tr,
        eval_set=[(meta_tr[m_val_i], y_train[m_val_i])],
        verbose=False,
    )
    best_iter = int(getattr(xgb_meta, "best_iteration", xgb_meta.n_estimators))
    _log(f"Stacked XGBoost Early Stopping best_iteration: {best_iter} trees")
    del oof_lr, oof_svc, oof_cnb, oof_knn, meta_tr, sw_tr
    gc.collect()

    joblib.dump(lr_model,  os.path.join(MODELS_DIR, "logistic_regression.joblib"), compress=3)
    joblib.dump(svc_model, os.path.join(MODELS_DIR, "linear_svc.joblib"), compress=3)
    joblib.dump(cnb_model, os.path.join(MODELS_DIR, "complement_nb.joblib"), compress=3)
    joblib.dump(knn_model, os.path.join(MODELS_DIR, "knn_model.joblib"), compress=3)
    joblib.dump(rf_model,  os.path.join(MODELS_DIR, "random_forest.joblib"), compress=3)
    joblib.dump(xgb_meta,  os.path.join(MODELS_DIR, "xgboost_model.joblib"), compress=3)
    _log("Saved all 6 supervised model artifacts to models/")

    return scaler, X_svd_tr_scaled, lr_model, svc_model, cnb_model, knn_model, rf_model, xgb_meta, best_iter


def compute_learning_curve(
    X_train,
    y_train,
    save_path: str | None = None,
    n_jobs: int = -1,
) -> None:
    """Plot and save the Learning Curve (Bias-Variance Tradeoff)."""
    _, plt, _ = _import_plotting()
    if save_path is None:
        save_path = os.path.join(BASE_DIR, "learning_curve.png")
    train_sizes, train_scores, val_scores = learning_curve(
        LogisticRegression(C=1.5, max_iter=600, solver="lbfgs", random_state=42),
        X_train, y_train,
        train_sizes=np.linspace(0.15, 1.0, 6),
        cv=3, scoring="f1_macro", n_jobs=n_jobs,
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean,   val_std   = val_scores.mean(axis=1),   val_scores.std(axis=1)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, "o-", color="#0F2A44", label="Train F1-macro")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#0F2A44")
    plt.plot(train_sizes, val_mean,   "s-", color="#D97706", label="Validation F1-macro")
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#D97706")
    plt.title("Learning Curve — Bias-Variance Tradeoff (Logistic Regression)", fontsize=13)
    plt.xlabel("Training Set Size")
    plt.ylabel("F1-macro Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f"Saved: {save_path}")


# ===========================================================================
# Section 5 — Content-Based Cosine Recommender (Separate from Classification!)
# ===========================================================================

def build_recommender_index(df_filtered: pd.DataFrame) -> dict:
    """
    Build a Content-Based Quote Recommender using TF-IDF + Cosine Similarity
    over unique lines (>= 3 words). Used strictly to recommend similar show
    quotes — NEVER overrides or alters ML speaker classification.
    """
    mask = df_filtered["clean_text"].str.split().str.len().fillna(0).to_numpy() >= 3
    idx_df = df_filtered[mask].reset_index(drop=True)

    ret_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        dtype=np.float32,
        token_pattern=r"(?u)\b[\w']+\b",
    )
    matrix = ret_vec.fit_transform(idx_df["clean_text"])

    quote_index = {
        "vectorizer": ret_vec,
        "matrix": matrix,
        "speaker": idx_df["speaker"].tolist(),
        "season": [int(x or 0) for x in idx_df["season"].tolist()],
        "episode": [int(x or 0) for x in idx_df["episode"].tolist()],
        "title": idx_df["title"].fillna("").tolist(),
        "line_text": idx_df["line_text"].tolist(),
    }
    joblib.dump(quote_index, os.path.join(MODELS_DIR, "quote_index.joblib"), compress=3)
    print(f"Saved: quote_index.joblib ({len(idx_df):,} lines for Cosine Recommender)")
    return quote_index


# ===========================================================================
# Section 6 — Evaluation Metrics, PR/ROC Curves & Permutation Importance
# ===========================================================================

def evaluate_models(
    scaler: StandardScaler,
    lr_model: LogisticRegression,
    svc_model: CalibratedClassifierCV,
    cnb_model: ComplementNB,
    knn_model: KNeighborsClassifier,
    rf_model: RandomForestClassifier,
    xgb_meta: xgb.XGBClassifier,
    best_iter: int,
    knn_study: dict,
    X_test,
    X_svd_test: np.ndarray,
    y_test: np.ndarray,
    texts_test: pd.Series,
    le: LabelEncoder,
    dataset_stats: dict,
    generate_plots: bool = True,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Evaluate all models on held-out test set, save plots, and export models/metrics.json."""
    y_score_lr  = lr_model.predict_proba(X_test)
    y_score_svc = svc_model.predict_proba(X_test)
    y_score_cnb = cnb_model.predict_proba(X_test)
    y_score_knn = _knn_predict_proba_batched(knn_model, X_test)
    y_score_rf  = rf_model.predict_proba(scaler.transform(X_svd_test))

    y_score_soft = 0.35 * y_score_lr + 0.30 * y_score_svc + 0.25 * y_score_cnb + 0.10 * y_score_knn

    meta_te = np.hstack([y_score_lr, y_score_svc, y_score_cnb, y_score_knn])
    y_score_xgb = xgb_meta.predict_proba(meta_te)

    y_pred_lr   = y_score_lr.argmax(axis=1)
    y_pred_svc  = y_score_svc.argmax(axis=1)
    y_pred_cnb  = y_score_cnb.argmax(axis=1)
    y_pred_knn  = y_score_knn.argmax(axis=1)
    y_pred_rf   = y_score_rf.argmax(axis=1)
    y_pred_soft = y_score_soft.argmax(axis=1)
    y_pred_xgb  = y_score_xgb.argmax(axis=1)

    # Hard Voting across the 5 diverse base learners
    votes = np.vstack([y_pred_lr, y_pred_svc, y_pred_cnb, y_pred_knn, y_pred_rf])
    y_pred_hard = scipy_mode(votes, axis=0, keepdims=False).mode

    print("=" * 55)
    print("STACKED XGBOOST (Early Stopping + 3-Fold CV OOF)")
    print("=" * 55)
    print(classification_report(y_test, y_pred_xgb, target_names=le.classes_))

    y_test_bin = label_binarize(y_test, classes=list(range(len(le.classes_))))

    if generate_plots:
        _, plt, sns = _import_plotting()
        # 1. Confusion Matrices
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, preds, title in zip(
            axes,
            [y_pred_lr, y_pred_xgb],
            ["Logistic Regression (Linear Baseline)", "Stacked XGBoost (Early Stopping)"],
        ):
            cm = confusion_matrix(y_test, preds)
            sns.heatmap(
                cm, annot=True, fmt="d", ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues",
            )
            ax.set_title(title, fontsize=12)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.tick_params(axis="x", rotation=45)
        plt.suptitle("Confusion Matrices — Held-Out Test Split (100% Pure ML)", fontsize=13)
        plt.tight_layout()
        cm_path = os.path.join(BASE_DIR, "confusion_matrices.png")
        plt.savefig(cm_path, dpi=110)
        plt.close(fig)
        print(f"Saved: {cm_path}")

        # 2. ROC Curves
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        colors = plt.cm.tab10.colors
        for ax, scores, title in zip(
            axes,
            [y_score_lr, y_score_xgb],
            ["Logistic Regression", "Stacked XGBoost"],
        ):
            for i, class_name in enumerate(le.classes_):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], scores[:, i])
                roc_auc_val = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=colors[i], lw=2, label=f"{class_name} (AUC={roc_auc_val:.2f})")
            ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random (0.50)")
            ax.set_title(f"ROC Curves — {title}", fontsize=12)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(alpha=0.3)
        plt.tight_layout()
        roc_path = os.path.join(BASE_DIR, "roc_curves.png")
        plt.savefig(roc_path, dpi=110)
        plt.close(fig)
        print(f"Saved: {roc_path}")

        # 3. Precision-Recall Curves (10_Evaluation_Metrics slides)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, scores, title in zip(
            axes,
            [y_score_lr, y_score_xgb],
            ["Logistic Regression", "Stacked XGBoost"],
        ):
            for i, class_name in enumerate(le.classes_):
                prec, rec, _ = precision_recall_curve(y_test_bin[:, i], scores[:, i])
                ap = average_precision_score(y_test_bin[:, i], scores[:, i])
                ax.plot(rec, prec, color=colors[i], lw=2, label=f"{class_name} (AP={ap:.2f})")
            ax.set_title(f"Precision–Recall Curves — {title}", fontsize=12)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(alpha=0.3)
        plt.tight_layout()
        pr_path = os.path.join(BASE_DIR, "pr_curves.png")
        plt.savefig(pr_path, dpi=110)
        plt.close(fig)
        print(f"Saved: {pr_path}")

    # 4. Permutation Feature Importance on Stacked XGBoost (DHBW_Ensemble Methods Slide 42)
    perm = permutation_importance(
        xgb_meta, meta_te, y_test,
        n_repeats=5 if generate_plots else 3,
        random_state=42,
        scoring="f1_macro",
        n_jobs=n_jobs,
    )
    n_c = len(le.classes_)
    group_names = ["Logistic Regression", "Calibrated SVM", "Complement Naive Bayes", "KNN (Cosine)"]
    perm_summary = {}
    for g_idx, g_name in enumerate(group_names):
        sl = slice(g_idx * n_c, (g_idx + 1) * n_c)
        perm_summary[g_name] = round(float(perm.importances_mean[sl].sum()), 4)

    if generate_plots:
        sorted_perm = sorted(perm_summary.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh([k for k, _ in sorted_perm], [v for _, v in sorted_perm], color=["#B45309", "#0F766E", "#1D4ED8", "#0F2A44"])
        ax.set_title("Permutation Feature Importance — Stacked XGBoost Base Learners", fontsize=12)
        ax.set_xlabel("Mean Macro-F1 Drop When Base Model Probabilities Are Shuffled")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        perm_path = os.path.join(BASE_DIR, "permutation_importance.png")
        plt.savefig(perm_path, dpi=110)
        plt.close(fig)
        print(f"Saved: {perm_path}")

    # Summary Table across ALL models
    long_mask = texts_test.str.split().str.len().fillna(0).to_numpy() >= 6
    prob_entries = [
        ("Logistic Regression", y_pred_lr, y_score_lr),
        ("Calibrated SVM (LinearSVC)", y_pred_svc, y_score_svc),
        ("Complement Naive Bayes", y_pred_cnb, y_score_cnb),
        ("KNN (k=25, Cosine)", y_pred_knn, y_score_knn),
        ("Random Forest (SVD-50)", y_pred_rf, y_score_rf),
        ("Soft Voting Ensemble", y_pred_soft, y_score_soft),
        ("Stacked XGBoost (Early Stop)", y_pred_xgb, y_score_xgb),
    ]

    rows = []
    metrics_models = {}
    for name, preds, probs in prob_entries:
        acc = float(accuracy_score(y_test, preds))
        f1m = float(f1_score(y_test, preds, average="macro"))
        auc_v = float(roc_auc_score(y_test_bin, probs, multi_class="ovr", average="macro"))
        acc_l = float(accuracy_score(y_test[long_mask], preds[long_mask]))
        f1_l = float(f1_score(y_test[long_mask], preds[long_mask], average="macro"))
        rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1 Macro": round(f1m, 4),
            "ROC-AUC": round(auc_v, 4),
            "Acc (>=6 words)": round(acc_l, 4),
            "F1 (>=6 words)": round(f1_l, 4),
        })
        metrics_models[name] = {
            "accuracy": round(acc, 4),
            "f1_macro": round(f1m, 4),
            "roc_auc": round(auc_v, 4),
            "long_accuracy": round(acc_l, 4),
            "long_f1_macro": round(f1_l, 4),
        }

    # Add Hard Voting row (no calibrated probability matrix)
    hv_acc = float(accuracy_score(y_test, y_pred_hard))
    hv_f1 = float(f1_score(y_test, y_pred_hard, average="macro"))
    hv_acc_l = float(accuracy_score(y_test[long_mask], y_pred_hard[long_mask]))
    hv_f1_l = float(f1_score(y_test[long_mask], y_pred_hard[long_mask], average="macro"))
    rows.append({
        "Model": "Hard Voting Ensemble",
        "Accuracy": round(hv_acc, 4),
        "F1 Macro": round(hv_f1, 4),
        "ROC-AUC": None,
        "Acc (>=6 words)": round(hv_acc_l, 4),
        "F1 (>=6 words)": round(hv_f1_l, 4),
    })
    metrics_models["Hard Voting Ensemble"] = {
        "accuracy": round(hv_acc, 4),
        "f1_macro": round(hv_f1, 4),
        "roc_auc": None,
        "long_accuracy": round(hv_acc_l, 4),
        "long_f1_macro": round(hv_f1_l, 4),
    }

    comparison = pd.DataFrame(rows).set_index("Model")
    print("\nModel Comparison (100% Pure ML):")
    print(comparison.to_string())

    per_char_rep = classification_report(y_test, y_pred_xgb, target_names=le.classes_, output_dict=True)
    per_char_metrics = {
        c: {
            "precision": round(float(per_char_rep[c]["precision"]), 4),
            "recall": round(float(per_char_rep[c]["recall"]), 4),
            "f1": round(float(per_char_rep[c]["f1-score"]), 4),
            "support": int(per_char_rep[c]["support"]),
        }
        for c in le.classes_
    }

    metrics_payload = {
        "baseline": PREVIOUS_BASELINE_METRICS,
        "models": metrics_models,
        "per_character_metrics": per_char_metrics,
        "per_character_f1": {c: per_char_metrics[c]["f1"] for c in le.classes_},
        "rf_oob_accuracy": round(float(rf_model.oob_score_), 4),
        "xgb_best_iteration": best_iter,
        "knn_study": knn_study,
        "permutation_importance": perm_summary,
        "dataset": dataset_stats,
        "top_characters": list(le.classes_),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)
    print("Saved: models/metrics.json")

    return comparison


# ===========================================================================
# Section 7 — Pure ML Inference & Content-Based Quote Recommender API
# ===========================================================================

class Artifacts:
    """Container for all trained ML artifacts and optional Quote Recommender index."""

    def __init__(
        self,
        tfidf,
        le: LabelEncoder,
        lr: LogisticRegression,
        xgb_model: xgb.XGBClassifier,
        km: KMeans,
        pca,
        vibe_labels: dict[int, str],
        linear_svc=None,
        complement_nb=None,
        knn_model=None,
        rf_model=None,
        svd_scaler=None,
        quote_index: dict | None = None,
        metrics: dict | None = None,
    ):
        self.tfidf         = tfidf
        self.le            = le
        self.lr            = lr
        self.xgb_model     = xgb_model
        self.km            = km
        self.pca           = pca
        self.vibe_labels   = vibe_labels
        self.linear_svc    = linear_svc
        self.complement_nb = complement_nb
        self.knn_model     = knn_model
        self.rf_model      = rf_model
        self.svd_scaler    = svd_scaler
        self.quote_index   = quote_index
        self.metrics       = metrics or {}
        self.classes_      = list(le.classes_)


def load_artifacts(models_dir: str = MODELS_DIR) -> Artifacts:
    """Load all saved ML artifacts from disk."""
    def _load(name: str):
        path = os.path.join(models_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Artifact not found: {path}\n"
                "Run `python backend.py` first to train and save all models."
            )
        return joblib.load(path)

    def _load_opt(name: str):
        path = os.path.join(models_dir, name)
        return joblib.load(path) if os.path.exists(path) else None

    metrics = {}
    metrics_path = os.path.join(models_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as fh:
            metrics = json.load(fh)

    return Artifacts(
        tfidf         = _load("tfidf_vectorizer.joblib"),
        le            = _load("label_encoder.joblib"),
        lr            = _load("logistic_regression.joblib"),
        xgb_model     = _load("xgboost_model.joblib"),
        km            = _load("kmeans_model.joblib"),
        pca           = _load_opt("pca_50.joblib"),
        vibe_labels   = VIBE_LABELS,
        linear_svc    = _load_opt("linear_svc.joblib"),
        complement_nb = _load_opt("complement_nb.joblib"),
        knn_model     = _load_opt("knn_model.joblib"),
        rf_model      = _load_opt("random_forest.joblib"),
        svd_scaler    = _load_opt("svd_scaler.joblib"),
        quote_index   = _load_opt("quote_index.joblib"),
        metrics       = metrics,
    )


def recommend_similar_quotes(clean_text: str, quote_index: dict | None, top_k: int = 3) -> list[dict]:
    """
    Content-Based Recommender (Cosine Similarity on TF-IDF):
    Finds the top-K most similar lines from The Office for user exploration.
    Strictly informational — never used to classify or override predictions.
    """
    if not quote_index or not clean_text:
        return []
    q_vec = quote_index["vectorizer"].transform([clean_text])
    if q_vec.nnz == 0:
        return []
    sims = (quote_index["matrix"] @ q_vec.T).toarray().ravel()
    top_indices = sims.argsort()[-top_k:][::-1]
    recs = []
    for idx in top_indices:
        sim_val = float(sims[idx])
        if sim_val <= 0.05:
            continue
        recs.append({
            "similarity": round(sim_val, 4),
            "speaker": quote_index["speaker"][idx],
            "season": quote_index["season"][idx],
            "episode": quote_index["episode"][idx],
            "title": quote_index["title"][idx],
            "line_text": quote_index["line_text"][idx],
        })
    return recs


def predict(text: str, artifacts: Artifacts) -> dict:
    """
    Classify a single quote using 100% Pure Trained ML models (no lookup overrides).
    Also returns Content-Based Cosine Similarity quote recommendations separately.
    """
    clean = preprocess(text)
    if not clean:
        return {
            "clean_text": clean,
            "lr_probs": {},
            "svc_probs": {},
            "cnb_probs": {},
            "knn_probs": {},
            "rf_probs": {},
            "soft_voting_probs": {},
            "xgb_probs": {},
            "lr_prediction": None,
            "svc_prediction": None,
            "cnb_prediction": None,
            "knn_prediction": None,
            "rf_prediction": None,
            "hard_voting_prediction": None,
            "soft_voting_prediction": None,
            "xgb_prediction": None,
            "primary_prediction": None,
            "primary_confidence": 0.0,
            "cluster_id": None,
            "vibe": None,
            "similar_quotes": [],
            "error": "Input reduced to empty after cleaning.",
        }

    vec = artifacts.tfidf.transform([clean])
    chars = artifacts.classes_
    n_classes = len(chars)

    lr_p  = artifacts.lr.predict_proba(vec)[0]
    svc_p = artifacts.linear_svc.predict_proba(vec)[0] if artifacts.linear_svc is not None else lr_p
    cnb_p = artifacts.complement_nb.predict_proba(vec)[0] if artifacts.complement_nb is not None else lr_p
    knn_p = artifacts.knn_model.predict_proba(vec)[0] if artifacts.knn_model is not None else lr_p

    # SVD-50 representation (used for K-Means Vibe + Random Forest)
    vec_svd = None
    if artifacts.pca is not None:
        try:
            if hasattr(artifacts.tfidf, "transformer_list"):
                word_vec = dict(artifacts.tfidf.transformer_list)["word"].transform([clean])
                vec_svd = artifacts.pca.transform(word_vec)
            else:
                vec_svd = artifacts.pca.transform(vec.toarray().astype(np.float64))
        except Exception:
            vec_svd = None

    if artifacts.rf_model is not None and artifacts.svd_scaler is not None and vec_svd is not None:
        rf_p = artifacts.rf_model.predict_proba(artifacts.svd_scaler.transform(vec_svd))[0]
    else:
        rf_p = lr_p

    soft_p = 0.35 * lr_p + 0.30 * svc_p + 0.25 * cnb_p + 0.10 * knn_p
    soft_p = soft_p / soft_p.sum()

    # Stacked XGBoost Meta-Learner (4 * n_classes OOF base probability features)
    expected_xgb_feats = getattr(artifacts.xgb_model, "n_features_in_", None)
    if expected_xgb_feats == (4 * n_classes):
        meta_vec = np.hstack([lr_p, svc_p, cnb_p, knn_p]).reshape(1, -1)
        xgb_p = artifacts.xgb_model.predict_proba(meta_vec)[0]
    else:
        xgb_p = soft_p

    lr_idx  = int(np.argmax(lr_p))
    svc_idx = int(np.argmax(svc_p))
    cnb_idx = int(np.argmax(cnb_p))
    knn_idx = int(np.argmax(knn_p))
    rf_idx  = int(np.argmax(rf_p))
    soft_idx = int(np.argmax(soft_p))
    xgb_idx  = int(np.argmax(xgb_p))

    hard_idx = int(scipy_mode([lr_idx, svc_idx, cnb_idx, knn_idx, rf_idx], keepdims=False).mode)

    cluster_id, vibe = None, None
    if vec_svd is not None and np.isfinite(vec_svd).all():
        try:
            cluster_id = int(artifacts.km.predict(vec_svd)[0])
            vibe = artifacts.vibe_labels.get(cluster_id, f"Cluster {cluster_id}")
        except Exception:
            pass

    similar_quotes = recommend_similar_quotes(clean, artifacts.quote_index, top_k=3)

    return {
        "clean_text": clean,
        "lr_probs": dict(zip(chars, lr_p.tolist())),
        "svc_probs": dict(zip(chars, svc_p.tolist())),
        "cnb_probs": dict(zip(chars, cnb_p.tolist())),
        "knn_probs": dict(zip(chars, knn_p.tolist())),
        "rf_probs": dict(zip(chars, rf_p.tolist())),
        "soft_voting_probs": dict(zip(chars, soft_p.tolist())),
        "xgb_probs": dict(zip(chars, xgb_p.tolist())),
        "lr_prediction": chars[lr_idx],
        "svc_prediction": chars[svc_idx],
        "cnb_prediction": chars[cnb_idx],
        "knn_prediction": chars[knn_idx],
        "rf_prediction": chars[rf_idx],
        "hard_voting_prediction": chars[hard_idx],
        "soft_voting_prediction": chars[soft_idx],
        "xgb_prediction": chars[xgb_idx],
        "primary_prediction": chars[xgb_idx],
        "primary_confidence": float(xgb_p[xgb_idx]),
        "cluster_id": cluster_id,
        "vibe": vibe,
        "similar_quotes": similar_quotes,
    }


def predict_script(lines: list[str], artifacts: Artifacts, mode: str = "xgb") -> dict:
    """
    Classify each non-empty line in a multi-line script using 100% Pure Trained ML.
    Modes: 'xgb' (Stacked XGBoost), 'soft_voting', 'lr', 'knn'.
    """
    raw_lines = [ln.strip() for ln in lines if ln.strip()]
    rows = []
    for idx, ln in enumerate(raw_lines, start=1):
        res = predict(ln, artifacts)
        if "error" in res:
            rows.append({
                "line_no": idx,
                "text": ln,
                "speaker": None,
                "confidence": 0.0,
                "vibe": "Empty",
                "error": res["error"],
            })
            continue

        if mode == "lr":
            spk = res["lr_prediction"]
            conf = float((res["lr_probs"] or {}).get(spk, 0.0))
        elif mode == "soft_voting":
            spk = res["soft_voting_prediction"]
            conf = float((res["soft_voting_probs"] or {}).get(spk, 0.0))
        elif mode == "knn":
            spk = res["knn_prediction"]
            conf = float((res["knn_probs"] or {}).get(spk, 0.0))
        else:
            spk = res["xgb_prediction"]
            conf = float((res["xgb_probs"] or {}).get(spk, 0.0))

        rows.append({
            "line_no": idx,
            "text": ln,
            "speaker": spk,
            "confidence": conf,
            "vibe": res.get("vibe") or "Unassigned",
            "error": None,
        })

    return {"lines": rows}


# ===========================================================================
# Main — run the full slide-aligned pure-ML pipeline end-to-end
# ===========================================================================

def main(
    generate_plots: bool = True,
    n_jobs: int = -1,
    progress_cb: Callable[[str], None] | None = None,
) -> None:
    def _report(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb is not None:
            progress_cb(msg)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Dual-source ingest & EDA (Class Imbalance)
    _report("Loading The Office script datasets (HuggingFace + GitHub backup)...")
    df = load_data()
    total_raw = len(df)
    if generate_plots:
        eda_class_imbalance(df)
    df_filtered = filter_top_characters(df, TOP_N_CHARACTERS)
    del df
    gc.collect()

    # 2. Multi-view TF-IDF vectorization
    _report(f"Building multi-view TF-IDF features across {len(df_filtered):,} unique Top-8 lines...")
    tfidf, X, le, y = build_tfidf(df_filtered, WORD_MAX_FEATS, CHAR_MAX_FEATS)
    word_vec = dict(tfidf.transformer_list)["word"]
    X_word = word_vec.transform(df_filtered["clean_text"])

    # 3. Unsupervised Learning (TruncatedSVD + K-Means Elbow & Silhouette)
    _report("Fitting TruncatedSVD-50 and K-Means vibe clustering (k=5)...")
    svd_model, X_svd = reduce_svd(X_word, SVD_COMPONENTS)
    if generate_plots:
        elbow_and_silhouette(X_svd)
    km_final, cluster_labels = fit_kmeans(X_svd, X_word, word_vec, N_CLUSTERS)
    if generate_plots:
        save_cluster_plot(X_svd, cluster_labels)
    del svd_model, km_final, cluster_labels, X_word, word_vec
    gc.collect()

    # 4. Content-Based Cosine Recommender index (strictly separate from classification)
    _report("Building Content-Based Cosine Quote Recommender index...")
    build_recommender_index(df_filtered)

    # 5. Stratified 85/15 split
    X_tr, X_te, X_svd_tr, X_svd_te, y_tr, y_te, texts_tr, texts_te = split_data(
        X, X_svd, y, df_filtered["clean_text"], test_size=0.15
    )
    total_modeled = len(df_filtered)
    del X, X_svd, tfidf, df_filtered, texts_tr
    gc.collect()

    # 6. Train all slide-aligned models & run KNN tuning study
    _report("Training base models (LR, Calibrated SVM, Complement NB, KNN, Random Forest) & Stacked XGBoost...")
    scaler, X_svd_tr_scaled, lr_m, svc_m, cnb_m, knn_m, rf_m, xgb_meta, best_iter = train_slide_models(
        X_tr, X_svd_tr, y_tr, len(le.classes_), n_jobs=n_jobs, progress_cb=progress_cb
    )
    if generate_plots:
        knn_study = run_knn_distance_study(X_tr, X_svd_tr_scaled, y_tr, n_jobs=n_jobs)
        compute_learning_curve(X_tr, y_tr, n_jobs=n_jobs)
    else:
        knn_study = {}
    del X_tr, X_svd_tr, X_svd_tr_scaled
    gc.collect()

    # 7. Evaluate & export all plots + metrics.json
    _report("Evaluating models on held-out test set and exporting metrics.json...")
    dataset_stats = {
        "total_raw_lines": int(total_raw),
        "modeled_unique_lines": int(total_modeled),
        "train_lines": int(len(y_tr)),
        "test_lines": int(len(y_te)),
        "sources": [
            "HuggingFace jxm/the_office_lines (train+val+test)",
            "GitHub brianbuie/the-office (incl. deleted scenes)",
        ],
    }
    evaluate_models(
        scaler, lr_m, svc_m, cnb_m, knn_m, rf_m, xgb_meta, best_iter, knn_study,
        X_te, X_svd_te, y_te, texts_te, le, dataset_stats,
        generate_plots=generate_plots, n_jobs=n_jobs,
    )

    _report("All 100% pure-ML slide-aligned artifacts saved to models/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Dunder Mifflin pure-ML NLP models.")
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating matplotlib diagnostic PNGs (faster, lower memory).",
    )
    parser.add_argument(
        "--single-thread",
        action="store_true",
        help="Run with n_jobs=1 to minimize peak memory on constrained hosts.",
    )
    cli_args = parser.parse_args()
    main(generate_plots=not cli_args.no_plots, n_jobs=1 if cli_args.single_thread else -1)

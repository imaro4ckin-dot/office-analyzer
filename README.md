# Who Said It? — The Office NLP Classifier (Dunder Mifflin Documentary Studio)

**Live Demo:** [https://thats-what-she-said.streamlit.app/](https://thats-what-she-said.streamlit.app/)

A **100% pure trained Machine Learning** NLP application that predicts which character from *The Office (US)* said any given line of dialogue across the **Top-8 Scranton speakers** (`Michael`, `Dwight`, `Jim`, `Pam`, `Andy`, `Kevin`, `Angela`, `Oscar`), clusters dialogue into conversational vibes using **SVD + K-Means**, recommends similar real show quotes via **Content-Based Cosine Similarity**, and presents everything inside a custom *Dunder Mifflin* Streamlit web studio.

> **Pure ML Guarantee:** Every character prediction comes strictly from trained ML models (`Logistic Regression`, `Calibrated SVM`, `Complement Naive Bayes`, `KNN`, `Random Forest`, `Hard/Soft Voting`, and `Stacked XGBoost`). The Cosine Similarity Quote Recommender is strictly informational and **never** overrides or leaks into classification.

---

## Key Features & Course Alignment

### Interactive Web Studio (`app.py`)
- **📹 Confessional Analyzer:** Sticky-note quick-try bulletin board, Talking-Head viewfinder verdict card with custom inline SVG portraits, 4-column model & vibe breakdown, interactive Probability Studio (Bar, Radar, Single-Model), word-level TF-IDF explainability, and a separate Content-Based Cosine Quote Recommender.
- **🏆 The Dundies Quiz:** Interactive trivia game where you earn **Schrute Bucks** and unlock Dundie Awards while competing live against **Stacked XGBoost** and **Soft Voting**.
- **📠 Inter-Office Fax (Script Analyzer):** Paste multi-line scenes and classify every line independently with your choice of pure-ML engine (`Stacked XGBoost`, `Soft Voting Ensemble`, `Logistic Regression`, or `KNN`) plus a speaker-share chart.
- **🧬 Character DNA & Course Lab:** Live benchmark scorecard, course slide alignment matrix, signature vs. anti-signature character phrase explorer, head-to-head vocabulary tug-of-war, and all 9 evaluation & diagnostic charts.

### Course Concept Mapping
| Course Topic | Implementation in Project |
|---|---|
| **Bias–Variance Tradeoff** | Stratified `85/15` train/test split (`31,973` / `5,643`), high-bias linear baseline (Logistic Regression) vs. high-variance learners (KNN / Random Forest), and learning curves (`learning_curve.png`) |
| **KNN & Distance Metrics** | `KNeighborsClassifier` (`k=25`, Cosine), `StandardScaler` on SVD-50, and K-tuning sweep (`k = 1..101`) comparing Cosine, Euclidean L2, and Manhattan L1 distances (`knn_tuning.png`) |
| **Ensemble Methods** | Diverse base models (LR, Calibrated SVM, Complement NB, KNN, Random Forest w/ Out-of-Bag evaluation), **Hard vs. Soft Voting**, **XGBoost with Early Stopping** (`213` trees), **3-fold CV OOF Stacking**, and **Permutation Feature Importance** (`permutation_importance.png`) |
| **Unsupervised Clustering** | `TruncatedSVD(50)` + `KMeans(k=5)` dialogue vibes with Elbow & Silhouette analysis (`clustering_elbow.png`, `clusters_pca_static.png`) |
| **Recommender Systems** | `TruncatedSVD` (`A ≈ U Σ V^T`) latent features + **Content-Based Quote Recommender** using **Cosine Similarity** (`cos(θ)`) |
| **Evaluation Metrics** | Class Imbalance EDA (`eda_line_counts.png`), Confusion Matrices (`confusion_matrices.png`), Precision/Recall/Macro-F1, Precision–Recall Curves (`pr_curves.png`), and Multi-Class ROC-AUC (`roc_curves.png`) |

---

## Project Structure

```text
office-nlp-classifier/
├── app.py                        # Streamlit Dunder Mifflin Documentary Studio UI
├── backend.py                    # Pure-ML training pipeline, evaluation & inference API
├── ui_data.py                    # SVG character portraits, quiz bank, explainability helpers
├── requirements.txt              # Python dependencies for backend & UI
├── .streamlit/
│   └── config.toml               # Warm Scranton paper-and-ink Streamlit theme
├── models/                       # Trained model artifacts & benchmark metrics
│   ├── tfidf_vectorizer.joblib   # Multi-view Word (1-3) + CharWB (3-5) TF-IDF FeatureUnion
│   ├── label_encoder.joblib      # Top-8 speaker LabelEncoder
│   ├── pca_50.joblib             # 50-component TruncatedSVD transformer
│   ├── svd_scaler.joblib         # StandardScaler for dense SVD-50 features
│   ├── kmeans_model.joblib       # K-Means (k=5) dialogue vibe clustering model
│   ├── logistic_regression.joblib
│   ├── linear_svc.joblib         # Calibrated LinearSVC (3-fold calibration)
│   ├── complement_nb.joblib
│   ├── knn_model.joblib          # KNeighborsClassifier (k=25, cosine)
│   ├── random_forest.joblib      # Random Forest on SVD-50 (with OOB score)
│   ├── xgboost_model.joblib      # 3-fold OOF Stacked XGBoost (Early Stopping)
│   ├── quote_index.joblib        # Cosine Similarity index for Content-Based Recommender
│   └── metrics.json              # Held-out test metrics, OOB score, KNN & permutation results
└── *.png                         # 9 generated diagnostic & evaluation plots
```

---

## Installation & Setup

### Prerequisites
- Python `3.9+`
- `pip` and `venv`

### Step-by-Step Setup

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone <your-repo-url>
   cd office-nlp-classifier
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   > **Apple Silicon note:** If `xgboost` fails to install from a wheel, run `pip install xgboost --no-binary xgboost`.

---

## Usage Examples

### 1. Train & Evaluate All Models (Generates `models/` & `.png` Diagnostics)
```bash
python3 backend.py
```
This downloads and merges both datasets (`63,968` raw lines → `37,616` deduplicated Top-8 lines), fits TF-IDF + SVD-50 + K-Means, trains all supervised base learners and Stacked XGBoost, runs the KNN distance study & Permutation Feature Importance, and saves all artifacts to `models/` plus 9 diagnostic PNGs to the project root.

### 2. Launch the Interactive Streamlit Web App
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser, or try the hosted deployment directly at [https://thats-what-she-said.streamlit.app/](https://thats-what-she-said.streamlit.app/).

### 3. Use the Python Inference API Directly
```python
from backend import load_artifacts, predict, predict_script

arts = load_artifacts()

# Single-quote prediction (100% Pure ML)
result = predict("Mose and I are harvesting beets and training at the farm.", arts)
print("Stacked XGBoost:", result["xgb_prediction"], f"({result['primary_confidence']:.1%})")
print("Soft Voting:",     result["soft_voting_prediction"])
print("Hard Voting:",     result["hard_voting_prediction"])
print("Logistic Reg:",    result["lr_prediction"])
print("KNN (Cosine):",    result["knn_prediction"])
print("Dialogue Vibe:",   result["vibe"])
print("Recommended Quotes:", result["similar_quotes"])

# Multi-line script prediction
script_out = predict_script(
    [
        "Identity theft is not a joke, Jim!",
        "Actually, the surplus has to be spent today.",
    ],
    arts,
    mode="xgb",
)
print(script_out["lines"])
```

---

## Model Performance & Interpreting Results

Evaluated on **5,643** held-out deduplicated test lines across all 8 characters (`models/metrics.json`):

| Model | Overall Acc | Macro F1 | ROC-AUC | Acc (≥6 words) | F1 (≥6 words) |
|---|---:|---:|---:|---:|---:|
| **Stacked XGBoost (Early Stop: 213 trees)** | **41.70%** | **0.3241** | **0.7358** | **48.71%** | **0.3837** |
| **Hard Voting Ensemble** | 40.85% | 0.2896 | — | 48.00% | 0.3456 |
| **Soft Voting Ensemble** | 40.79% | 0.2888 | 0.7185 | 48.08% | 0.3426 |
| **Calibrated SVM (`LinearSVC`)** | 40.60% | 0.2755 | 0.7125 | 47.00% | 0.3261 |
| **Logistic Regression** | 40.51% | 0.2842 | 0.7188 | 47.27% | 0.3313 |
| **Complement Naive Bayes** | 40.35% | 0.3191 | 0.7165 | 47.76% | 0.3763 |
| **KNN (`k=25`, Cosine)** | 36.19% | 0.2494 | 0.6441 | 41.92% | 0.2991 |
| **Random Forest (SVD-50)** | 28.87% *(OOB: 29.02%)* | 0.1909 | 0.5952 | 34.77% | 0.2167 |

*(Previous 7-character baseline before upgrades: **36.44%** Acc / **0.2240** Macro F1 for Logistic Regression, and **35.11%** Acc / **0.2106** Macro F1 for XGBoost.)*

### Why Is Accuracy ~42% Overall (~49% on ≥6-Word Quotes) Instead of 80%+?

1. **8-Class Baselines vs. Binary Coin Flips:**
   A 50% baseline only applies to binary (2-class) classification. With **8 speakers**, random guessing is **12.5%** ($1/8$), and always guessing the majority class (`Michael`) is **29.4%**. **Stacked XGBoost** achieves **41.7%** overall (**3.3× random**) and **48.7%** on ≥6-word quotes (**nearly 4× random**).
2. **High Irreducible Error in Sitcom Dialogue (*Bias–Variance Tradeoff*):**
   $$\text{Total Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Error (Noise)}$$
   Roughly **25%** of TV lines are 1–3 generic words (*"Yeah."*, *"Okay."*, *"What?"*, *"Thanks."*). Because there is no speaker-identifying signal in an isolated *"Yeah."*, even a human fan cannot tell who said it out of context. Proof: filtering to quotes with **≥6 words** (where style and vocabulary emerge) raises accuracy from **41.7% → 48.7%** and Macro-F1 from **0.324 → 0.384**.
3. **Class Imbalance & Strong Ranking Ability (*Evaluation Metrics*):**
   Accuracy alone understates performance on imbalanced data (`Michael` has `11,055` unique lines vs. `Oscar`'s `1,466` — a **7.5:1 ratio**). Our **0.7358 Macro ROC-AUC** demonstrates strong separation across all 8 speakers, and **Macro-F1 improved +54%** over the original XGBoost baseline (`0.2106 → 0.3241`, `0.3837` on ≥6-word quotes).
4. **Ensembling & Stacking Validated Empirically (*Ensemble Methods*):**
   Consistent with ensemble theory, **Voting** (`40.8%–40.9%`) outperformed every single base learner (`28.9%–40.6%`), and **3-fold CV Stacked XGBoost** (`41.7%` Acc / `0.324` Macro-F1 / `0.736` ROC-AUC) outperformed both Voting and every individual model without overfitting.

---

## Diagnostic Visualizations

| Confusion Matrices | Multi-Class ROC Curves |
|---|---|
| ![Confusion Matrices](confusion_matrices.png) | ![ROC Curves](roc_curves.png) |

| Precision–Recall Curves | Permutation Feature Importance |
|---|---|
| ![Precision Recall Curves](pr_curves.png) | ![Permutation Importance](permutation_importance.png) |

| KNN Tuning & Distance Metrics | Learning Curve (Bias–Variance) |
|---|---|
| ![KNN Tuning](knn_tuning.png) | ![Learning Curve](learning_curve.png) |

---

## Datasets & Limitations

- **Primary Corpus:** [`jxm/the_office_lines`](https://huggingface.co/datasets/jxm/the_office_lines) on HuggingFace (`train` + `val` + `test` splits).
- **Supplementary Corpus:** [`brianbuie/the-office`](https://github.com/brianbuie/the-office) (`the-office.json` across 186 episodes, adding unique dialogue lines, episode titles, and deleted scenes).
- **Modeled Cast (Top 8):** `Michael` (`11,055`), `Dwight` (`7,216`), `Jim` (`6,041`), `Pam` (`4,725`), `Andy` (`3,938`), `Kevin` (`1,608`), `Angela` (`1,567`), `Oscar` (`1,466`).
- **Known Limitations:** Predictions rely solely on isolated single-line text without multi-turn conversation history, audio tone, or scene stage context.

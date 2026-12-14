# VayuDrishti — India Air Quality Machine Learning Intelligence Dashboard

**12 machine-learning operations implemented on India’s daily air-quality data**

VayuDrishti is a lightweight, **Vercel-only** interactive machine-learning analytics dashboard built with **React + TypeScript + Vite + Plotly.js** and lightweight **Vercel Node.js Serverless API routes** (`/api/summary`, `/api/metrics`, `/api/models`, `/api/predict`). No external Render, Railway, or Python backend server is required in production.

---

## Dataset Used (`city_day.csv`)

- **Dataset:** India Air Quality Dataset — Daily City-Level Data (`city_day.csv`, CPCB India 2015–2020)
- **Kaggle Link:** https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
- **Scale:** `29,531` raw daily records (`24,850` clean labeled records after removing rows missing `Date`, `AQI`, or `AQI_Bucket`) across **26 Indian cities** (`2015-01-01` to `2020-07-01`).
- **Columns:** `City`, `Date`, `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`, `AQI`, `AQI_Bucket`.

### Why the Full Hourly Dataset Was Replaced
The full hourly station dataset (`station_hour.csv` ~209 MB, `city_hour.csv` ~62 MB, and SQLite caches) exceeds lightweight Vercel Hobby serverless/bundle limits and adds heavy runtime memory overhead. Replacing it with `city_day.csv` (~2.5 MB) and precomputing all 12 scikit-learn/NumPy ML models offline into compact JSON files under `public/results/` (~2.5 MB total) keeps the repository fast, self-contained, and deployable from a single GitHub repo to one Vercel URL.

**Important:** All model metrics, confusion matrices, ROC curves, PCA scree plots, K-Means clusters, and Decision Tree parameters were genuinely trained and generated offline from `city_day.csv` via `scripts/generate_vercel_results.py` — no fake or hardcoded metrics are used.

---

## How All 12 Assignments Are Represented

| Assignment | Operation | Target & Implementation on `city_day.csv` |
|---|---|---|
| **1A** | Simple Linear Regression | Predicts `AQI` or `PM2.5` from a selected pollutant (`PM2.5`, `PM10`, `NO2`, `CO`, `SO2`, `O3`), showing scatter plot, regression line, slope/intercept, R², RMSE, MAE, and city/date prediction. |
| **1B** | Polynomial Regression | Compares polynomial degrees 2, 3, and 4 with fitted curves, Train/Test R² & MSE comparison, and overfitting analysis. |
| **2A** | Logistic Regression (No PCA) | Classifies `AQI_Bucket` (6 NAQI classes, `AQI` excluded to prevent leakage) with Accuracy, Precision, Recall, F1, Balanced Accuracy, Macro ROC-AUC, and Confusion Matrix. |
| **2B** | Logistic Regression (With PCA) | Applies train-only `StandardScaler` + `PCA`, showing explained variance scree plot, 2D PC1/PC2 scatter, component sweep, and comparison vs 2A. |
| **3A** | KNN Without Standard Scaling | Sweeps odd `K = 1..19` across Euclidean, Manhattan, Minkowski (`p=3`), and Chebyshev distances on raw pollutant scale. |
| **3B** | KNN With Standard Scaling | Applies train-only `StandardScaler` and compares before-vs-after scaling accuracy, best K, best metric, and confusion matrix. |
| **4A** | K-Means From Scratch | Manual pure-NumPy implementation (no `sklearn.cluster.KMeans`), displaying initial centroids, L2 convergence history, final centroids, cluster sizes, city distribution, and pollution profile. |
| **4B** | K-Means With Elbow Method | Computes WCSS for `K = 1..10`, detects optimal elbow `K`, Silhouette score, cluster scatter, and Adjusted Rand Index comparison vs 4A. |
| **5A** | SVM Classification | Compares `linear`, `poly`, `rbf`, and `sigmoid` kernels across `C` and `gamma`, reporting Accuracy, Weighted Precision/Recall/F1, training time, generalization gap, and confusion matrix. |
| **5B** | Support Vector Regression | Evaluates `linear`, `poly`, and `rbf` SVR across `C` and `gamma`, showing R², RMSE, MAE, Actual-vs-Predicted, and Residual plots. |
| **6A** | Gaussian Naive Bayes | Evaluates `GaussianNB` against a `DummyClassifier(strategy="most_frequent")` majority-class baseline across all metrics and confusion matrix. |
| **6B** | Decision Tree Classification | Studies Gini vs Entropy, `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha` pruning, 5-fold CV, `GridSearchCV`, feature importance, and interactive rule tree visualization. |

---

## Project Structure

```text
MiniProject/
├── frontend/                  # React + TypeScript + Vite + Plotly.js dashboard
├── api/                       # Lightweight Vercel Node.js serverless routes
│   ├── summary.js             # GET /api/summary
│   ├── metrics.js             # GET /api/metrics
│   ├── models.js              # GET /api/models
│   └── predict.js             # POST /api/predict (live inference from exported weights)
├── public/results/            # Precomputed JSON metrics generated from city_day.csv
├── scripts/
│   └── generate_vercel_results.py
├── package.json
├── vercel.json
├── .gitignore
└── README.md
```

---

## Local Setup, Build & Vercel Deployment

### 1. Install Dependencies
```bash
cd frontend
npm install
```

### 2. Run Locally
```bash
npm run dev
```
Open **http://localhost:5173** in your browser. (If you want to regenerate `public/results/*.json` from `data/city_day.csv`, run `python scripts/generate_vercel_results.py`.)

### 3. Build Locally
```bash
npm run build
```
Production static output is generated in `frontend/dist/`.

### 4. Deploy to Vercel (One Repo → One Public URL)
1. Push this repository to GitHub (`.gitignore` excludes `node_modules/`, `.venv/`, `*.db`, `station_hour.csv`, `city_hour.csv`, and `dist/`).
2. Import the GitHub repository in **Vercel** (Hobby or Pro plan).
3. Vercel automatically reads [vercel.json](vercel.json):
   - **Install Command:** `cd frontend && npm install`
   - **Build Command:** `cd frontend && npm run build`
   - **Output Directory:** `frontend/dist`
   - **API Routes:** Automatically deployed from `/api/*.js` at the same domain (`https://my-project.vercel.app/api/predict`, etc.).
4. Click **Deploy**. No Render backend, Python runtime, or external database is needed.

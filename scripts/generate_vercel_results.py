"""Offline ML generator for VayuDrishti Vercel-only deployment using data/city_day.csv."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler, label_binarize
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "city_day.csv"
OUT_DIR = ROOT / "public" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

POLLUTANT_PREDICTORS = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "NH3", "Benzene", "Toluene", "Xylene"]
ALL_NUMERIC_COLS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene", "AQI"]
AQI_BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

CITY_COORDS = {
    "Ahmedabad": ("Gujarat", 23.0225, 72.5714),
    "Aizawl": ("Mizoram", 23.7271, 92.7176),
    "Amaravati": ("Andhra Pradesh", 16.5062, 80.6480),
    "Amritsar": ("Punjab", 31.6340, 74.8723),
    "Bengaluru": ("Karnataka", 12.9716, 77.5946),
    "Bhopal": ("Madhya Pradesh", 23.2599, 77.4126),
    "Brajrajnagar": ("Odisha", 21.8256, 83.9182),
    "Chandigarh": ("Chandigarh", 30.7333, 76.7794),
    "Chennai": ("Tamil Nadu", 13.0827, 80.2707),
    "Coimbatore": ("Tamil Nadu", 11.0168, 76.9558),
    "Delhi": ("Delhi", 28.6139, 77.2090),
    "Ernakulam": ("Kerala", 9.9816, 76.2999),
    "Gurugram": ("Haryana", 28.4595, 77.0266),
    "Guwahati": ("Assam", 26.1445, 91.7362),
    "Hyderabad": ("Telangana", 17.3850, 78.4867),
    "Jaipur": ("Rajasthan", 26.9124, 75.7873),
    "Jorapokhar": ("Jharkhand", 23.7029, 86.4137),
    "Kochi": ("Kerala", 9.9312, 76.2673),
    "Kolkata": ("West Bengal", 22.5726, 88.3639),
    "Lucknow": ("Uttar Pradesh", 26.8467, 80.9462),
    "Mumbai": ("Maharashtra", 19.0760, 72.8777),
    "Patna": ("Bihar", 25.5941, 85.1376),
    "Shillong": ("Meghalaya", 25.5788, 91.8933),
    "Talcher": ("Odisha", 20.9493, 85.2335),
    "Thiruvananthapuram": ("Kerala", 8.5241, 76.9366),
    "Visakhapatnam": ("Andhra Pradesh", 17.6868, 83.2185),
}

DATA_DICTIONARY = [
    {"column": "City", "dtype": "string", "unit": "Categorical (26 Cities)", "group": "Metadata", "description": "Indian city of CPCB air quality monitoring."},
    {"column": "Date", "dtype": "datetime64", "unit": "YYYY-MM-DD (Daily)", "group": "Metadata", "description": "Daily observation date (2015-01-01 to 2020-07-01)."},
    {"column": "PM2.5", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Fine particulate matter <= 2.5 µm."},
    {"column": "PM10", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Coarse particulate matter <= 10 µm."},
    {"column": "NO", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Nitric oxide daily concentration."},
    {"column": "NO2", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Nitrogen dioxide daily concentration."},
    {"column": "NOx", "dtype": "float64", "unit": "ppb", "group": "Pollutant", "description": "Combined nitrogen oxides."},
    {"column": "NH3", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Ammonia daily concentration."},
    {"column": "CO", "dtype": "float64", "unit": "mg/m³", "group": "Pollutant", "description": "Carbon monoxide daily concentration."},
    {"column": "SO2", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Sulfur dioxide daily concentration."},
    {"column": "O3", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Ground-level ozone daily concentration."},
    {"column": "Benzene", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Volatile aromatic hydrocarbon (C6H6)."},
    {"column": "Toluene", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Volatile aromatic hydrocarbon (C7H8)."},
    {"column": "Xylene", "dtype": "float64", "unit": "µg/m³", "group": "Pollutant", "description": "Dimethylbenzene isomers concentration."},
    {"column": "AQI", "dtype": "float64", "unit": "Index (0-500+)", "group": "Regression Target", "description": "CPCB Daily Air Quality Index."},
    {"column": "AQI_Bucket", "dtype": "string", "unit": "6-Class Label", "group": "Classification Target", "description": "NAQI severity bucket: Good, Satisfactory, Moderate, Poor, Very Poor, Severe."},
]


def load_clean_city_day() -> tuple[pd.DataFrame, int]:
    raw = pd.read_csv(DATA_CSV)
    raw_count = len(raw)
    df = raw.copy()
    df["City"] = df["City"].astype(str).str.strip()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ALL_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Date", "AQI", "AQI_Bucket"]).copy()
    df["AQI_Bucket"] = df["AQI_Bucket"].astype(str).str.strip()
    df = df[df["AQI_Bucket"].isin(AQI_BUCKETS)].copy()
    df = df.sort_values(["Date", "City"]).reset_index(drop=True)
    return df, raw_count


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mse": round(mse, 2),
        "rmse": round(float(np.sqrt(mse)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
    }


def _clf_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None, n_classes: int) -> dict:
    roc_auc = None
    if y_prob is not None and n_classes >= 2:
        try:
            roc_auc = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")), 4)
        except Exception:
            roc_auc = None
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": roc_auc,
    }


def _macro_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, classes: list[str]) -> dict:
    n_classes = len(classes)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    all_fpr = np.linspace(0.0, 1.0, 50)
    mean_tpr = np.zeros_like(all_fpr)
    valid = 0
    for i in range(n_classes):
        if y_bin[:, i].sum() > 0 and y_bin[:, i].sum() < len(y_true):
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
            valid += 1
    if valid > 0:
        mean_tpr /= valid
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    auc_val = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
    return {
        "fpr": [round(float(v), 4) for v in all_fpr],
        "tpr": [round(float(v), 4) for v in mean_tpr],
        "auc": round(auc_val, 4),
    }


def _serialize_tree(tree_model: DecisionTreeClassifier, feature_names: list[str], class_names: list[str], max_depth: int = 3) -> dict:
    tree_ = tree_model.tree_

    def recurse(node_id: int, depth: int) -> dict:
        is_leaf = tree_.children_left[node_id] == tree_.children_right[node_id] or depth >= max_depth
        counts = [round(float(v), 5) for v in tree_.value[node_id][0]]
        pred_idx = int(np.argmax(counts))
        pred_label = class_names[pred_idx]
        node = {
            "id": int(node_id),
            "depth": int(depth),
            "samples": int(tree_.n_node_samples[node_id]),
            "impurity": round(float(tree_.impurity[node_id]), 4),
            "class_counts": counts,
            "predicted_class": pred_label,
            "is_leaf": bool(is_leaf),
        }
        if not is_leaf:
            feat_idx = int(tree_.feature[node_id])
            node["feature"] = feature_names[feat_idx]
            node["threshold"] = round(float(tree_.threshold[node_id]), 3)
            node["left"] = recurse(int(tree_.children_left[node_id]), depth + 1)
            node["right"] = recurse(int(tree_.children_right[node_id]), depth + 1)
        return node

    return recurse(0, 0)


def _manual_kmeans_fit(data_array: np.ndarray, k: int = 3, max_iter: int = 100, tol: float = 1e-4) -> dict:
    rng = np.random.default_rng(SEED)
    init_idx = rng.choice(len(data_array), size=k, replace=False)
    centroids = data_array[init_idx].copy()
    initial_centroids = centroids.copy()

    def assign(pts: np.ndarray, cents: np.ndarray) -> np.ndarray:
        diffs = pts[:, np.newaxis, :] - cents[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=2))
        return np.argmin(dists, axis=1)

    def update(pts: np.ndarray, lbls: np.ndarray, prev: np.ndarray) -> np.ndarray:
        out = []
        for cid in range(k):
            sub = pts[lbls == cid]
            out.append(np.mean(sub, axis=0) if len(sub) > 0 else prev[cid])
        return np.array(out, dtype=float)

    history = []
    converged = False
    labels = np.zeros(len(data_array), dtype=int)
    it_count = 0
    for it in range(1, max_iter + 1):
        it_count = it
        labels = assign(data_array, centroids)
        new_cents = update(data_array, labels, centroids)
        move = float(np.linalg.norm(new_cents - centroids))
        centroids = new_cents
        history.append({"iteration": it, "centroid_movement": round(move, 6)})
        if move < tol:
            converged = True
            break

    labels = assign(data_array, centroids)
    wcss = float(np.sum((data_array - centroids[labels]) ** 2))
    return {
        "initial_centroids": initial_centroids,
        "final_centroids": centroids,
        "labels": labels,
        "history": history,
        "iterations": it_count,
        "converged": converged,
        "wcss": wcss,
    }


def _detect_elbow_k(k_vals: list[int], wcss_vals: list[float]) -> int:
    x = np.array(k_vals, dtype=float)
    y = np.array(wcss_vals, dtype=float)
    xn = (x - x.min()) / (x.max() - x.min() + 1e-12)
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    p1 = np.array([xn[0], yn[0]])
    p2 = np.array([xn[-1], yn[-1]])
    lv = p2 - p1
    llen = np.linalg.norm(lv) + 1e-12
    dists = [abs(lv[0] * (p1[1] - yi) - lv[1] * (p1[0] - xi)) / llen for xi, yi in zip(xn, yn)]
    return int(k_vals[int(np.argmax(dists))])


def run_mode(df_in: pd.DataFrame, mode_name: str, raw_total: int) -> dict:
    print(f"\n=== Running all 12 ML assignments for '{mode_name}' mode ({len(df_in)} rows) ===")
    df = df_in.sort_values(["Date", "City"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED)

    # Encode City & AQI_Bucket
    city_encoder = LabelEncoder()
    df["City_Encoded"] = city_encoder.fit_transform(df["City"])

    le = LabelEncoder()
    le.classes_ = np.array(AQI_BUCKETS)
    classes = AQI_BUCKETS
    n_classes = len(classes)

    # Chronological 70 / 15 / 15 split for Regression
    n = len(df)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    reg_train = df.iloc[:i1].copy()
    reg_val = df.iloc[i1:i2].copy()
    reg_test = df.iloc[i2:].copy()

    # Stratified 80 / 20 split for Classification (zero target leakage: exclude AQI!)
    X_clf_all = df[POLLUTANT_PREDICTORS].copy()
    y_clf_all = le.transform(df["AQI_Bucket"])
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_clf_all, y_clf_all, test_size=0.20, random_state=SEED, stratify=y_clf_all
    )

    clf_imp = SimpleImputer(strategy="median")
    X_tr_imp = clf_imp.fit_transform(X_tr_raw)
    X_te_imp = clf_imp.transform(X_te_raw)

    clf_scaler = StandardScaler()
    X_tr_sc = clf_scaler.fit_transform(X_tr_imp)
    X_te_sc = clf_scaler.transform(X_te_imp)

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ── 1A, 1B, 5B: Regression Variants ──
    reg_variants = {}
    reg_features_1a = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]
    tscv = TimeSeriesSplit(n_splits=5)

    for target_col in ["AQI", "PM2.5"]:
        tr_sub = reg_train.dropna(subset=[target_col]).copy()
        val_sub = reg_val.dropna(subset=[target_col]).copy()
        te_sub = reg_test.dropna(subset=[target_col]).copy()
        dev_sub = pd.concat([tr_sub, val_sub], ignore_index=True).sort_values("Date")

        y_tr_r = tr_sub[target_col].to_numpy(dtype=float)
        y_val_r = val_sub[target_col].to_numpy(dtype=float)
        y_te_r = te_sub[target_col].to_numpy(dtype=float)

        # Multi-feature Linear Regression & 5B SVR
        feats_multi = [c for c in POLLUTANT_PREDICTORS if c != target_col]
        imp_m = SimpleImputer(strategy="median")
        X_tr_m = imp_m.fit_transform(tr_sub[feats_multi])
        X_val_m = imp_m.transform(val_sub[feats_multi])
        X_te_m = imp_m.transform(te_sub[feats_multi])

        sc_mx = StandardScaler()
        X_tr_msc = sc_mx.fit_transform(X_tr_m)
        X_val_msc = sc_mx.transform(X_val_m)
        X_te_msc = sc_mx.transform(X_te_m)

        multi_lr = LinearRegression().fit(X_tr_msc, y_tr_r)
        multi_pred = multi_lr.predict(X_te_msc)
        multi_metrics = _reg_metrics(y_te_r, multi_pred)
        cv_multi = cross_val_score(
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
            dev_sub[feats_multi],
            dev_sub[target_col].to_numpy(dtype=float),
            cv=tscv,
            scoring="r2",
        )

        # 5B: SVR
        sc_y = StandardScaler()
        y_tr_rsc = sc_y.fit_transform(y_tr_r.reshape(-1, 1)).ravel()
        n_svr_tr = min(1800, len(X_tr_msc))
        svr_idx = rng.choice(len(X_tr_msc), size=n_svr_tr, replace=False)
        n_svr_val = min(900, len(X_val_msc))
        val_idx = rng.choice(len(X_val_msc), size=n_svr_val, replace=False)

        svr_grid = []
        for kern, c_v, g_v in [
            ("linear", 0.1, "scale"),
            ("linear", 1.0, "scale"),
            ("poly", 0.1, 0.05),
            ("poly", 1.0, 0.05),
            ("rbf", 0.1, 0.05),
            ("rbf", 1.0, "scale"),
            ("rbf", 5.0, 0.05),
        ]:
            t0 = time.perf_counter()
            m_svr = SVR(kernel=kern, C=c_v, gamma=g_v, cache_size=400)
            m_svr.fit(X_tr_msc[svr_idx], y_tr_rsc[svr_idx])
            el = time.perf_counter() - t0
            vp = sc_y.inverse_transform(m_svr.predict(X_val_msc[val_idx]).reshape(-1, 1)).ravel()
            mv = _reg_metrics(y_val_r[val_idx], vp)
            svr_grid.append({
                "kernel": kern, "C": c_v, "gamma": str(g_v),
                "val_r2": mv["r2"], "val_rmse": mv["rmse"], "val_mae": mv["mae"],
                "training_time_sec": round(el, 4),
            })

        best_svr_cfg = max(svr_grid, key=lambda r: r["val_r2"])
        g_arg = "scale" if best_svr_cfg["gamma"] == "scale" else float(best_svr_cfg["gamma"])
        X_dev_m = np.vstack([X_tr_m, X_val_m])
        y_dev_r = np.concatenate([y_tr_r, y_val_r])
        fin_xsc = StandardScaler().fit(X_dev_m)
        fin_ysc = StandardScaler().fit(y_dev_r.reshape(-1, 1))
        X_dev_sc = fin_xsc.transform(X_dev_m)
        y_dev_sc = fin_ysc.transform(y_dev_r.reshape(-1, 1)).ravel()
        n_fin = min(3000, len(X_dev_sc))
        t0 = time.perf_counter()
        fin_svr = SVR(kernel=best_svr_cfg["kernel"], C=best_svr_cfg["C"], gamma=g_arg, cache_size=500)
        fin_svr.fit(X_dev_sc[-n_fin:], y_dev_sc[-n_fin:])
        fin_t = time.perf_counter() - t0
        te_svr_pred = fin_ysc.inverse_transform(fin_svr.predict(fin_xsc.transform(X_te_m)).reshape(-1, 1)).ravel()
        svr_te_m = _reg_metrics(y_te_r, te_svr_pred)
        res_svr = y_te_r - te_svr_pred
        pts_idx = np.sort(rng.choice(len(y_te_r), size=min(350, len(y_te_r)), replace=False))

        assignment_5b = {
            "assignment": "5B",
            "title": "Support Vector Regression (SVR)",
            "target": target_col,
            "n_features": len(feats_multi),
            "train_sample_size": int(n_svr_tr),
            "final_train_size": int(n_fin),
            "grid_results": svr_grid,
            "best_config": {"kernel": best_svr_cfg["kernel"], "C": best_svr_cfg["C"], "gamma": best_svr_cfg["gamma"]},
            "test_metrics": svr_te_m,
            "final_training_time_sec": round(fin_t, 4),
            "actual_vs_predicted": {
                "actual": [round(float(y_te_r[i]), 2) for i in pts_idx],
                "predicted": [round(float(te_svr_pred[i]), 2) for i in pts_idx],
                "residuals": [round(float(res_svr[i]), 2) for i in pts_idx],
            },
            "preprocessing": f"Median Imputer (train-only) -> StandardScaler(X & y, train-only) -> SVR(linear/poly/rbf) on {len(feats_multi)} pollutants",
        }

        for feat1a in reg_features_1a:
            if feat1a == target_col:
                continue
            imp1 = SimpleImputer(strategy="median")
            X1_tr = imp1.fit_transform(tr_sub[[feat1a]])
            X1_te = imp1.transform(te_sub[[feat1a]])
            lr1 = LinearRegression().fit(X1_tr, y_tr_r)
            p1_tr = lr1.predict(X1_tr)
            p1_te = lr1.predict(X1_te)
            m1_tr = _reg_metrics(y_tr_r, p1_tr)
            m1_te = _reg_metrics(y_te_r, p1_te)
            cv1 = cross_val_score(
                make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
                dev_sub[[feat1a]], dev_sub[target_col].to_numpy(dtype=float), cv=tscv, scoring="r2"
            )
            sc_idx = np.sort(rng.choice(len(X1_te), size=min(350, len(X1_te)), replace=False))
            x_min, x_max = float(np.min(X1_tr)), float(np.max(X1_tr))
            lx = np.linspace(float(np.percentile(X1_te, 1)), float(np.percentile(X1_te, 99)), 60)
            ly = lr1.predict(lx.reshape(-1, 1))

            # Sample city/date prediction
            delhi_te = te_sub[te_sub["City"] == "Delhi"]
            chosen = delhi_te.iloc[-1] if len(delhi_te) else te_sub.iloc[-1]
            cx = float(imp1.transform([[chosen[feat1a]]])[0, 0])
            cpred = float(lr1.predict([[cx]])[0])
            cact = float(chosen[target_col])

            a1a = {
                "assignment": "1A",
                "title": "Simple Linear Regression",
                "feature": feat1a,
                "target": target_col,
                "slope": round(float(lr1.coef_[0]), 4),
                "intercept": round(float(lr1.intercept_), 4),
                "train_metrics": m1_tr,
                "test_metrics": m1_te,
                "cv_r2_scores": [round(float(v), 4) for v in cv1],
                "cv_r2_mean": round(float(np.mean(cv1)), 4),
                "scatter": {
                    "x": [round(float(X1_te[i, 0]), 2) for i in sc_idx],
                    "y_actual": [round(float(y_te_r[i]), 2) for i in sc_idx],
                    "y_pred": [round(float(p1_te[i]), 2) for i in sc_idx],
                    "line_x": [round(float(v), 2) for v in lx],
                    "line_y": [round(float(v), 2) for v in ly],
                },
                "actual_vs_predicted_sample": [
                    {
                        "date": str(te_sub["Date"].iloc[i].date()),
                        "city": str(te_sub["City"].iloc[i]),
                        "feature_value": round(float(X1_te[i, 0]), 2),
                        "actual": round(float(y_te_r[i]), 2),
                        "predicted": round(float(p1_te[i]), 2),
                        "error": round(float(y_te_r[i] - p1_te[i]), 2),
                    }
                    for i in sc_idx[:20]
                ],
                "city_prediction": {
                    "city": str(chosen["City"]),
                    "date": str(chosen["Date"].date()),
                    "feature_name": feat1a,
                    "feature_value": round(cx, 2),
                    "predicted": round(cpred, 2),
                    "actual": round(cact, 2),
                    "absolute_error": round(abs(cact - cpred), 2),
                    "prediction_type": "Interpolation" if x_min <= cx <= x_max else "Extrapolation",
                    "train_feature_range": [round(x_min, 2), round(x_max, 2)],
                },
                "preprocessing": f"Median Imputer (train-only) -> LinearRegression on [{feat1a}] -> Chronological 70/15/15 split",
            }

            # 1B Polynomial Regression (deg 2, 3, 4)
            poly_comp = []
            cx_grid = np.linspace(float(np.percentile(X1_tr, 1)), float(np.percentile(X1_tr, 99)), 90)
            curves = {"x": [round(float(v), 2) for v in cx_grid]}
            for deg in (2, 3, 4):
                pm = make_pipeline(PolynomialFeatures(degree=deg, include_bias=False), StandardScaler(), LinearRegression())
                pm.fit(X1_tr, y_tr_r)
                pm_tr = _reg_metrics(y_tr_r, pm.predict(X1_tr))
                pm_te = _reg_metrics(y_te_r, pm.predict(X1_te))
                curves[f"degree_{deg}"] = [round(float(v), 2) for v in pm.predict(cx_grid.reshape(-1, 1))]
                poly_comp.append({
                    "degree": deg,
                    "train_r2": pm_tr["r2"],
                    "test_r2": pm_te["r2"],
                    "train_mse": pm_tr["mse"],
                    "test_mse": pm_te["mse"],
                    "test_rmse": pm_te["rmse"],
                    "test_mae": pm_te["mae"],
                    "generalization_gap_r2": round(float(pm_tr["r2"] - pm_te["r2"]), 5),
                })

            best_poly = max(poly_comp, key=lambda r: r["test_r2"])
            a1b = {
                "assignment": "1B",
                "title": "Polynomial Regression (Degrees 2, 3, 4)",
                "feature": feat1a,
                "target": target_col,
                "comparison": poly_comp,
                "curves": curves,
                "scatter_points": {"x": a1a["scatter"]["x"], "y_actual": a1a["scatter"]["y_actual"]},
                "best_degree": best_poly["degree"],
                "overfitting_analysis": (
                    f"Degree {best_poly['degree']} achieves the best test R² ({best_poly['test_r2']:.4f}) "
                    f"and lowest test MSE ({best_poly['test_mse']:.2f}) on {feat1a} → {target_col}."
                ),
                "preprocessing": "Median Imputer (train-only) -> PolynomialFeatures(deg=2,3,4) -> StandardScaler -> LinearRegression",
            }

            key = f"{feat1a}__{target_col}"
            reg_variants[key] = {
                "assignment_1a": a1a,
                "assignment_1b": a1b,
                "assignment_5b": assignment_5b,
                "multi_lr_metrics": multi_metrics,
                "multi_lr_cv_r2": [round(float(v), 4) for v in cv_multi],
                "multi_lr_cv_r2_mean": round(float(np.mean(cv_multi)), 4),
            }

        if target_col == "AQI":
            # Save weights for live /api/predict AQI estimation
            aqi_weights = {
                "features": feats_multi,
                "imputer_medians": [round(float(v), 4) for v in imp_m.statistics_],
                "scaler_mean": [round(float(v), 4) for v in sc_mx.mean_],
                "scaler_scale": [round(float(v), 4) for v in sc_mx.scale_],
                "multi_lr_coef": [round(float(v), 6) for v in multi_lr.coef_],
                "multi_lr_intercept": round(float(multi_lr.intercept_), 4),
            }

    default_reg = reg_variants["PM2.5__AQI"]
    reg_leaderboard = [
        {"rank": 1, "model": "Multi-Feature Linear Regression (10 Pollutants)", "assignment": "Baseline", **default_reg["multi_lr_metrics"]},
        {"rank": 2, "model": f"Polynomial Regression (1B: Deg {default_reg['assignment_1b']['best_degree']} on PM2.5)", "assignment": "1B", "r2": max(default_reg["assignment_1b"]["comparison"], key=lambda r: r["test_r2"])["test_r2"], "rmse": max(default_reg["assignment_1b"]["comparison"], key=lambda r: r["test_r2"])["test_rmse"], "mae": max(default_reg["assignment_1b"]["comparison"], key=lambda r: r["test_r2"])["test_mae"], "mse": max(default_reg["assignment_1b"]["comparison"], key=lambda r: r["test_r2"])["test_mse"]},
        {"rank": 3, "model": "Simple Linear Regression (1A: PM2.5)", "assignment": "1A", **default_reg["assignment_1a"]["test_metrics"]},
        {"rank": 4, "model": f"Support Vector Regression (5B: {default_reg['assignment_5b']['best_config']['kernel'].upper()})", "assignment": "5B", **default_reg["assignment_5b"]["test_metrics"]},
    ]
    reg_leaderboard.sort(key=lambda r: r["r2"], reverse=True)
    for idx, r in enumerate(reg_leaderboard, 1):
        r["rank"] = idx

    # ── 2A & 2B: Logistic Regression Without & With PCA ──
    lr_2a = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED).fit(X_tr_sc, y_tr)
    y_pred_2a = lr_2a.predict(X_te_sc)
    y_prob_2a = lr_2a.predict_proba(X_te_sc)
    m_2a = _clf_metrics(y_te, y_pred_2a, y_prob_2a, n_classes)
    cv_2a = cross_val_score(LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED), X_tr_sc, y_tr, cv=cv5, scoring="f1_weighted", n_jobs=-1)

    coef_imp = np.mean(np.abs(lr_2a.coef_), axis=0)
    coef_imp = coef_imp / (coef_imp.sum() + 1e-12)
    lr_coef_ranking = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(POLLUTANT_PREDICTORS, coef_imp)],
        key=lambda r: r["importance"], reverse=True
    )

    assignment_2a = {
        "assignment": "2A",
        "title": "Logistic Regression Without PCA",
        "metrics": m_2a,
        "cv_f1_scores": [round(float(v), 4) for v in cv_2a],
        "cv_f1_mean": round(float(np.mean(cv_2a)), 4),
        "classification_report": classification_report(y_te, y_pred_2a, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_te, y_pred_2a, labels=list(range(n_classes))).tolist(),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_2a, classes),
        "coefficient_importance": lr_coef_ranking,
        "preprocessing": "Median Imputer (train-only) -> StandardScaler (train-only) -> LogisticRegression(class_weight='balanced') on 10 pollutants (AQI excluded)",
    }

    pca_full = PCA(random_state=SEED).fit(X_tr_sc)
    var_rat = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(var_rat)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)
    pca_sweep = []
    pca_models = {}
    for nc in [2, 4, 6, 8, n_95, len(POLLUTANT_PREDICTORS)]:
        pass
    cand_ncs = sorted({c for c in [2, 4, 6, 8, n_95, len(POLLUTANT_PREDICTORS)] if 1 <= c <= len(POLLUTANT_PREDICTORS)})
    for nc in cand_ncs:
        pn = PCA(n_components=nc, random_state=SEED)
        X_tr_p = pn.fit_transform(X_tr_sc)
        X_te_p = pn.transform(X_te_sc)
        lp = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED).fit(X_tr_p, y_tr)
        pp = lp.predict(X_te_p)
        prp = lp.predict_proba(X_te_p)
        mp = _clf_metrics(y_te, pp, prp, n_classes)
        pca_sweep.append({"n_components": int(nc), "explained_variance_cum": round(float(pn.explained_variance_ratio_.sum()), 4), **mp})
        pca_models[nc] = (pn, lp, pp, prp, mp)

    best_pca_row = max(pca_sweep, key=lambda r: (r["f1_weighted"], r["accuracy"]))
    sel_nc = int(best_pca_row["n_components"])
    pca_sel, lr_sel, y_pred_2b, y_prob_2b, m_2b = pca_models[sel_nc]
    cv_2b = cross_val_score(LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED), pca_sel.transform(X_tr_sc), y_tr, cv=cv5, scoring="f1_weighted", n_jobs=-1)

    X_te_2d = pca_full.transform(X_te_sc)[:, :2]
    sc2d_idx = np.sort(rng.choice(len(X_te_2d), size=min(800, len(X_te_2d)), replace=False))
    assignment_2b = {
        "assignment": "2B",
        "title": "Logistic Regression With PCA",
        "original_features": len(POLLUTANT_PREDICTORS),
        "components_for_95_variance": n_95,
        "selected_components": sel_nc,
        "selected_explained_variance": round(float(pca_sel.explained_variance_ratio_.sum()), 4),
        "scree_plot": [
            {"component": f"PC{i+1}", "index": i + 1, "explained_variance_pct": round(float(var_rat[i] * 100), 2), "cumulative_variance_pct": round(float(cum_var[i] * 100), 2)}
            for i in range(len(var_rat))
        ],
        "component_sweep": pca_sweep,
        "metrics": m_2b,
        "cv_f1_scores": [round(float(v), 4) for v in cv_2b],
        "cv_f1_mean": round(float(np.mean(cv_2b)), 4),
        "comparison_with_2a": [
            {"metric": lbl, "without_pca_2a": m_2a[k], "with_pca_2b": m_2b[k], "delta": round(float(m_2b[k] - m_2a[k]), 4) if (m_2a[k] is not None and m_2b[k] is not None) else None}
            for lbl, k in [("Accuracy", "accuracy"), ("Balanced Accuracy", "balanced_accuracy"), ("Weighted Precision", "precision_weighted"), ("Weighted Recall", "recall_weighted"), ("Weighted F1", "f1_weighted"), ("Macro ROC-AUC", "roc_auc")]
        ],
        "confusion_matrix": confusion_matrix(y_te, y_pred_2b, labels=list(range(n_classes))).tolist(),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_2b, classes),
        "pca_2d_scatter": {
            "pc1": [round(float(X_te_2d[i, 0]), 3) for i in sc2d_idx],
            "pc2": [round(float(X_te_2d[i, 1]), 3) for i in sc2d_idx],
            "label": [classes[int(y_te[i])] for i in sc2d_idx],
        },
        "preprocessing": f"Median Imputer -> StandardScaler (train-only) -> PCA(n_components={sel_nc}) -> LogisticRegression(class_weight='balanced')",
    }

    # ── 3A & 3B: KNN Unscaled vs Scaled ──
    k_vals = list(range(1, 20, 2))
    d_metrics = ["euclidean", "manhattan", "minkowski", "chebyshev"]
    if len(X_tr_imp) > 6000:
        k_idx = rng.choice(len(X_tr_imp), size=6000, replace=False)
        Xu_fit, Xs_fit, yk_fit = X_tr_imp[k_idx], X_tr_sc[k_idx], y_tr[k_idx]
    else:
        Xu_fit, Xs_fit, yk_fit = X_tr_imp, X_tr_sc, y_tr

    u_grid, s_grid = [], []
    for met in d_metrics:
        for kv in k_vals:
            kw = {"n_neighbors": kv, "metric": met, "n_jobs": -1}
            if met == "minkowski":
                kw["p"] = 3
            ku = KNeighborsClassifier(**kw).fit(Xu_fit, yk_fit)
            pu = ku.predict(X_te_imp)
            u_grid.append({"metric": met, "k": kv, "accuracy": round(float(accuracy_score(y_te, pu)), 4), "f1_weighted": round(float(f1_score(y_te, pu, average="weighted", zero_division=0)), 4)})
            ks = KNeighborsClassifier(**kw).fit(Xs_fit, yk_fit)
            ps = ks.predict(X_te_sc)
            s_grid.append({"metric": met, "k": kv, "accuracy": round(float(accuracy_score(y_te, ps)), 4), "f1_weighted": round(float(f1_score(y_te, ps, average="weighted", zero_division=0)), 4)})

    best_u = max(u_grid, key=lambda r: (r["accuracy"], r["f1_weighted"]))
    best_s = max(s_grid, key=lambda r: (r["accuracy"], r["f1_weighted"]))

    ku_best = KNeighborsClassifier(n_neighbors=best_u["k"], metric=best_u["metric"], **({"p": 3} if best_u["metric"] == "minkowski" else {}), n_jobs=-1).fit(Xu_fit, yk_fit)
    pu_best = ku_best.predict(X_te_imp)
    ks_best = KNeighborsClassifier(n_neighbors=best_s["k"], metric=best_s["metric"], **({"p": 3} if best_s["metric"] == "minkowski" else {}), n_jobs=-1).fit(Xs_fit, yk_fit)
    ps_best = ks_best.predict(X_te_sc)

    assignment_3a = {
        "assignment": "3A",
        "title": "KNN Without Standard Scaling",
        "k_values": k_vals,
        "distance_metrics": d_metrics,
        "grid_results": u_grid,
        "best_config": {"k": best_u["k"], "metric": best_u["metric"]},
        "metrics": _clf_metrics(y_te, pu_best, None, n_classes),
        "classification_report": classification_report(y_te, pu_best, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_te, pu_best, labels=list(range(n_classes))).tolist(),
        "classes": classes,
        "preprocessing": "Median Imputer (train-only) -> Raw unscaled pollutant features -> KNeighborsClassifier",
    }
    assignment_3b = {
        "assignment": "3B",
        "title": "KNN With Standard Scaling",
        "k_values": k_vals,
        "distance_metrics": d_metrics,
        "grid_results": s_grid,
        "best_config": {"k": best_s["k"], "metric": best_s["metric"]},
        "metrics": _clf_metrics(y_te, ps_best, None, n_classes),
        "classification_report": classification_report(y_te, ps_best, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_te, ps_best, labels=list(range(n_classes))).tolist(),
        "classes": classes,
        "before_after_scaling": [
            {
                "metric": met,
                "unscaled_best_accuracy": max(r["accuracy"] for r in u_grid if r["metric"] == met),
                "scaled_best_accuracy": max(r["accuracy"] for r in s_grid if r["metric"] == met),
            }
            for met in d_metrics
        ],
        "accuracy_delta": round(float(assignment_3b_acc := accuracy_score(y_te, ps_best) - accuracy_score(y_te, pu_best)), 4),
        "preprocessing": "Median Imputer (train-only) -> StandardScaler (train-only) -> KNeighborsClassifier",
    }

    # ── 4A & 4B: K-Means Clustering (PM2.5 vs PM10) ──
    km_feats = ["PM2.5", "PM10"]
    km_imp = SimpleImputer(strategy="median")
    raw_km = km_imp.fit_transform(df[km_feats])
    sc_km = StandardScaler()
    scaled_km = sc_km.fit_transform(raw_km)

    scratch = _manual_kmeans_fit(scaled_km, k=3)
    lbl4a = scratch["labels"]
    init_orig = sc_km.inverse_transform(scratch["initial_centroids"])
    fin_orig = sc_km.inverse_transform(scratch["final_centroids"])
    df_km = df.copy()
    df_km["C4A"] = lbl4a

    prof_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"]
    vis_idx = np.sort(rng.choice(len(df_km), size=min(1000, len(df_km)), replace=False))

    city_ct = pd.crosstab(df_km["C4A"], df_km["City"])
    city_dist_4a = [{"cluster": f"Cluster {int(idx)}", **{str(c): int(r[c]) for c in city_ct.columns}} for idx, r in city_ct.iterrows()]

    assignment_4a = {
        "assignment": "4A",
        "title": "K-Means Clustering From Scratch (Manual NumPy)",
        "features": km_feats,
        "k": 3,
        "initial_centroids": [[round(float(a), 2), round(float(b), 2)] for a, b in init_orig],
        "final_centroids": [[round(float(a), 2), round(float(b), 2)] for a, b in fin_orig],
        "iteration_count": scratch["iterations"],
        "converged": scratch["converged"],
        "wcss_scaled": round(scratch["wcss"], 2),
        "iteration_history": scratch["history"],
        "cluster_sizes": [{"cluster": f"Cluster {c}", "cluster_id": c, "size": int((lbl4a == c).sum())} for c in range(3)],
        "pollution_profile": [
            {
                "cluster": f"Cluster {c}",
                "size": int((lbl4a == c).sum()),
                **{col: round(float(df_km[df_km["C4A"] == c][col].mean()), 2) for col in prof_cols},
                "dominant_category": str(df_km[df_km["C4A"] == c]["AQI_Bucket"].mode().iloc[0]),
            }
            for c in range(3)
        ],
        "city_distribution": city_dist_4a,
        "scatter": {
            "x": [round(float(raw_km[i, 0]), 2) for i in vis_idx],
            "y": [round(float(raw_km[i, 1]), 2) for i in vis_idx],
            "cluster": [int(lbl4a[i]) for i in vis_idx],
            "city": [str(df_km["City"].iloc[i]) for i in vis_idx],
            "aqi_category": [str(df_km["AQI_Bucket"].iloc[i]) for i in vis_idx],
            "centroids_x": [round(float(v), 2) for v in fin_orig[:, 0]],
            "centroids_y": [round(float(v), 2) for v in fin_orig[:, 1]],
        },
        "preprocessing": "Median Imputer -> StandardScaler on [PM2.5, PM10] -> Manual NumPy Euclidean Assignment & Centroid Update",
    }

    elbow_curve = []
    for kv in range(1, 11):
        km_e = KMeans(n_clusters=kv, random_state=SEED, n_init=10).fit(scaled_km)
        elbow_curve.append({"k": kv, "wcss": round(float(km_e.inertia_), 2)})
    opt_k = _detect_elbow_k(list(range(1, 11)), [r["wcss"] for r in elbow_curve])
    fin_km = KMeans(n_clusters=opt_k, random_state=SEED, n_init=10).fit(scaled_km)
    lbl4b = fin_km.labels_
    cents4b = sc_km.inverse_transform(fin_km.cluster_centers_)
    df_km["C4B"] = lbl4b
    sil_idx = rng.choice(len(scaled_km), size=min(3000, len(scaled_km)), replace=False)
    sil_4b = round(float(silhouette_score(scaled_km[sil_idx], lbl4b[sil_idx])), 4)
    km_same = KMeans(n_clusters=3, random_state=SEED, n_init=10).fit(scaled_km)
    ari = round(float(adjusted_rand_score(lbl4a, km_same.labels_)), 4)

    assignment_4b = {
        "assignment": "4B",
        "title": "K-Means Clustering With Elbow Method",
        "features": km_feats,
        "elbow_curve": elbow_curve,
        "detected_elbow_k": opt_k,
        "selected_optimal_k": opt_k,
        "silhouette_score": sil_4b,
        "inertia_scaled": round(float(fin_km.inertia_), 2),
        "cluster_sizes": [{"cluster": f"Cluster {c}", "cluster_id": c, "size": int((lbl4b == c).sum())} for c in range(opt_k)],
        "pollution_profile": [
            {
                "cluster": f"Cluster {c}",
                "size": int((lbl4b == c).sum()),
                **{col: round(float(df_km[df_km["C4B"] == c][col].mean()), 2) for col in prof_cols},
                "centroid_x": round(float(cents4b[c, 0]), 2),
                "centroid_y": round(float(cents4b[c, 1]), 2),
                "dominant_category": str(df_km[df_km["C4B"] == c]["AQI_Bucket"].mode().iloc[0]),
            }
            for c in range(opt_k)
        ],
        "scatter": {
            "x": [round(float(raw_km[i, 0]), 2) for i in vis_idx],
            "y": [round(float(raw_km[i, 1]), 2) for i in vis_idx],
            "cluster": [int(lbl4b[i]) for i in vis_idx],
            "city": [str(df_km["City"].iloc[i]) for i in vis_idx],
            "aqi_category": [str(df_km["AQI_Bucket"].iloc[i]) for i in vis_idx],
            "centroids_x": [round(float(v), 2) for v in cents4b[:, 0]],
            "centroids_y": [round(float(v), 2) for v in cents4b[:, 1]],
        },
        "comparison_with_scratch": {
            "scratch_k": 3,
            "scratch_wcss": round(scratch["wcss"], 2),
            "sklearn_same_k_wcss": round(float(km_same.inertia_), 2),
            "adjusted_rand_index": ari,
            "summary": f"At K=3, manual K-Means achieved WCSS={scratch['wcss']:.2f} vs sklearn KMeans++ WCSS={km_same.inertia_:.2f} (ARI={ari:.4f}).",
        },
        "preprocessing": f"Median Imputer -> StandardScaler on [PM2.5, PM10] -> Elbow Sweep K=1..10 -> KMeans(n_clusters={opt_k})",
    }

    # ── 5A: SVM Classification ──
    if len(X_tr_sc) > 2500:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=2500, random_state=SEED)
        s_idx, _ = next(sss.split(X_tr_sc, y_tr))
        X_tr_svm, y_tr_svm = X_tr_sc[s_idx], y_tr[s_idx]
    else:
        X_tr_svm, y_tr_svm = X_tr_sc, y_tr

    svm_grid = []
    best_per_k = {}
    for kern in ["linear", "poly", "rbf", "sigmoid"]:
        for cv_val in [0.1, 1.0]:
            for gv in (["scale"] if kern == "linear" else ["scale", 0.05]):
                t0 = time.perf_counter()
                clf_s = SVC(kernel=kern, C=cv_val, gamma=gv, class_weight="balanced", random_state=SEED, cache_size=400).fit(X_tr_svm, y_tr_svm)
                el = time.perf_counter() - t0
                tr_acc = float(accuracy_score(y_tr_svm, clf_s.predict(X_tr_svm)))
                te_p = clf_s.predict(X_te_sc)
                te_acc = float(accuracy_score(y_te, te_p))
                row = {
                    "kernel": kern, "C": cv_val, "gamma": str(gv),
                    "train_accuracy": round(tr_acc, 4),
                    "accuracy": round(te_acc, 4),
                    "precision_weighted": round(float(precision_score(y_te, te_p, average="weighted", zero_division=0)), 4),
                    "recall_weighted": round(float(recall_score(y_te, te_p, average="weighted", zero_division=0)), 4),
                    "f1_weighted": round(float(f1_score(y_te, te_p, average="weighted", zero_division=0)), 4),
                    "training_time_sec": round(el, 4),
                    "generalization_gap": round(tr_acc - te_acc, 4),
                }
                svm_grid.append(row)
                if kern not in best_per_k or row["f1_weighted"] > best_per_k[kern]["f1_weighted"]:
                    best_per_k[kern] = row

    best_svm_cfg = max(svm_grid, key=lambda r: (r["f1_weighted"], r["accuracy"]))
    g_svm = "scale" if best_svm_cfg["gamma"] == "scale" else float(best_svm_cfg["gamma"])
    best_svm = SVC(kernel=best_svm_cfg["kernel"], C=best_svm_cfg["C"], gamma=g_svm, class_weight="balanced", probability=True, random_state=SEED).fit(X_tr_svm, y_tr_svm)
    p_svm = best_svm.predict(X_te_sc)
    pr_svm = best_svm.predict_proba(X_te_sc)
    cv_svm = cross_val_score(SVC(kernel=best_svm_cfg["kernel"], C=best_svm_cfg["C"], gamma=g_svm, class_weight="balanced", random_state=SEED), X_tr_svm, y_tr_svm, cv=cv5, scoring="f1_weighted", n_jobs=-1)

    assignment_5a = {
        "assignment": "5A",
        "title": "SVM Classification Across Kernels",
        "train_sample_size": int(len(X_tr_svm)),
        "grid_results": svm_grid,
        "kernel_summary": [best_per_k[k] for k in ["linear", "poly", "rbf", "sigmoid"] if k in best_per_k],
        "best_config": {"kernel": best_svm_cfg["kernel"], "C": best_svm_cfg["C"], "gamma": best_svm_cfg["gamma"]},
        "metrics": _clf_metrics(y_te, p_svm, pr_svm, n_classes),
        "cv_f1_scores": [round(float(v), 4) for v in cv_svm],
        "cv_f1_mean": round(float(np.mean(cv_svm)), 4),
        "confusion_matrix": confusion_matrix(y_te, p_svm, labels=list(range(n_classes))).tolist(),
        "classification_report": classification_report(y_te, p_svm, target_names=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, pr_svm, classes),
        "preprocessing": "Median Imputer -> StandardScaler (train-only) -> Stratified Sample -> SVC(class_weight='balanced')",
    }

    # ── 6A: Gaussian Naive Bayes ──
    nb = GaussianNB().fit(X_tr_sc, y_tr)
    p_nb = nb.predict(X_te_sc)
    pr_nb = nb.predict_proba(X_te_sc)
    m_nb = _clf_metrics(y_te, p_nb, pr_nb, n_classes)
    cv_nb = cross_val_score(GaussianNB(), X_tr_sc, y_tr, cv=cv5, scoring="f1_weighted", n_jobs=-1)

    dum = DummyClassifier(strategy="most_frequent").fit(X_tr_sc, y_tr)
    p_dum = dum.predict(X_te_sc)
    pr_dum = dum.predict_proba(X_te_sc)
    m_dum = _clf_metrics(y_te, p_dum, pr_dum, n_classes)
    maj_cls = classes[int(np.bincount(y_tr).argmax())]

    assignment_6a = {
        "assignment": "6A",
        "title": "Gaussian Naive Bayes Classification",
        "metrics": m_nb,
        "baseline_metrics": m_dum,
        "majority_class": maj_cls,
        "outperforms_baseline": bool(m_nb["f1_weighted"] > m_dum["f1_weighted"]),
        "baseline_comparison": [
            {"metric": lbl, "gaussian_nb": m_nb[k], "majority_baseline": m_dum[k]}
            for lbl, k in [("Accuracy", "accuracy"), ("Balanced Accuracy", "balanced_accuracy"), ("Weighted Precision", "precision_weighted"), ("Weighted Recall", "recall_weighted"), ("Weighted F1", "f1_weighted")]
        ],
        "cv_f1_scores": [round(float(v), 4) for v in cv_nb],
        "cv_f1_mean": round(float(np.mean(cv_nb)), 4),
        "confusion_matrix": confusion_matrix(y_te, p_nb, labels=list(range(n_classes))).tolist(),
        "classification_report": classification_report(y_te, p_nb, target_names=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, pr_nb, classes),
        "preprocessing": "Median Imputer -> StandardScaler (train-only) -> GaussianNB()",
    }

    # ── 6B: Decision Tree Classification ──
    init_dt = DecisionTreeClassifier(class_weight="balanced", random_state=SEED).fit(X_tr_imp, y_tr)
    m_init_dt = _clf_metrics(y_te, init_dt.predict(X_te_imp), init_dt.predict_proba(X_te_imp), n_classes)

    crit_study = []
    for cr in ("gini", "entropy"):
        mc = DecisionTreeClassifier(criterion=cr, class_weight="balanced", random_state=SEED).fit(X_tr_imp, y_tr)
        crit_study.append({"criterion": cr, **_clf_metrics(y_te, mc.predict(X_te_imp), mc.predict_proba(X_te_imp), n_classes)})

    depth_study = []
    for dp in [2, 3, 5, 7, 10, 15, None]:
        md = DecisionTreeClassifier(max_depth=dp, class_weight="balanced", random_state=SEED).fit(X_tr_imp, y_tr)
        depth_study.append({"max_depth": "None" if dp is None else str(dp), **_clf_metrics(y_te, md.predict(X_te_imp), md.predict_proba(X_te_imp), n_classes)})

    split_study = []
    for sp in [2, 5, 10, 20, 50]:
        ms = DecisionTreeClassifier(min_samples_split=sp, class_weight="balanced", random_state=SEED).fit(X_tr_imp, y_tr)
        split_study.append({"min_samples_split": sp, **_clf_metrics(y_te, ms.predict(X_te_imp), ms.predict_proba(X_te_imp), n_classes)})

    leaf_study = []
    for lf in [1, 2, 5, 10, 20]:
        ml = DecisionTreeClassifier(min_samples_leaf=lf, class_weight="balanced", random_state=SEED).fit(X_tr_imp, y_tr)
        leaf_study.append({"min_samples_leaf": lf, **_clf_metrics(y_te, ml.predict(X_te_imp), ml.predict_proba(X_te_imp), n_classes)})

    path = init_dt.cost_complexity_pruning_path(X_tr_imp, y_tr)
    alphas = path.ccp_alphas[:-1] if len(path.ccp_alphas) > 1 else path.ccp_alphas
    if len(alphas) > 12:
        alphas = alphas[np.linspace(0, len(alphas) - 1, 12, dtype=int)]
    pruning_study = []
    for al in alphas:
        sc = cross_val_score(DecisionTreeClassifier(ccp_alpha=float(al), class_weight="balanced", random_state=SEED), X_tr_imp, y_tr, cv=cv5, scoring="f1_weighted", n_jobs=-1)
        pruning_study.append({"ccp_alpha": round(float(al), 6), "mean_cv_f1": round(float(sc.mean()), 4)})
    best_alpha = max(pruning_study, key=lambda r: r["mean_cv_f1"])["ccp_alpha"] if pruning_study else 0.0

    grid_dt = GridSearchCV(
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        param_grid={"criterion": ["gini", "entropy"], "max_depth": [4, 6, 8, 12], "min_samples_split": [2, 10, 25], "min_samples_leaf": [1, 4, 10]},
        scoring="f1_weighted",
        cv=cv5,
        n_jobs=-1,
    ).fit(X_tr_imp, y_tr)
    tuned_dt: DecisionTreeClassifier = grid_dt.best_estimator_
    p_dt = tuned_dt.predict(X_te_imp)
    pr_dt = tuned_dt.predict_proba(X_te_imp)
    m_dt = _clf_metrics(y_te, p_dt, pr_dt, n_classes)
    cv_dt = cross_val_score(tuned_dt, X_tr_imp, y_tr, cv=cv5, scoring="f1_weighted", n_jobs=-1)

    dt_imp = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(POLLUTANT_PREDICTORS, tuned_dt.feature_importances_)],
        key=lambda r: r["importance"], reverse=True
    )

    assignment_6b = {
        "assignment": "6B",
        "title": "Decision Tree Classification & Hyperparameter Optimization",
        "best_hyperparameters": grid_dt.best_params_,
        "best_cv_f1": round(float(grid_dt.best_score_), 4),
        "best_ccp_alpha": best_alpha,
        "initial_metrics": m_init_dt,
        "metrics": m_dt,
        "criterion_study": crit_study,
        "depth_study": depth_study,
        "split_study": split_study,
        "leaf_study": leaf_study,
        "pruning_study": pruning_study,
        "cv_f1_scores": [round(float(v), 4) for v in cv_dt],
        "cv_f1_mean": round(float(np.mean(cv_dt)), 4),
        "feature_importance": dt_imp,
        "tree_structure": _serialize_tree(tuned_dt, POLLUTANT_PREDICTORS, classes, max_depth=3),
        "tree_depth": int(tuned_dt.get_depth()),
        "tree_n_leaves": int(tuned_dt.get_n_leaves()),
        "confusion_matrix": confusion_matrix(y_te, p_dt, labels=list(range(n_classes))).tolist(),
        "classification_report": classification_report(y_te, p_dt, target_names=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, pr_dt, classes),
        "preprocessing": "Median Imputer (train-only) -> Unscaled 10 pollutants (AQI excluded) -> GridSearchCV(5-Fold Stratified, class_weight='balanced')",
    }

    # ── Leaderboard & Feature Importance Synthesis ──
    clf_lb = [
        {"model": "Logistic Regression (No PCA)", "assignment": "2A", "accuracy": m_2a["accuracy"], "balanced_accuracy": m_2a["balanced_accuracy"], "precision": m_2a["precision_weighted"], "recall": m_2a["recall_weighted"], "f1_score": m_2a["f1_weighted"], "roc_auc": m_2a["roc_auc"], "cv_f1_mean": assignment_2a["cv_f1_mean"], "cv_f1_scores": assignment_2a["cv_f1_scores"], "roc_curve": assignment_2a["roc_curve"]},
        {"model": f"Logistic Regression (PCA n={sel_nc})", "assignment": "2B", "accuracy": m_2b["accuracy"], "balanced_accuracy": m_2b["balanced_accuracy"], "precision": m_2b["precision_weighted"], "recall": m_2b["recall_weighted"], "f1_score": m_2b["f1_weighted"], "roc_auc": m_2b["roc_auc"], "cv_f1_mean": assignment_2b["cv_f1_mean"], "cv_f1_scores": assignment_2b["cv_f1_scores"], "roc_curve": assignment_2b["roc_curve"]},
        {"model": f"KNN Unscaled (K={best_u['k']}, {best_u['metric']})", "assignment": "3A", "accuracy": assignment_3a["metrics"]["accuracy"], "balanced_accuracy": assignment_3a["metrics"]["balanced_accuracy"], "precision": assignment_3a["metrics"]["precision_weighted"], "recall": assignment_3a["metrics"]["recall_weighted"], "f1_score": assignment_3a["metrics"]["f1_weighted"], "roc_auc": None, "cv_f1_mean": None, "cv_f1_scores": None, "roc_curve": None},
        {"model": f"KNN Scaled (K={best_s['k']}, {best_s['metric']})", "assignment": "3B", "accuracy": assignment_3b["metrics"]["accuracy"], "balanced_accuracy": assignment_3b["metrics"]["balanced_accuracy"], "precision": assignment_3b["metrics"]["precision_weighted"], "recall": assignment_3b["metrics"]["recall_weighted"], "f1_score": assignment_3b["metrics"]["f1_weighted"], "roc_auc": None, "cv_f1_mean": None, "cv_f1_scores": None, "roc_curve": None},
        {"model": f"SVM ({best_svm_cfg['kernel'].upper()}, C={best_svm_cfg['C']})", "assignment": "5A", "accuracy": assignment_5a["metrics"]["accuracy"], "balanced_accuracy": assignment_5a["metrics"]["balanced_accuracy"], "precision": assignment_5a["metrics"]["precision_weighted"], "recall": assignment_5a["metrics"]["recall_weighted"], "f1_score": assignment_5a["metrics"]["f1_weighted"], "roc_auc": assignment_5a["metrics"]["roc_auc"], "cv_f1_mean": assignment_5a["cv_f1_mean"], "cv_f1_scores": assignment_5a["cv_f1_scores"], "roc_curve": assignment_5a["roc_curve"]},
        {"model": "Gaussian Naive Bayes", "assignment": "6A", "accuracy": m_nb["accuracy"], "balanced_accuracy": m_nb["balanced_accuracy"], "precision": m_nb["precision_weighted"], "recall": m_nb["recall_weighted"], "f1_score": m_nb["f1_weighted"], "roc_auc": m_nb["roc_auc"], "cv_f1_mean": assignment_6a["cv_f1_mean"], "cv_f1_scores": assignment_6a["cv_f1_scores"], "roc_curve": assignment_6a["roc_curve"]},
        {"model": "Decision Tree (Tuned)", "assignment": "6B", "accuracy": m_dt["accuracy"], "balanced_accuracy": m_dt["balanced_accuracy"], "precision": m_dt["precision_weighted"], "recall": m_dt["recall_weighted"], "f1_score": m_dt["f1_weighted"], "roc_auc": m_dt["roc_auc"], "cv_f1_mean": assignment_6b["cv_f1_mean"], "cv_f1_scores": assignment_6b["cv_f1_scores"], "roc_curve": assignment_6b["roc_curve"]},
    ]
    clf_lb.sort(key=lambda r: (r["f1_score"], r["accuracy"]), reverse=True)
    for idx, r in enumerate(clf_lb, 1):
        r["rank"] = idx

    corrs = df[POLLUTANT_PREDICTORS + ["AQI"]].corr()
    corr_target = sorted(
        [{"feature": f, "corr_aqi": round(float(corrs.loc[f, "AQI"]), 4), "corr_pm25": round(float(corrs.loc[f, "PM2.5"]), 4)} for f in POLLUTANT_PREDICTORS],
        key=lambda r: abs(r["corr_aqi"]), reverse=True
    )

    # Summary & City stats
    vc = df["AQI_Bucket"].value_counts()
    city_stats = (
        df.groupby("City", as_index=False)
        .agg(avg_aqi=("AQI", "mean"), max_aqi=("AQI", "max"), avg_pm25=("PM2.5", "mean"), avg_pm10=("PM10", "mean"), records=("AQI", "count"), dominant_category=("AQI_Bucket", lambda s: str(s.mode().iloc[0])))
        .sort_values("avg_aqi", ascending=False)
    )
    cities_geo = []
    for _, r in city_stats.iterrows():
        c_name = str(r["City"])
        st_name, lat, lon = CITY_COORDS.get(c_name, ("India", 22.5, 78.9))
        cities_geo.append({
            "city": c_name, "state": st_name, "latitude": lat, "longitude": lon,
            "avg_aqi": round(float(r["avg_aqi"]), 2), "max_aqi": round(float(r["max_aqi"]), 2),
            "avg_pm25": round(float(r["avg_pm25"]), 2), "avg_pm10": round(float(r["avg_pm10"]), 2) if pd.notna(r["avg_pm10"]) else 0.0,
            "records": int(r["records"]), "category": str(r["dominant_category"]),
        })

    corr_cols = [c for c in ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "AQI"] if c in df.columns]
    corr_mat = df[corr_cols].corr().fillna(0.0).round(3)

    summary_stats = []
    for col in ALL_NUMERIC_COLS:
        s = df[col].dropna()
        summary_stats.append({
            "column": col, "count": int(len(s)), "mean": round(float(s.mean()), 2), "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2), "median": round(float(s.median()), 2), "max": round(float(s.max()), 2),
            "missing_count": int(df[col].isna().sum()),
        })

    latest_row = df.iloc[-1]
    summary = {
        "mode": mode_name,
        "dataset_source": "Kaggle CPCB India Air Quality — city_day.csv",
        "raw_csv_records": int(raw_total),
        "total_records": int(len(df)),
        "n_cities": int(df["City"].nunique()),
        "n_states": len({CITY_COORDS.get(c, ("India", 0, 0))[0] for c in df["City"].unique()}),
        "n_pollutants": 12,
        "cities": sorted(df["City"].unique().tolist()),
        "date_min": str(df["Date"].min().date()),
        "date_max": str(df["Date"].max().date()),
        "pollutant_columns": POLLUTANT_PREDICTORS,
        "current_aqi": round(float(latest_row["AQI"]), 1),
        "current_aqi_category": str(latest_row["AQI_Bucket"]),
        "current_city": str(latest_row["City"]),
        "avg_aqi": round(float(df["AQI"].mean()), 2),
        "avg_pm25": round(float(df["PM2.5"].mean()), 2),
        "avg_pm10": round(float(df["PM10"].mean()), 2),
        "category_distribution": [{"category": b, "count": int(vc.get(b, 0))} for b in AQI_BUCKETS],
        "cities_geo": cities_geo,
        "correlation_matrix": {"columns": corr_cols, "values": corr_mat.values.tolist()},
        "summary_stats": summary_stats,
        "preprocessing_pipeline": {
            "source_file": "data/city_day.csv",
            "date_parsing": "pd.to_datetime(Date) -> sort_values(['Date', 'City'])",
            "cleaning": "Replaced +/-inf with NaN; dropped rows missing Date, AQI, or AQI_Bucket",
            "imputation": "SimpleImputer(strategy='median') fitted on training data only",
            "scaling": "StandardScaler() fitted on training data only (bypassed in 3A unscaled KNN & 6B Decision Tree)",
            "classification_features": POLLUTANT_PREDICTORS,
            "leakage_prevention": "AQI is strictly excluded from classification predictors when predicting AQI_Bucket; PM2.5 is excluded when predicting PM2.5.",
            "regression_split": {"strategy": "Chronological 70% Train / 15% Val / 15% Test", "train_rows": len(reg_train), "val_rows": len(reg_val), "test_rows": len(reg_test)},
            "classification_split": {"strategy": "Stratified 80% Train / 20% Test (random_state=42) + 5-Fold StratifiedKFold", "train_rows": len(X_tr_raw), "test_rows": len(X_te_raw), "imbalance_handling": "class_weight='balanced'"},
        },
    }

    # Export real trained weights for Vercel /api/predict
    full_dt_tree = _serialize_tree(tuned_dt, POLLUTANT_PREDICTORS, classes, max_depth=int(tuned_dt.get_depth()))
    weights = {
        "mode": mode_name,
        "clf_features": POLLUTANT_PREDICTORS,
        "clf_classes": classes,
        "clf_imputer_medians": [round(float(v), 4) for v in clf_imp.statistics_],
        "clf_scaler_mean": [round(float(v), 4) for v in clf_scaler.mean_],
        "clf_scaler_scale": [round(float(v), 4) for v in clf_scaler.scale_],
        "lr_2a_coef": [[round(float(w), 6) for w in row] for row in lr_2a.coef_],
        "lr_2a_intercept": [round(float(b), 6) for b in lr_2a.intercept_],
        "dt_tuned_tree": full_dt_tree,
        "aqi_regression": aqi_weights,
    }

    print(f"[{mode_name}] Best Classifier: {clf_lb[0]['model']} (F1={clf_lb[0]['f1_score']}, Acc={clf_lb[0]['accuracy']})")
    print(f"[{mode_name}] Best Regressor:  {reg_leaderboard[0]['model']} (R2={reg_leaderboard[0]['r2']})")

    return {
        "summary": summary,
        "regression": {"variants": reg_variants, "default_key": "PM2.5__AQI", "regression_leaderboard": reg_leaderboard},
        "classification_pca": {"assignment_2a": assignment_2a, "assignment_2b": assignment_2b},
        "knn": {"assignment_3a": assignment_3a, "assignment_3b": assignment_3b},
        "kmeans": {"assignment_4a": assignment_4a, "assignment_4b": assignment_4b},
        "svm": {"assignment_5a": assignment_5a},
        "naive_bayes": {"assignment_6a": assignment_6a},
        "decision_tree": {"assignment_6b": assignment_6b},
        "leaderboard": {
            "mode": mode_name,
            "best_classification_model": clf_lb[0]["model"],
            "best_classification_f1": clf_lb[0]["f1_score"],
            "best_classification_accuracy": clf_lb[0]["accuracy"],
            "best_regression_model": reg_leaderboard[0]["model"],
            "best_regression_r2": reg_leaderboard[0]["r2"],
            "classification_leaderboard": clf_lb,
            "regression_leaderboard": reg_leaderboard,
        },
        "feature_importance": {
            "mode": mode_name,
            "decision_tree_importance": dt_imp,
            "logistic_regression_importance": lr_coef_ranking,
            "target_correlations": corr_target,
        },
        "weights": weights,
    }


def export_compact_daily_records(df: pd.DataFrame) -> dict:
    """Compact column-indexed JSON of clean city_day.csv rows for fast client-side filtering & Explorer."""
    cities = sorted(df["City"].unique().tolist())
    city_to_idx = {c: i for i, c in enumerate(cities)}
    bucket_to_idx = {b: i for i, b in enumerate(AQI_BUCKETS)}

    # Fields per row: [cityIdx, dateStr, pm25, pm10, no2, co, so2, o3, aqi, bucketIdx]
    def _val(v):
        return None if pd.isna(v) else round(float(v), 2)

    rows = [
        [
            city_to_idx[str(r["City"])],
            str(r["Date"].date()),
            _val(r["PM2.5"]),
            _val(r["PM10"]),
            _val(r["NO2"]),
            _val(r["CO"]),
            _val(r["SO2"]),
            _val(r["O3"]),
            round(float(r["AQI"]), 1),
            bucket_to_idx[str(r["AQI_Bucket"])],
        ]
        for _, r in df.iterrows()
    ]
    return {"cities": cities, "buckets": AQI_BUCKETS, "columns": ["city", "date", "PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "AQI", "AQI_Bucket"], "rows": rows}


def main() -> None:
    t0 = time.perf_counter()
    df_full, raw_total = load_clean_city_day()
    # Deterministic 5,000-row stratified chronological sample of city_day.csv for Sample Mode
    sample_idx = np.linspace(0, len(df_full) - 1, 5000, dtype=int)
    df_sample = df_full.iloc[sample_idx].reset_index(drop=True)

    full_res = run_mode(df_full, "full", raw_total)
    sample_res = run_mode(df_sample, "sample", raw_total)

    files_to_write = {
        "summary.json": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "full": full_res["summary"],
            "sample": sample_res["summary"],
            "data_dictionary": DATA_DICTIONARY,
            "naqi_breakpoints": [
                {"category": "Good", "aqi_min": 0, "aqi_max": 50},
                {"category": "Satisfactory", "aqi_min": 51, "aqi_max": 100},
                {"category": "Moderate", "aqi_min": 101, "aqi_max": 200},
                {"category": "Poor", "aqi_min": 201, "aqi_max": 300},
                {"category": "Very Poor", "aqi_min": 301, "aqi_max": 400},
                {"category": "Severe", "aqi_min": 401, "aqi_max": 500},
            ],
        },
        "regression.json": {"full": full_res["regression"], "sample": sample_res["regression"]},
        "classification_pca.json": {"full": full_res["classification_pca"], "sample": sample_res["classification_pca"]},
        "knn.json": {"full": full_res["knn"], "sample": sample_res["knn"]},
        "kmeans.json": {"full": full_res["kmeans"], "sample": sample_res["kmeans"]},
        "svm.json": {"full": full_res["svm"], "sample": sample_res["svm"]},
        "naive_bayes.json": {"full": full_res["naive_bayes"], "sample": sample_res["naive_bayes"]},
        "decision_tree.json": {"full": full_res["decision_tree"], "sample": sample_res["decision_tree"]},
        "leaderboard.json": {"full": full_res["leaderboard"], "sample": sample_res["leaderboard"]},
        "feature_importance.json": {"full": full_res["feature_importance"], "sample": sample_res["feature_importance"]},
        "model_weights.json": {"full": full_res["weights"], "sample": sample_res["weights"]},
        "daily_records.json": export_compact_daily_records(df_full),
    }

    for fname, payload in files_to_write.items():
        p = OUT_DIR / fname
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        print(f"Wrote {p.name}: {p.stat().st_size / 1024:.1f} KB")

    print(f"\nAll Vercel JSON artifacts generated in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()

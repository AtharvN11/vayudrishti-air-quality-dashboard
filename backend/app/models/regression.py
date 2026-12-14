"""Assignments 1A (Simple Linear Regression), 1B (Polynomial Regression), and 5B (SVR)."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from ..config import RANDOM_SEED
from ..preprocessing import PreparedDatasetBundle


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def run_regression_suite(
    bundle: PreparedDatasetBundle,
    feature_1a: str = "PM2_5",
    target_col: str = "Target_Next_PM2_5",
    selected_station: str | None = None,
    selected_timestamp: str | None = None,
) -> dict:
    """Execute Assignment 1A, 1B, and 5B on chronological train/val/test splits."""
    train_df = bundle.reg_train_df
    val_df = bundle.reg_val_df
    test_df = bundle.reg_test_df

    if target_col not in ("Target_Next_PM2_5", "Target_Next_AQI"):
        target_col = "Target_Next_PM2_5"
    if feature_1a not in bundle.feature_cols_reg:
        feature_1a = "PM2_5"

    # ── Assignment 1A: Simple Linear Regression (single feature -> next-hour target) ──
    imp_1a = SimpleImputer(strategy="median")
    X_tr_1a = imp_1a.fit_transform(train_df[[feature_1a]])
    X_val_1a = imp_1a.transform(val_df[[feature_1a]])
    X_te_1a = imp_1a.transform(test_df[[feature_1a]])

    y_tr = train_df[target_col].to_numpy(dtype=float)
    y_val = val_df[target_col].to_numpy(dtype=float)
    y_te = test_df[target_col].to_numpy(dtype=float)

    lr_1a = LinearRegression()
    lr_1a.fit(X_tr_1a, y_tr)
    y_tr_pred_1a = lr_1a.predict(X_tr_1a)
    y_te_pred_1a = lr_1a.predict(X_te_1a)

    # TimeSeriesSplit 5-fold CV on train+val for 1A
    dev_df = pd.concat([train_df, val_df], ignore_index=True).sort_values("Timestamp")
    tscv = TimeSeriesSplit(n_splits=5)
    cv_1a = cross_val_score(
        make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
        dev_df[[feature_1a]],
        dev_df[target_col].to_numpy(dtype=float),
        cv=tscv,
        scoring="r2",
    )

    # Scatter + regression line (sampled cleanly for fast chart rendering)
    rng = np.random.default_rng(RANDOM_SEED)
    n_scatter = min(450, len(X_te_1a))
    idx_s = np.sort(rng.choice(len(X_te_1a), size=n_scatter, replace=False))
    x_min, x_max = float(np.min(X_tr_1a)), float(np.max(X_tr_1a))
    line_x = np.linspace(float(np.min(X_te_1a)), float(np.max(X_te_1a)), 80)
    line_y = lr_1a.predict(line_x.reshape(-1, 1))

    # Prediction for selected station and timestamp (or latest test observation of station)
    station_pool = bundle.df_engineered
    if selected_station and selected_station in station_pool["Station"].values:
        st_rows = station_pool[station_pool["Station"] == selected_station]
    else:
        st_rows = station_pool[station_pool["Station"] == test_df["Station"].iloc[0]]

    if selected_timestamp:
        target_ts = pd.to_datetime(selected_timestamp, errors="coerce")
        if pd.notna(target_ts):
            diffs = (st_rows["Timestamp"] - target_ts).abs()
            row_idx = diffs.idxmin()
            chosen_row = st_rows.loc[[row_idx]]
        else:
            chosen_row = st_rows.iloc[[-1]]
    else:
        chosen_row = st_rows.iloc[[-1]]

    chosen_x_val = float(imp_1a.transform(chosen_row[[feature_1a]])[0, 0])
    chosen_pred = float(lr_1a.predict([[chosen_x_val]])[0])
    chosen_actual = float(chosen_row[target_col].iloc[0])
    pred_type = "Interpolation" if x_min <= chosen_x_val <= x_max else "Extrapolation"

    actual_vs_pred_sample = [
        {
            "timestamp": str(test_df["Timestamp"].iloc[i]),
            "station": str(test_df["Station"].iloc[i]),
            "city": str(test_df["City"].iloc[i]),
            "feature_value": round(float(X_te_1a[i, 0]), 3),
            "actual": round(float(y_te[i]), 3),
            "predicted": round(float(y_te_pred_1a[i]), 3),
            "error": round(float(y_te[i] - y_te_pred_1a[i]), 3),
        }
        for i in idx_s[:25]
    ]

    metrics_1a_train = _reg_metrics(y_tr, y_tr_pred_1a)
    metrics_1a_test = _reg_metrics(y_te, y_te_pred_1a)

    assignment_1a = {
        "assignment": "1A",
        "title": "Simple Linear Regression",
        "feature": feature_1a,
        "target": target_col,
        "slope": float(lr_1a.coef_[0]),
        "intercept": float(lr_1a.intercept_),
        "train_metrics": metrics_1a_train,
        "test_metrics": metrics_1a_test,
        "cv_r2_scores": [round(float(v), 4) for v in cv_1a],
        "cv_r2_mean": float(np.mean(cv_1a)),
        "scatter": {
            "x": [round(float(X_te_1a[i, 0]), 3) for i in idx_s],
            "y_actual": [round(float(y_te[i]), 3) for i in idx_s],
            "y_pred": [round(float(y_te_pred_1a[i]), 3) for i in idx_s],
            "line_x": [round(float(v), 3) for v in line_x],
            "line_y": [round(float(v), 3) for v in line_y],
        },
        "actual_vs_predicted_sample": actual_vs_pred_sample,
        "station_prediction": {
            "station": str(chosen_row["Station"].iloc[0]),
            "city": str(chosen_row["City"].iloc[0]),
            "timestamp": str(chosen_row["Timestamp"].iloc[0]),
            "feature_name": feature_1a,
            "feature_value": round(chosen_x_val, 3),
            "predicted_next_hour": round(chosen_pred, 3),
            "actual_next_hour": round(chosen_actual, 3),
            "absolute_error": round(abs(chosen_actual - chosen_pred), 3),
            "prediction_type": pred_type,
            "train_feature_range": [round(x_min, 2), round(x_max, 2)],
        },
        "preprocessing": f"Median Imputer (train-only) -> LinearRegression on [{feature_1a}] -> Chronological 70/15/15 split",
    }

    # ── Assignment 1B: Polynomial Regression (Degrees 2, 3, 4) ──
    poly_comparison = []
    curve_x = np.linspace(float(np.percentile(X_tr_1a, 1)), float(np.percentile(X_tr_1a, 99)), 120)
    poly_curves: dict[str, list[float]] = {"x": [round(float(v), 3) for v in curve_x]}
    poly_models: dict[int, object] = {}

    for deg in (2, 3, 4):
        pipe = make_pipeline(
            PolynomialFeatures(degree=deg, include_bias=False),
            StandardScaler(),
            LinearRegression(),
        )
        pipe.fit(X_tr_1a, y_tr)
        poly_models[deg] = pipe
        pred_tr = pipe.predict(X_tr_1a)
        pred_te = pipe.predict(X_te_1a)
        m_tr = _reg_metrics(y_tr, pred_tr)
        m_te = _reg_metrics(y_te, pred_te)
        poly_curves[f"degree_{deg}"] = [round(float(v), 3) for v in pipe.predict(curve_x.reshape(-1, 1))]
        poly_comparison.append(
            {
                "degree": deg,
                "train_r2": m_tr["r2"],
                "test_r2": m_te["r2"],
                "train_mse": m_tr["mse"],
                "test_mse": m_te["mse"],
                "test_rmse": m_te["rmse"],
                "test_mae": m_te["mae"],
                "generalization_gap_r2": float(m_tr["r2"] - m_te["r2"]),
            }
        )

    best_poly = max(poly_comparison, key=lambda r: r["test_r2"])
    overfit_note = (
        f"Degree {best_poly['degree']} achieves the highest test R² ({best_poly['test_r2']:.4f}) "
        f"and lowest test MSE ({best_poly['test_mse']:.2f}). "
    )
    deg4 = next(r for r in poly_comparison if r["degree"] == 4)
    if deg4["generalization_gap_r2"] > best_poly["generalization_gap_r2"] + 0.005:
        overfit_note += "Degree 4 exhibits a larger train-test gap, illustrating higher polynomial variance."
    else:
        overfit_note += "Higher degrees yield marginal gains over degree 2/3, showing near-linear persistence in hourly pollutant dynamics."

    assignment_1b = {
        "assignment": "1B",
        "title": "Polynomial Regression (Degrees 2, 3, 4)",
        "feature": feature_1a,
        "target": target_col,
        "comparison": poly_comparison,
        "curves": poly_curves,
        "scatter_points": {
            "x": assignment_1a["scatter"]["x"],
            "y_actual": assignment_1a["scatter"]["y_actual"],
        },
        "best_degree": best_poly["degree"],
        "overfitting_analysis": overfit_note,
        "preprocessing": f"Median Imputer (train-only) -> PolynomialFeatures(deg=2,3,4) -> StandardScaler -> LinearRegression",
    }

    # ── Assignment 5B: Support Vector Regression (Linear, Poly, RBF) ──
    reg_feats = bundle.feature_cols_reg
    imp_5b = SimpleImputer(strategy="median")
    X_tr_all = imp_5b.fit_transform(train_df[reg_feats])
    X_val_all = imp_5b.transform(val_df[reg_feats])
    X_te_all = imp_5b.transform(test_df[reg_feats])

    x_scaler = StandardScaler()
    X_tr_sc = x_scaler.fit_transform(X_tr_all)
    X_val_sc = x_scaler.transform(X_val_all)
    X_te_sc = x_scaler.transform(X_te_all)

    y_scaler = StandardScaler()
    y_tr_sc = y_scaler.fit_transform(y_tr.reshape(-1, 1)).ravel()

    # Deterministic subsample for multi-kernel SVR sweep so training stays fast & responsive
    n_svr_train = min(1800, len(X_tr_sc))
    svr_idx = rng.choice(len(X_tr_sc), size=n_svr_train, replace=False)
    X_svr_tr = X_tr_sc[svr_idx]
    y_svr_tr = y_tr_sc[svr_idx]

    n_svr_val = min(1000, len(X_val_sc))
    val_idx = rng.choice(len(X_val_sc), size=n_svr_val, replace=False)
    X_svr_val = X_val_sc[val_idx]
    y_svr_val = y_val[val_idx]

    svr_configs = [
        ("linear", 0.1, "scale"),
        ("linear", 1.0, "scale"),
        ("poly", 0.1, 0.05),
        ("poly", 1.0, 0.05),
        ("rbf", 0.1, 0.05),
        ("rbf", 1.0, "scale"),
        ("rbf", 5.0, 0.05),
    ]
    svr_results = []
    for kernel, c_val, gamma_val in svr_configs:
        t0 = time.perf_counter()
        svr = SVR(kernel=kernel, C=c_val, gamma=gamma_val, cache_size=400)
        svr.fit(X_svr_tr, y_svr_tr)
        elapsed = time.perf_counter() - t0

        val_pred_sc = svr.predict(X_svr_val)
        val_pred = y_scaler.inverse_transform(val_pred_sc.reshape(-1, 1)).ravel()
        m_val = _reg_metrics(y_svr_val, val_pred)
        svr_results.append(
            {
                "kernel": kernel,
                "C": c_val,
                "gamma": str(gamma_val),
                "val_r2": m_val["r2"],
                "val_rmse": m_val["rmse"],
                "val_mae": m_val["mae"],
                "training_time_sec": round(elapsed, 4),
            }
        )

    best_svr_cfg = max(svr_results, key=lambda r: r["val_r2"])
    best_gamma = best_svr_cfg["gamma"]
    gamma_arg: str | float = "scale" if best_gamma == "scale" else float(best_gamma)

    # Train final best SVR on dev (train+val) up to 3500 chronological points and evaluate on test set
    X_dev_sc = np.vstack([X_tr_sc, X_val_sc])
    y_dev = np.concatenate([y_tr, y_val])
    final_x_scaler = StandardScaler()
    X_dev_all = np.vstack([X_tr_all, X_val_all])
    X_dev_final = final_x_scaler.fit_transform(X_dev_all)
    X_te_final = final_x_scaler.transform(X_te_all)

    final_y_scaler = StandardScaler()
    y_dev_sc = final_y_scaler.fit_transform(y_dev.reshape(-1, 1)).ravel()

    n_final_tr = min(3500, len(X_dev_final))
    X_final_tr = X_dev_final[-n_final_tr:]
    y_final_tr = y_dev_sc[-n_final_tr:]

    t0 = time.perf_counter()
    final_svr = SVR(kernel=best_svr_cfg["kernel"], C=best_svr_cfg["C"], gamma=gamma_arg, cache_size=500)
    final_svr.fit(X_final_tr, y_final_tr)
    final_svr_time = time.perf_counter() - t0

    te_pred_sc = final_svr.predict(X_te_final)
    te_pred = final_y_scaler.inverse_transform(te_pred_sc.reshape(-1, 1)).ravel()
    svr_test_metrics = _reg_metrics(y_te, te_pred)

    # Sample actual vs predicted and residuals for plotting
    residuals = y_te - te_pred
    n_pts = min(400, len(y_te))
    pts_idx = np.sort(rng.choice(len(y_te), size=n_pts, replace=False))

    # Multi-feature Linear Regression benchmark (for Leaderboard completeness)
    multi_lr = LinearRegression()
    multi_lr.fit(X_tr_sc, y_tr)
    multi_lr_pred = multi_lr.predict(X_te_sc)
    multi_lr_metrics = _reg_metrics(y_te, multi_lr_pred)
    cv_multi_lr = cross_val_score(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
        dev_df[reg_feats],
        dev_df[target_col].to_numpy(dtype=float),
        cv=tscv,
        scoring="r2",
    )

    assignment_5b = {
        "assignment": "5B",
        "title": "Support Vector Regression (SVR)",
        "target": target_col,
        "n_features": len(reg_feats),
        "train_sample_size": int(n_svr_train),
        "final_train_size": int(n_final_tr),
        "grid_results": svr_results,
        "best_config": {
            "kernel": best_svr_cfg["kernel"],
            "C": best_svr_cfg["C"],
            "gamma": best_svr_cfg["gamma"],
        },
        "test_metrics": svr_test_metrics,
        "final_training_time_sec": round(final_svr_time, 4),
        "actual_vs_predicted": {
            "actual": [round(float(y_te[i]), 3) for i in pts_idx],
            "predicted": [round(float(te_pred[i]), 3) for i in pts_idx],
            "residuals": [round(float(residuals[i]), 3) for i in pts_idx],
        },
        "preprocessing": "Median Imputer (train-only) -> StandardScaler(X & y, train-only) -> SVR(linear/poly/rbf) -> Inverse-transform predictions",
    }

    regression_leaderboard = [
        {
            "model": f"Simple Linear Regression (1A: {feature_1a})",
            "assignment": "1A",
            "r2": metrics_1a_test["r2"],
            "rmse": metrics_1a_test["rmse"],
            "mae": metrics_1a_test["mae"],
            "mse": metrics_1a_test["mse"],
            "cv_r2_mean": float(np.mean(cv_1a)),
        },
        {
            "model": f"Polynomial Regression (1B: Deg {best_poly['degree']} on {feature_1a})",
            "assignment": "1B",
            "r2": best_poly["test_r2"],
            "rmse": best_poly["test_rmse"],
            "mae": best_poly["test_mae"],
            "mse": best_poly["test_mse"],
            "cv_r2_mean": None,
        },
        {
            "model": f"Support Vector Regression (5B: {best_svr_cfg['kernel'].upper()}, C={best_svr_cfg['C']})",
            "assignment": "5B",
            "r2": svr_test_metrics["r2"],
            "rmse": svr_test_metrics["rmse"],
            "mae": svr_test_metrics["mae"],
            "mse": svr_test_metrics["mse"],
            "cv_r2_mean": None,
        },
        {
            "model": "Multi-Feature Linear Regression (All Pollutants+Lags)",
            "assignment": "Baseline",
            "r2": multi_lr_metrics["r2"],
            "rmse": multi_lr_metrics["rmse"],
            "mae": multi_lr_metrics["mae"],
            "mse": multi_lr_metrics["mse"],
            "cv_r2_mean": float(np.mean(cv_multi_lr)),
        },
    ]

    artifacts = {
        "lr_1a": lr_1a,
        "imp_1a": imp_1a,
        "poly_best": poly_models[best_poly["degree"]],
        "svr_best": final_svr,
        "svr_x_scaler": final_x_scaler,
        "svr_y_scaler": final_y_scaler,
        "imp_5b": imp_5b,
        "multi_lr": multi_lr,
        "multi_lr_scaler": x_scaler,
        "feature_1a": feature_1a,
        "target_col": target_col,
        "reg_feats": reg_feats,
    }

    return {
        "assignment_1a": assignment_1a,
        "assignment_1b": assignment_1b,
        "assignment_5b": assignment_5b,
        "regression_leaderboard": regression_leaderboard,
        "artifacts": artifacts,
    }

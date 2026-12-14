"""Unified ML pipeline orchestrator, model persistence, analytics, prediction, and export."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import (
    AQI_CATEGORIES,
    DATA_DICTIONARY,
    DATA_FULL_DIR,
    POLLUTANT_COLS,
    RANDOM_SEED,
    SAVED_MODELS_DIR,
    WEATHER_COLS,
)
from .data_loader import ModeType, find_full_dataset_files, load_dataset
from .models.classification import (
    run_decision_tree_suite,
    run_logistic_and_pca_suite,
    run_naive_bayes_suite,
    run_svm_suite,
)
from .models.clustering import run_clustering_suite
from .models.knn import run_knn_suite
from .models.regression import run_regression_suite
from .preprocessing import PreparedDatasetBundle, prepare_ml_bundle


class VayuDrishtiEngine:
    """Manages dataset state, trained models, cached results, and interactive re-training."""

    def __init__(self) -> None:
        self._bundles: dict[ModeType, PreparedDatasetBundle] = {}
        self._meta: dict[ModeType, dict] = {}
        self._results: dict[ModeType, dict[str, Any]] = {}
        self._artifacts: dict[ModeType, dict[str, Any]] = {}

    def _mode_dir(self, mode: ModeType) -> Path:
        d = SAVED_MODELS_DIR / mode
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_mode_status(self) -> dict:
        full_files = find_full_dataset_files()
        return {
            "full_dataset_available": len(full_files) > 0,
            "full_dataset_dir": str(DATA_FULL_DIR),
            "full_files": [f.name for f in full_files],
            "loaded_modes": list(self._bundles.keys()),
        }

    def ensure_data_loaded(self, mode: ModeType = "sample", force_refresh: bool = False) -> PreparedDatasetBundle:
        if mode not in self._bundles or force_refresh:
            raw_df, meta = load_dataset(mode=mode, force_refresh=force_refresh)
            bundle = prepare_ml_bundle(raw_df)
            self._bundles[mode] = bundle
            self._meta[mode] = meta
            self._results.setdefault(mode, {})
            self._artifacts.setdefault(mode, {})
        return self._bundles[mode]

    def _save_result_json(self, mode: ModeType, key: str, payload: dict) -> None:
        p = self._mode_dir(mode) / f"{key}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)

    def _load_result_json(self, mode: ModeType, key: str) -> dict | None:
        p = self._mode_dir(mode) / f"{key}.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _filter_df(
        self,
        df: pd.DataFrame,
        city: str | None = None,
        station: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        search: str | None = None,
    ) -> pd.DataFrame:
        sub = df
        if city and city.lower() != "all":
            sub = sub[sub["City"] == city]
        if station and station.lower() != "all":
            sub = sub[sub["Station"] == station]
        if start_date:
            s_dt = pd.to_datetime(start_date, errors="coerce")
            if pd.notna(s_dt):
                sub = sub[sub["Timestamp"] >= s_dt]
        if end_date:
            e_dt = pd.to_datetime(end_date, errors="coerce")
            if pd.notna(e_dt):
                sub = sub[sub["Timestamp"] <= e_dt + pd.Timedelta(days=1)]
        if search and search.strip():
            q = search.strip().lower()
            mask = (
                sub["City"].astype(str).str.lower().str.contains(q, na=False)
                | sub["Station"].astype(str).str.lower().str.contains(q, na=False)
                | sub["State"].astype(str).str.lower().str.contains(q, na=False)
                | sub["AQI_Category"].astype(str).str.lower().str.contains(q, na=False)
            )
            sub = sub[mask]
        return sub

    def get_dataset_summary(
        self,
        mode: ModeType = "sample",
        city: str | None = None,
        station: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict:
        bundle = self.ensure_data_loaded(mode)
        df_all = bundle.df_engineered
        df = self._filter_df(df_all, city=city, station=station, start_date=start_date, end_date=end_date)
        if len(df) == 0:
            df = df_all

        # Category distribution
        vc = df["AQI_Category"].value_counts()
        cat_dist = [{"category": c, "count": int(vc.get(c, 0))} for c in AQI_CATEGORIES]

        # City-wise AQI summary
        city_stats = (
            df.groupby("City", as_index=False)
            .agg(
                avg_aqi=("AQI", "mean"),
                max_aqi=("AQI", "max"),
                avg_pm25=("PM2_5", "mean"),
                avg_pm10=("PM10", "mean"),
                records=("AQI", "count"),
            )
            .sort_values("avg_aqi", ascending=False)
        )
        city_comparison = [
            {
                "city": str(r["City"]),
                "avg_aqi": round(float(r["avg_aqi"]), 2),
                "max_aqi": round(float(r["max_aqi"]), 2),
                "avg_pm25": round(float(r["avg_pm25"]), 2),
                "avg_pm10": round(float(r["avg_pm10"]), 2),
                "records": int(r["records"]),
            }
            for _, r in city_stats.iterrows()
        ]

        # Station Geo Map data
        st_stats = (
            df.groupby(["Station", "City", "State", "Latitude", "Longitude"], as_index=False)
            .agg(
                avg_aqi=("AQI", "mean"),
                latest_aqi=("AQI", "last"),
                avg_pm25=("PM2_5", "mean"),
                avg_pm10=("PM10", "mean"),
                records=("AQI", "count"),
                dominant_category=("AQI_Category", lambda s: str(s.mode().iloc[0]) if len(s) else "Moderate"),
            )
        )
        stations_geo = [
            {
                "station": str(r["Station"]),
                "city": str(r["City"]),
                "state": str(r["State"]),
                "latitude": round(float(r["Latitude"]), 4),
                "longitude": round(float(r["Longitude"]), 4),
                "avg_aqi": round(float(r["avg_aqi"]), 2),
                "latest_aqi": round(float(r["latest_aqi"]), 2),
                "avg_pm25": round(float(r["avg_pm25"]), 2),
                "avg_pm10": round(float(r["avg_pm10"]), 2),
                "records": int(r["records"]),
                "category": str(r["dominant_category"]),
            }
            for _, r in st_stats.iterrows()
        ]

        # Correlation heatmap over available non-constant pollutants & weather + AQI
        corr_candidates = ["PM2_5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Temperature", "Humidity", "Wind_Speed", "AQI"]
        corr_cols = [c for c in corr_candidates if c in df.columns and df[c].notna().any() and df[c].nunique(dropna=True) > 1]
        corr_mat = df[corr_cols].corr().fillna(0.0).round(3)

        # Latest reading for selected city/station
        latest_row = df.sort_values("Timestamp").iloc[-1]
        avail_pollutants = [c for c in POLLUTANT_COLS if c in df.columns and df[c].notna().any()]
        avail_weather = [c for c in WEATHER_COLS if c in df.columns and df[c].notna().any()]

        return {
            "mode": mode,
            "mode_meta": self._meta.get(mode, {}),
            "total_records": int(len(df)),
            "unfiltered_records": int(len(df_all)),
            "n_cities": int(df["City"].nunique()),
            "n_stations": int(df["Station"].nunique()),
            "n_states": int(df["State"].nunique()),
            "n_pollutants": len(avail_pollutants),
            "n_weather_features": len(avail_weather),
            "cities": sorted(df_all["City"].unique().tolist()),
            "stations": sorted(df_all["Station"].unique().tolist()),
            "date_min": str(df_all["Timestamp"].min().date()),
            "date_max": str(df_all["Timestamp"].max().date()),
            "pollutant_columns": avail_pollutants,
            "weather_columns": avail_weather,
            "current_aqi": round(float(latest_row["AQI"]), 1),
            "current_aqi_category": str(latest_row["AQI_Category"]),
            "current_city": str(latest_row["City"]),
            "current_station": str(latest_row["Station"]),
            "avg_aqi": round(float(df["AQI"].mean()), 2),
            "avg_pm25": round(float(df["PM2_5"].mean()), 2),
            "avg_pm10": round(float(df["PM10"].mean()), 2),
            "category_distribution": cat_dist,
            "city_comparison": city_comparison,
            "stations_geo": stations_geo,
            "correlation_matrix": {
                "columns": corr_cols,
                "values": corr_mat.values.tolist(),
            },
            "preprocessing_pipeline": bundle.preprocessing_spec,
        }

    def get_dataset_preview(
        self,
        mode: ModeType = "sample",
        city: str | None = None,
        station: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict:
        bundle = self.ensure_data_loaded(mode)
        df = self._filter_df(bundle.df_engineered, city=city, station=station, start_date=start_date, end_date=end_date, search=search)
        total = len(df)
        page = df.sort_values("Timestamp", ascending=False).iloc[offset : offset + limit].copy()
        page["Timestamp"] = page["Timestamp"].astype(str)

        display_cols = [
            "Timestamp", "State", "City", "Station", "PM2_5", "PM10", "NO2", "SO2", "CO", "O3",
            "Temperature", "Humidity", "Wind_Speed", "Rainfall", "AQI", "AQI_Category", "Target_Next_AQI_Category",
        ]
        cols = [c for c in display_cols if c in page.columns]
        records = json.loads(page[cols].to_json(orient="records"))

        # Summary stats for numeric pollutants
        stats_cols = [c for c in POLLUTANT_COLS + WEATHER_COLS + ["AQI"] if c in df.columns and df[c].notna().any()]
        desc = df[stats_cols].describe().T.reset_index().rename(columns={"index": "column"})
        summary_stats = [
            {
                "column": str(r["column"]),
                "count": int(r["count"]),
                "mean": round(float(r["mean"]), 3),
                "std": round(float(r["std"]), 3),
                "min": round(float(r["min"]), 3),
                "median": round(float(r["50%"]), 3),
                "max": round(float(r["max"]), 3),
                "missing_count": int(df[r["column"]].isna().sum()),
            }
            for _, r in desc.iterrows()
        ]

        return {
            "mode": mode,
            "total_matching": int(total),
            "limit": limit,
            "offset": offset,
            "columns": cols,
            "rows": records,
            "summary_stats": summary_stats,
        }

    def get_trends(
        self,
        mode: ModeType = "sample",
        city: str | None = None,
        station: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        pollutant: str = "PM2_5",
    ) -> dict:
        bundle = self.ensure_data_loaded(mode)
        df = self._filter_df(bundle.df_engineered, city=city, station=station, start_date=start_date, end_date=end_date)
        if len(df) == 0:
            df = bundle.df_engineered

        if pollutant not in POLLUTANT_COLS + WEATHER_COLS + ["AQI"]:
            pollutant = "PM2_5"

        # Aggregate hourly (or 6-hourly if range > 60 days) for clean trend curves
        span_days = (df["Timestamp"].max() - df["Timestamp"].min()).days
        freq = "D" if span_days > 90 else ("6h" if span_days > 21 else "h")
        trend_cols = list(dict.fromkeys(["AQI", "PM2_5", "PM10", "NO2", "O3", pollutant]))
        df_idx = df.set_index("Timestamp")
        agg = (
            df_idx[trend_cols]
            .resample(freq)
            .mean()
            .dropna(how="all")
            .reset_index()
        )
        # Diurnal profile (by hour of day 0..23)
        diurnal = (
            df.assign(Hour=df["Timestamp"].dt.hour)
            .groupby("Hour", as_index=False)[["AQI", "PM2_5", "PM10", "NO2", "O3"]]
            .mean()
        )

        return {
            "mode": mode,
            "frequency": freq,
            "selected_pollutant": pollutant,
            "time_series": [
                {
                    "timestamp": str(r["Timestamp"]),
                    "aqi": round(float(r["AQI"]), 2) if pd.notna(r["AQI"]) else None,
                    "pm25": round(float(r["PM2_5"]), 2) if pd.notna(r["PM2_5"]) else None,
                    "pm10": round(float(r["PM10"]), 2) if pd.notna(r["PM10"]) else None,
                    "no2": round(float(r["NO2"]), 2) if pd.notna(r["NO2"]) else None,
                    "o3": round(float(r["O3"]), 2) if pd.notna(r["O3"]) else None,
                    "selected": round(float(r[pollutant]), 2) if pd.notna(r[pollutant]) else None,
                }
                for _, r in agg.iterrows()
            ],
            "diurnal_profile": [
                {
                    "hour": int(r["Hour"]),
                    "aqi": round(float(r["AQI"]), 2),
                    "pm25": round(float(r["PM2_5"]), 2),
                    "pm10": round(float(r["PM10"]), 2),
                    "no2": round(float(r["NO2"]), 2),
                    "o3": round(float(r["O3"]), 2),
                }
                for _, r in diurnal.iterrows()
            ],
        }

    def train_regression(
        self,
        mode: ModeType = "sample",
        feature_1a: str = "PM2_5",
        target_col: str = "Target_Next_PM2_5",
        selected_station: str | None = None,
        selected_timestamp: str | None = None,
        force_retrain: bool = False,
    ) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "regression"
        is_default = (feature_1a == "PM2_5" and target_col == "Target_Next_PM2_5" and not selected_station and not selected_timestamp)
        if not force_retrain and is_default:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached and (self._mode_dir(mode) / "regression_artifacts.joblib").exists():
                arts = joblib.load(self._mode_dir(mode) / "regression_artifacts.joblib")
                if arts.get("reg_feats") == bundle.feature_cols_reg:
                    self._results[mode][cache_key] = cached
                    self._artifacts[mode]["regression"] = arts
                    return cached

        res = run_regression_suite(
            bundle,
            feature_1a=feature_1a,
            target_col=target_col,
            selected_station=selected_station,
            selected_timestamp=selected_timestamp,
        )
        artifacts = res.pop("artifacts")
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        self._artifacts[mode]["regression"] = artifacts
        if is_default:
            self._save_result_json(mode, cache_key, res)
            joblib.dump(artifacts, self._mode_dir(mode) / "regression_artifacts.joblib")
        return res

    def train_classification(self, mode: ModeType = "sample", force_retrain: bool = False) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "classification_pca"
        if not force_retrain:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached and (self._mode_dir(mode) / "classification_pca_artifacts.joblib").exists():
                arts = joblib.load(self._mode_dir(mode) / "classification_pca_artifacts.joblib")
                if getattr(arts.get("lr_2a"), "n_features_in_", None) == len(bundle.feature_cols_clf):
                    self._results[mode][cache_key] = cached
                    self._artifacts[mode]["classification_pca"] = arts
                    return cached

        res = run_logistic_and_pca_suite(bundle)
        artifacts = res.pop("artifacts")
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        self._artifacts[mode]["classification_pca"] = artifacts
        self._save_result_json(mode, cache_key, res)
        joblib.dump(artifacts, self._mode_dir(mode) / "classification_pca_artifacts.joblib")
        return res

    def train_knn(self, mode: ModeType = "sample", force_retrain: bool = False) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "knn"
        if not force_retrain:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached:
                self._results[mode][cache_key] = cached
                return cached

        res = run_knn_suite(bundle)
        artifacts = res.pop("artifacts")
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        self._artifacts[mode]["knn"] = artifacts
        self._save_result_json(mode, cache_key, res)
        joblib.dump(artifacts, self._mode_dir(mode) / "knn_artifacts.joblib")
        return res

    def train_svm(self, mode: ModeType = "sample", force_retrain: bool = False) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "svm"
        if not force_retrain:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached:
                self._results[mode][cache_key] = cached
                return cached

        res = run_svm_suite(bundle)
        artifacts = res.pop("artifacts")
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        self._artifacts[mode]["svm"] = artifacts
        self._save_result_json(mode, cache_key, res)
        joblib.dump(artifacts, self._mode_dir(mode) / "svm_artifacts.joblib")
        return res

    def train_naive_bayes(self, mode: ModeType = "sample", force_retrain: bool = False) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "naive_bayes"
        if not force_retrain:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached:
                self._results[mode][cache_key] = cached
                return cached

        res = run_naive_bayes_suite(bundle)
        artifacts = res.pop("artifacts")
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        self._artifacts[mode]["naive_bayes"] = artifacts
        self._save_result_json(mode, cache_key, res)
        joblib.dump(artifacts, self._mode_dir(mode) / "nb_artifacts.joblib")
        return res

    def train_decision_tree(self, mode: ModeType = "sample", force_retrain: bool = False) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "decision_tree"
        if not force_retrain:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached and (self._mode_dir(mode) / "dt_artifacts.joblib").exists():
                arts = joblib.load(self._mode_dir(mode) / "dt_artifacts.joblib")
                if getattr(arts.get("tuned_dt"), "n_features_in_", None) == len(bundle.feature_cols_clf):
                    self._results[mode][cache_key] = cached
                    self._artifacts[mode]["decision_tree"] = arts
                    return cached

        res = run_decision_tree_suite(bundle)
        artifacts = res.pop("artifacts")
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        self._artifacts[mode]["decision_tree"] = artifacts
        self._save_result_json(mode, cache_key, res)
        joblib.dump(artifacts, self._mode_dir(mode) / "dt_artifacts.joblib")
        return res

    def train_kmeans(
        self,
        mode: ModeType = "sample",
        feature_x: str = "PM2_5",
        feature_y: str = "PM10",
        scratch_k: int = 3,
        elbow_k_override: int | None = None,
        force_retrain: bool = False,
    ) -> dict:
        bundle = self.ensure_data_loaded(mode)
        cache_key = "kmeans"
        is_default = (feature_x == "PM2_5" and feature_y == "PM10" and scratch_k == 3 and elbow_k_override is None)
        if not force_retrain and is_default:
            if cache_key in self._results.get(mode, {}):
                return self._results[mode][cache_key]
            cached = self._load_result_json(mode, cache_key)
            if cached:
                self._results[mode][cache_key] = cached
                return cached

        res = run_clustering_suite(
            bundle,
            feature_x=feature_x,
            feature_y=feature_y,
            scratch_k=scratch_k,
            elbow_k_override=elbow_k_override,
        )
        res["mode"] = mode
        res["trained_at"] = datetime.now(timezone.utc).isoformat()
        self._results[mode][cache_key] = res
        if is_default:
            self._save_result_json(mode, cache_key, res)
        return res

    def train_all(self, mode: ModeType = "sample", force_retrain: bool = False) -> dict:
        self.ensure_data_loaded(mode, force_refresh=force_retrain)
        reg = self.train_regression(mode=mode, force_retrain=force_retrain)
        clf_pca = self.train_classification(mode=mode, force_retrain=force_retrain)
        knn = self.train_knn(mode=mode, force_retrain=force_retrain)
        svm = self.train_svm(mode=mode, force_retrain=force_retrain)
        nb = self.train_naive_bayes(mode=mode, force_retrain=force_retrain)
        dt = self.train_decision_tree(mode=mode, force_retrain=force_retrain)
        km = self.train_kmeans(mode=mode, force_retrain=force_retrain)
        return {
            "mode": mode,
            "status": "all_12_assignments_ready",
            "regression": reg,
            "classification_pca": clf_pca,
            "knn": knn,
            "svm": svm,
            "naive_bayes": nb,
            "decision_tree": dt,
            "kmeans": km,
        }

    def get_feature_importance(self, mode: ModeType = "sample") -> dict:
        bundle = self.ensure_data_loaded(mode)
        dt_res = self.train_decision_tree(mode)
        lr_res = self.train_classification(mode)
        df = bundle.df_engineered

        # Correlation of features with Target_Next_PM2_5 and Target_Next_AQI
        feats = [c for c in bundle.feature_cols_clf if c in df.columns]
        corrs = df[feats + ["Target_Next_PM2_5", "Target_Next_AQI"]].corr()
        corr_pm = [
            {
                "feature": f,
                "corr_next_pm25": round(float(corrs.loc[f, "Target_Next_PM2_5"]), 4),
                "corr_next_aqi": round(float(corrs.loc[f, "Target_Next_AQI"]), 4),
            }
            for f in feats
        ]
        corr_pm.sort(key=lambda r: abs(r["corr_next_aqi"]), reverse=True)

        return {
            "mode": mode,
            "decision_tree_importance": dt_res["assignment_6b"]["feature_importance"],
            "logistic_regression_importance": lr_res["assignment_2a"]["coefficient_importance"],
            "target_correlations": corr_pm,
        }

    def get_leaderboard(self, mode: ModeType = "sample") -> dict:
        reg = self.train_regression(mode)
        clf_pca = self.train_classification(mode)
        knn = self.train_knn(mode)
        svm = self.train_svm(mode)
        nb = self.train_naive_bayes(mode)
        dt = self.train_decision_tree(mode)

        a2a = clf_pca["assignment_2a"]
        a2b = clf_pca["assignment_2b"]
        a3a = knn["assignment_3a"]
        a3b = knn["assignment_3b"]
        a5a = svm["assignment_5a"]
        a6a = nb["assignment_6a"]
        a6b = dt["assignment_6b"]

        clf_rows = [
            {
                "model": "Logistic Regression (No PCA)",
                "assignment": "2A",
                "accuracy": a2a["metrics"]["accuracy"],
                "balanced_accuracy": a2a["metrics"]["balanced_accuracy"],
                "precision": a2a["metrics"]["precision_weighted"],
                "recall": a2a["metrics"]["recall_weighted"],
                "f1_score": a2a["metrics"]["f1_weighted"],
                "roc_auc": a2a["metrics"]["roc_auc"],
                "cv_f1_mean": a2a["cv_f1_mean"],
                "cv_f1_scores": a2a["cv_f1_scores"],
                "roc_curve": a2a["roc_curve"],
            },
            {
                "model": f"Logistic Regression (PCA n={a2b['selected_components']})",
                "assignment": "2B",
                "accuracy": a2b["metrics"]["accuracy"],
                "balanced_accuracy": a2b["metrics"]["balanced_accuracy"],
                "precision": a2b["metrics"]["precision_weighted"],
                "recall": a2b["metrics"]["recall_weighted"],
                "f1_score": a2b["metrics"]["f1_weighted"],
                "roc_auc": a2b["metrics"]["roc_auc"],
                "cv_f1_mean": a2b["cv_f1_mean"],
                "cv_f1_scores": a2b["cv_f1_scores"],
                "roc_curve": a2b["roc_curve"],
            },
            {
                "model": f"KNN Unscaled (K={a3a['best_config']['k']}, {a3a['best_config']['metric']})",
                "assignment": "3A",
                "accuracy": a3a["metrics"]["accuracy"],
                "balanced_accuracy": a3a["metrics"]["balanced_accuracy"],
                "precision": a3a["metrics"]["precision_weighted"],
                "recall": a3a["metrics"]["recall_weighted"],
                "f1_score": a3a["metrics"]["f1_weighted"],
                "roc_auc": None,
                "cv_f1_mean": None,
                "cv_f1_scores": None,
                "roc_curve": None,
            },
            {
                "model": f"KNN Scaled (K={a3b['best_config']['k']}, {a3b['best_config']['metric']})",
                "assignment": "3B",
                "accuracy": a3b["metrics"]["accuracy"],
                "balanced_accuracy": a3b["metrics"]["balanced_accuracy"],
                "precision": a3b["metrics"]["precision_weighted"],
                "recall": a3b["metrics"]["recall_weighted"],
                "f1_score": a3b["metrics"]["f1_weighted"],
                "roc_auc": None,
                "cv_f1_mean": None,
                "cv_f1_scores": None,
                "roc_curve": None,
            },
            {
                "model": f"SVM ({a5a['best_config']['kernel'].upper()}, C={a5a['best_config']['C']})",
                "assignment": "5A",
                "accuracy": a5a["metrics"]["accuracy"],
                "balanced_accuracy": a5a["metrics"]["balanced_accuracy"],
                "precision": a5a["metrics"]["precision_weighted"],
                "recall": a5a["metrics"]["recall_weighted"],
                "f1_score": a5a["metrics"]["f1_weighted"],
                "roc_auc": a5a["metrics"]["roc_auc"],
                "cv_f1_mean": a5a["cv_f1_mean"],
                "cv_f1_scores": a5a["cv_f1_scores"],
                "roc_curve": a5a["roc_curve"],
            },
            {
                "model": "Gaussian Naive Bayes",
                "assignment": "6A",
                "accuracy": a6a["metrics"]["accuracy"],
                "balanced_accuracy": a6a["metrics"]["balanced_accuracy"],
                "precision": a6a["metrics"]["precision_weighted"],
                "recall": a6a["metrics"]["recall_weighted"],
                "f1_score": a6a["metrics"]["f1_weighted"],
                "roc_auc": a6a["metrics"]["roc_auc"],
                "cv_f1_mean": a6a["cv_f1_mean"],
                "cv_f1_scores": a6a["cv_f1_scores"],
                "roc_curve": a6a["roc_curve"],
            },
            {
                "model": "Decision Tree (Tuned)",
                "assignment": "6B",
                "accuracy": a6b["metrics"]["accuracy"],
                "balanced_accuracy": a6b["metrics"]["balanced_accuracy"],
                "precision": a6b["metrics"]["precision_weighted"],
                "recall": a6b["metrics"]["recall_weighted"],
                "f1_score": a6b["metrics"]["f1_weighted"],
                "roc_auc": a6b["metrics"]["roc_auc"],
                "cv_f1_mean": a6b["cv_f1_mean"],
                "cv_f1_scores": a6b["cv_f1_scores"],
                "roc_curve": a6b["roc_curve"],
            },
        ]

        clf_rows.sort(key=lambda r: (r["f1_score"], r["accuracy"]), reverse=True)
        for idx, row in enumerate(clf_rows, start=1):
            row["rank"] = idx

        reg_rows = sorted(reg["regression_leaderboard"], key=lambda r: r["r2"], reverse=True)
        for idx, row in enumerate(reg_rows, start=1):
            row["rank"] = idx

        return {
            "mode": mode,
            "best_classification_model": clf_rows[0]["model"],
            "best_classification_f1": round(float(clf_rows[0]["f1_score"]), 4),
            "best_classification_accuracy": round(float(clf_rows[0]["accuracy"]), 4),
            "best_regression_model": reg_rows[0]["model"],
            "best_regression_r2": round(float(reg_rows[0]["r2"]), 4),
            "classification_leaderboard": clf_rows,
            "regression_leaderboard": reg_rows,
        }

    def predict_next_hour(self, mode: ModeType = "sample", payload: dict | None = None) -> dict:
        bundle = self.ensure_data_loaded(mode)
        self.train_regression(mode)
        self.train_classification(mode)
        self.train_decision_tree(mode)

        payload = payload or {}
        df = bundle.df_engineered

        # Start from the latest observation of the chosen station (or overall latest)
        station = payload.get("station")
        if station and station in df["Station"].values:
            base_row = df[df["Station"] == station].sort_values("Timestamp").iloc[-1].copy()
        else:
            base_row = df.sort_values("Timestamp").iloc[-1].copy()

        # Override with user-provided pollutant / weather inputs
        for col in POLLUTANT_COLS + WEATHER_COLS:
            if col in payload and payload[col] is not None and col in base_row.index:
                base_row[col] = float(payload[col])

        # Build feature vectors
        reg_arts = self._artifacts[mode]["regression"]
        reg_feats = reg_arts["reg_feats"]
        X_reg_row = pd.DataFrame([{c: base_row.get(c, np.nan) for c in reg_feats}])
        X_reg_imp = reg_arts["imp_5b"].transform(X_reg_row)
        X_reg_sc = reg_arts["multi_lr_scaler"].transform(X_reg_imp)
        pred_reg_multi = float(reg_arts["multi_lr"].predict(X_reg_sc)[0])

        # SVR prediction
        X_svr_sc = reg_arts["svr_x_scaler"].transform(X_reg_imp)
        pred_svr_sc = reg_arts["svr_best"].predict(X_svr_sc)
        pred_svr = float(reg_arts["svr_y_scaler"].inverse_transform(pred_svr_sc.reshape(-1, 1))[0, 0])

        # Simple 1A prediction
        feat_1a = reg_arts["feature_1a"]
        X_1a_imp = reg_arts["imp_1a"].transform(X_reg_row[[feat_1a]])
        pred_1a = float(reg_arts["lr_1a"].predict(X_1a_imp)[0])

        # Classification predictions (LogReg 2A & Tuned Decision Tree 6B)
        X_clf_row = pd.DataFrame([{c: base_row.get(c, np.nan) for c in bundle.feature_cols_clf}])
        X_clf_imp = bundle.clf_imputer.transform(X_clf_row)
        X_clf_sc = bundle.clf_scaler.transform(X_clf_imp)

        clf_arts = self._artifacts[mode]["classification_pca"]
        dt_arts = self._artifacts[mode]["decision_tree"]

        lr_probs = clf_arts["lr_2a"].predict_proba(X_clf_sc)[0]
        dt_probs = dt_arts["tuned_dt"].predict_proba(X_clf_imp)[0]

        classes = bundle.clf_classes
        lr_pred = classes[int(np.argmax(lr_probs))]
        dt_pred = classes[int(np.argmax(dt_probs))]

        return {
            "mode": mode,
            "station": str(base_row["Station"]),
            "city": str(base_row["City"]),
            "base_timestamp": str(base_row["Timestamp"]),
            "input_snapshot": {c: round(float(base_row[c]), 3) if pd.notna(base_row[c]) else None for c in ["PM2_5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "Humidity", "Wind_Speed"]},
            "regression_predictions": {
                "target": reg_arts["target_col"],
                "multi_feature_linear": round(max(0.0, pred_reg_multi), 2),
                "svr": round(max(0.0, pred_svr), 2),
                f"simple_linear_{feat_1a}": round(max(0.0, pred_1a), 2),
            },
            "classification_predictions": {
                "decision_tree_tuned": {
                    "predicted_category": dt_pred,
                    "probabilities": {c: round(float(p), 4) for c, p in zip(classes, dt_probs)},
                },
                "logistic_regression_2a": {
                    "predicted_category": lr_pred,
                    "probabilities": {c: round(float(p), 4) for c, p in zip(classes, lr_probs)},
                },
            },
        }

    def export_results(self, mode: ModeType = "sample") -> dict:
        summary = self.get_dataset_summary(mode)
        leaderboard = self.get_leaderboard(mode)
        return {
            "project": "VayuDrishti — India Air Quality Machine Learning Intelligence Dashboard",
            "mode": mode,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "dataset_summary": {
                "total_records": summary["total_records"],
                "n_cities": summary["n_cities"],
                "n_stations": summary["n_stations"],
                "date_min": summary["date_min"],
                "date_max": summary["date_max"],
                "avg_aqi": summary["avg_aqi"],
            },
            "leaderboard": leaderboard,
            "assignments": {
                "1A": self._results[mode].get("regression", {}).get("assignment_1a"),
                "1B": self._results[mode].get("regression", {}).get("assignment_1b"),
                "2A": self._results[mode].get("classification_pca", {}).get("assignment_2a"),
                "2B": self._results[mode].get("classification_pca", {}).get("assignment_2b"),
                "3A": self._results[mode].get("knn", {}).get("assignment_3a"),
                "3B": self._results[mode].get("knn", {}).get("assignment_3b"),
                "4A": self._results[mode].get("kmeans", {}).get("assignment_4a"),
                "4B": self._results[mode].get("kmeans", {}).get("assignment_4b"),
                "5A": self._results[mode].get("svm", {}).get("assignment_5a"),
                "5B": self._results[mode].get("regression", {}).get("assignment_5b"),
                "6A": self._results[mode].get("naive_bayes", {}).get("assignment_6a"),
                "6B": self._results[mode].get("decision_tree", {}).get("assignment_6b"),
            },
        }

    def get_data_dictionary(self) -> dict:
        return {
            "columns": DATA_DICTIONARY,
            "naqi_breakpoints": [
                {"category": label, "aqi_min": lo, "aqi_max": hi, "color": color}
                for label, lo, hi, color in [
                    ("Good", 0, 50, "#10b981"),
                    ("Satisfactory", 51, 100, "#84cc16"),
                    ("Moderate", 101, 200, "#f59e0b"),
                    ("Poor", 201, 300, "#f97316"),
                    ("Very Poor", 301, 400, "#ef4444"),
                    ("Severe", 401, 500, "#991b1b"),
                ]
            ],
        }


engine = VayuDrishtiEngine()

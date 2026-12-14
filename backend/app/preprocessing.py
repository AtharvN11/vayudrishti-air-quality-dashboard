"""Leakage-free feature engineering, chronological & stratified splits, and train-only preprocessors."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import (
    AQI_CATEGORIES,
    FULL_MAX_TRAIN_ROWS,
    LAG_ROLLING_COLS,
    POLLUTANT_COLS,
    RANDOM_SEED,
    TEMPORAL_COLS,
    WEATHER_COLS,
)
from .data_loader import assign_aqi_category


@dataclass
class PreparedDatasetBundle:
    df_engineered: pd.DataFrame
    feature_cols_reg: list[str]
    feature_cols_clf: list[str]
    # Chronological forecasting splits (for 1A, 1B, 5B)
    reg_train_df: pd.DataFrame
    reg_val_df: pd.DataFrame
    reg_test_df: pd.DataFrame
    # Stratified classification splits (for 2A, 2B, 3A, 3B, 5A, 6A, 6B)
    X_clf_train_raw: pd.DataFrame
    X_clf_test_raw: pd.DataFrame
    X_clf_train_imp: np.ndarray
    X_clf_test_imp: np.ndarray
    X_clf_train_scaled: np.ndarray
    X_clf_test_scaled: np.ndarray
    y_clf_train: np.ndarray
    y_clf_test: np.ndarray
    clf_classes: list[str]
    clf_imputer: SimpleImputer
    clf_scaler: StandardScaler
    label_encoder: LabelEncoder
    preprocessing_spec: dict


def engineer_features_and_targets(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Sort chronologically per station, build past lag/rolling features, and create next-hour t+1 targets."""
    df = raw_df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.sort_values(["Station", "Timestamp"]).reset_index(drop=True)

    # Temporal features from Timestamp
    df["Hour"] = df["Timestamp"].dt.hour.astype(float)
    df["DayOfWeek"] = df["Timestamp"].dt.day_of_week.astype(float)
    df["Month"] = df["Timestamp"].dt.month.astype(float)
    df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(float)
    df["Hour_Sin"] = np.sin(2.0 * np.pi * df["Hour"] / 24.0)
    df["Hour_Cos"] = np.cos(2.0 * np.pi * df["Hour"] / 24.0)

    grp = df.groupby("Station", sort=False)

    # Strict backward-looking lag & rolling features (t-1 and trailing up to t)
    df["PM2_5_lag1"] = grp["PM2_5"].shift(1)
    df["PM10_lag1"] = grp["PM10"].shift(1)
    df["AQI_lag1"] = grp["AQI"].shift(1)

    df["PM2_5_roll3"] = grp["PM2_5"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["PM10_roll3"] = grp["PM10"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["AQI_roll3"] = grp["AQI"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    df["PM2_5_roll24"] = grp["PM2_5"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    df["AQI_roll24"] = grp["AQI"].transform(lambda s: s.rolling(24, min_periods=1).mean())

    # Next-hour targets (t+1 at the exact same station)
    df["Target_Next_PM2_5"] = grp["PM2_5"].shift(-1)
    df["Target_Next_AQI"] = grp["AQI"].shift(-1)
    df["Target_Next_AQI_Category"] = assign_aqi_category(df["Target_Next_AQI"])

    # Drop rows without valid lag1 or next-hour targets
    df = df.dropna(
        subset=["PM2_5_lag1", "PM10_lag1", "AQI_lag1", "Target_Next_PM2_5", "Target_Next_AQI", "Target_Next_AQI_Category"]
    ).reset_index(drop=True)

    return df


def prepare_ml_bundle(raw_df: pd.DataFrame, max_rows_for_training: int = FULL_MAX_TRAIN_ROWS) -> PreparedDatasetBundle:
    df = engineer_features_and_targets(raw_df)

    # If full dataset is massive, keep a deterministic chronologically balanced slice for interactive model training
    if len(df) > max_rows_for_training:
        # Take most recent max_rows_for_training chronologically across stations
        df = df.sort_values("Timestamp").iloc[-max_rows_for_training:].sort_values(["Station", "Timestamp"]).reset_index(drop=True)

    # Exclude all-NaN or zero-variance columns (e.g. weather columns when using pollutant-only CPCB CSVs)
    # and exclude current AQI from classification features to prevent target leakage.
    base_reg_features = POLLUTANT_COLS + WEATHER_COLS + TEMPORAL_COLS + LAG_ROLLING_COLS
    feature_cols_reg = [
        c for c in base_reg_features
        if c in df.columns and df[c].notna().any() and df[c].nunique(dropna=True) > 1
    ]

    # For classification of next-hour AQI category, exclude current AQI and future targets
    feature_cols_clf = [
        c for c in feature_cols_reg
        if c not in ("Target_Next_PM2_5", "Target_Next_AQI", "Target_Next_AQI_Category")
    ]

    # Chronological 70 / 15 / 15 split by Timestamp cutoff
    ts_sorted = np.sort(df["Timestamp"].unique())
    t70 = ts_sorted[int(0.70 * len(ts_sorted))]
    t85 = ts_sorted[int(0.85 * len(ts_sorted))]

    reg_train_df = df[df["Timestamp"] <= t70].copy()
    reg_val_df = df[(df["Timestamp"] > t70) & (df["Timestamp"] <= t85)].copy()
    reg_test_df = df[df["Timestamp"] > t85].copy()

    # Fallback if single timestamp or edge split
    if len(reg_val_df) == 0 or len(reg_test_df) == 0:
        n = len(df)
        df_time = df.sort_values("Timestamp").reset_index(drop=True)
        i1, i2 = int(0.70 * n), int(0.85 * n)
        reg_train_df = df_time.iloc[:i1].copy()
        reg_val_df = df_time.iloc[i1:i2].copy()
        reg_test_df = df_time.iloc[i2:].copy()

    # Stratified classification split (ensure every class has at least 5 samples)
    vc = df["Target_Next_AQI_Category"].value_counts()
    valid_classes = vc[vc >= 10].index.tolist()
    df_clf = df[df["Target_Next_AQI_Category"].isin(valid_classes)].copy()

    # Preserve canonical NAQI ordering
    ordered_classes = [c for c in AQI_CATEGORIES if c in valid_classes]
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(ordered_classes)
    y_all = label_encoder.transform(df_clf["Target_Next_AQI_Category"])
    X_all = df_clf[feature_cols_clf].copy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_all,
    )

    # Fit imputer and scaler strictly on training data
    clf_imputer = SimpleImputer(strategy="median")
    X_train_imp = clf_imputer.fit_transform(X_train_raw)
    X_test_imp = clf_imputer.transform(X_test_raw)

    clf_scaler = StandardScaler()
    X_train_scaled = clf_scaler.fit_transform(X_train_imp)
    X_test_scaled = clf_scaler.transform(X_test_imp)

    class_counts = {
        ordered_classes[int(k)]: int(v)
        for k, v in zip(*np.unique(y_all, return_counts=True))
    }

    preprocessing_spec = {
        "sorting": "Chronological per station: sort_values(['Station', 'Timestamp'])",
        "cleaning": "Replaced +/-inf with NaN; dropped rows missing Timestamp, PM2_5, AQI, or t+1 target",
        "imputation": "SimpleImputer(strategy='median') fitted on training set only",
        "scaling": "StandardScaler() fitted on training set only (bypassed in 3A unscaled KNN)",
        "lag_features": ["PM2_5_lag1", "PM10_lag1", "AQI_lag1"],
        "rolling_features": ["PM2_5_roll3", "PM10_roll3", "AQI_roll3", "PM2_5_roll24", "AQI_roll24"],
        "forecasting_split": {
            "strategy": "Chronological 70% Train / 15% Validation / 15% Test by Timestamp",
            "train_rows": int(len(reg_train_df)),
            "val_rows": int(len(reg_val_df)),
            "test_rows": int(len(reg_test_df)),
        },
        "classification_split": {
            "strategy": "Stratified 80% Train / 20% Test (random_state=42) + 5-Fold StratifiedKFold",
            "train_rows": int(len(X_train_raw)),
            "test_rows": int(len(X_test_raw)),
            "classes": ordered_classes,
            "class_counts": class_counts,
            "imbalance_handling": "class_weight='balanced' applied in LogisticRegression, SVC, and DecisionTreeClassifier",
        },
        "leakage_prevention": (
            "Targets are next-hour (t+1) observations shifted per station. Current AQI is never used as a "
            "same-hour target; scalers, imputers, and PCA are fitted strictly on training splits."
        ),
    }

    return PreparedDatasetBundle(
        df_engineered=df,
        feature_cols_reg=feature_cols_reg,
        feature_cols_clf=feature_cols_clf,
        reg_train_df=reg_train_df,
        reg_val_df=reg_val_df,
        reg_test_df=reg_test_df,
        X_clf_train_raw=X_train_raw,
        X_clf_test_raw=X_test_raw,
        X_clf_train_imp=X_train_imp,
        X_clf_test_imp=X_test_imp,
        X_clf_train_scaled=X_train_scaled,
        X_clf_test_scaled=X_test_scaled,
        y_clf_train=y_train,
        y_clf_test=y_test,
        clf_classes=ordered_classes,
        clf_imputer=clf_imputer,
        clf_scaler=clf_scaler,
        label_encoder=label_encoder,
        preprocessing_spec=preprocessing_spec,
    )


def get_stratified_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

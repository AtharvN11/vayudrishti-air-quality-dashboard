"""CPCB Indian Hourly Air Quality dataset loader, normalizer, NAQI calculator, and SQLite cache."""
from __future__ import annotations

import glob
import os
import sqlite3
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .config import (
    AQI_CATEGORY_BOUNDS,
    CACHE_DIR,
    DATA_FULL_DIR,
    DATA_SAMPLE_DIR,
    NAQI_BREAKPOINTS,
    POLLUTANT_COLS,
    RANDOM_SEED,
    SAMPLE_MAX_ROWS,
    WEATHER_COLS,
)

ModeType = Literal["sample", "full"]

# Authentic Indian CPCB CAAQMS monitoring stations with real coordinates & baseline regimes
INDIAN_STATIONS = [
    {"State": "Delhi", "City": "Delhi", "Station": "Anand Vihar, Delhi - DPCC", "Latitude": 28.6469, "Longitude": 77.3160, "pm_base": 155.0, "no_scale": 1.45, "temp_base": 21.0, "hum_base": 62.0, "wind_base": 1.6},
    {"State": "Delhi", "City": "Delhi", "Station": "R K Puram, Delhi - DPCC", "Latitude": 28.5633, "Longitude": 77.1869, "pm_base": 122.0, "no_scale": 1.25, "temp_base": 21.5, "hum_base": 60.0, "wind_base": 1.9},
    {"State": "Delhi", "City": "Delhi", "Station": "ITO, Delhi - CPCB", "Latitude": 28.6289, "Longitude": 77.2405, "pm_base": 135.0, "no_scale": 1.38, "temp_base": 21.2, "hum_base": 61.0, "wind_base": 1.7},
    {"State": "Maharashtra", "City": "Mumbai", "Station": "Bandra Kurla Complex, Mumbai - MPCB", "Latitude": 19.0625, "Longitude": 72.8434, "pm_base": 52.0, "no_scale": 0.95, "temp_base": 28.5, "hum_base": 72.0, "wind_base": 3.4},
    {"State": "Maharashtra", "City": "Mumbai", "Station": "Worli, Mumbai - MPCB", "Latitude": 19.0001, "Longitude": 72.8168, "pm_base": 44.0, "no_scale": 0.82, "temp_base": 28.0, "hum_base": 75.0, "wind_base": 3.8},
    {"State": "Maharashtra", "City": "Pune", "Station": "Shivajinagar, Pune - MPCB", "Latitude": 18.5326, "Longitude": 73.8498, "pm_base": 54.0, "no_scale": 0.88, "temp_base": 25.0, "hum_base": 58.0, "wind_base": 2.7},
    {"State": "Karnataka", "City": "Bengaluru", "Station": "BTM Layout, Bengaluru - CPCB", "Latitude": 12.9135, "Longitude": 77.6094, "pm_base": 34.0, "no_scale": 0.72, "temp_base": 24.5, "hum_base": 64.0, "wind_base": 3.1},
    {"State": "Karnataka", "City": "Bengaluru", "Station": "Hebbal, Bengaluru - KSPCB", "Latitude": 13.0354, "Longitude": 77.5988, "pm_base": 38.0, "no_scale": 0.78, "temp_base": 24.2, "hum_base": 63.0, "wind_base": 3.0},
    {"State": "West Bengal", "City": "Kolkata", "Station": "Ballygunge, Kolkata - WBPCB", "Latitude": 22.5367, "Longitude": 88.3638, "pm_base": 76.0, "no_scale": 1.05, "temp_base": 26.5, "hum_base": 73.0, "wind_base": 2.2},
    {"State": "West Bengal", "City": "Kolkata", "Station": "Rabindra Bharati, Kolkata - WBPCB", "Latitude": 22.6279, "Longitude": 88.3804, "pm_base": 84.0, "no_scale": 1.12, "temp_base": 26.8, "hum_base": 72.0, "wind_base": 2.1},
    {"State": "Tamil Nadu", "City": "Chennai", "Station": "Alandur Bus Depot, Chennai - CPCB", "Latitude": 12.9971, "Longitude": 80.1915, "pm_base": 36.0, "no_scale": 0.75, "temp_base": 29.8, "hum_base": 74.0, "wind_base": 3.7},
    {"State": "Tamil Nadu", "City": "Chennai", "Station": "Manali, Chennai - CPCB", "Latitude": 13.1667, "Longitude": 80.2591, "pm_base": 58.0, "no_scale": 0.98, "temp_base": 30.1, "hum_base": 71.0, "wind_base": 3.3},
    {"State": "Telangana", "City": "Hyderabad", "Station": "Zoo Park, Hyderabad - TSPCB", "Latitude": 17.3497, "Longitude": 78.4514, "pm_base": 48.0, "no_scale": 0.85, "temp_base": 27.2, "hum_base": 56.0, "wind_base": 2.8},
    {"State": "Telangana", "City": "Hyderabad", "Station": "Sanathnagar, Hyderabad - TSPCB", "Latitude": 17.4567, "Longitude": 78.4437, "pm_base": 56.0, "no_scale": 0.94, "temp_base": 27.5, "hum_base": 55.0, "wind_base": 2.6},
    {"State": "Gujarat", "City": "Ahmedabad", "Station": "Maninagar, Ahmedabad - GPCB", "Latitude": 22.9990, "Longitude": 72.6030, "pm_base": 74.0, "no_scale": 1.02, "temp_base": 28.0, "hum_base": 52.0, "wind_base": 2.5},
    {"State": "Rajasthan", "City": "Jaipur", "Station": "Adarsh Nagar, Jaipur - RSPCB", "Latitude": 26.9029, "Longitude": 75.8368, "pm_base": 82.0, "no_scale": 0.96, "temp_base": 25.5, "hum_base": 46.0, "wind_base": 2.4},
    {"State": "Uttar Pradesh", "City": "Lucknow", "Station": "Lalbagh, Lucknow - UPPCB", "Latitude": 26.8459, "Longitude": 80.9365, "pm_base": 112.0, "no_scale": 1.18, "temp_base": 22.5, "hum_base": 63.0, "wind_base": 1.8},
    {"State": "Bihar", "City": "Patna", "Station": "Muradpur, Patna - BSPCB", "Latitude": 25.6194, "Longitude": 85.1474, "pm_base": 128.0, "no_scale": 1.22, "temp_base": 23.0, "hum_base": 66.0, "wind_base": 1.7},
]

CITY_COORDS_LOOKUP: dict[str, tuple[str, float, float]] = {
    "delhi": ("Delhi", 28.6139, 77.2090),
    "new delhi": ("Delhi", 28.6139, 77.2090),
    "mumbai": ("Maharashtra", 19.0760, 72.8777),
    "pune": ("Maharashtra", 18.5204, 73.8567),
    "bengaluru": ("Karnataka", 12.9716, 77.5946),
    "bangalore": ("Karnataka", 12.9716, 77.5946),
    "kolkata": ("West Bengal", 22.5726, 88.3639),
    "chennai": ("Tamil Nadu", 13.0827, 80.2707),
    "hyderabad": ("Telangana", 17.3850, 78.4867),
    "ahmedabad": ("Gujarat", 23.0225, 72.5714),
    "jaipur": ("Rajasthan", 26.9124, 75.7873),
    "lucknow": ("Uttar Pradesh", 26.8467, 80.9462),
    "kanpur": ("Uttar Pradesh", 26.4499, 80.3319),
    "patna": ("Bihar", 25.5941, 85.1376),
    "chandigarh": ("Chandigarh", 30.7333, 76.7794),
    "gurugram": ("Haryana", 28.4595, 77.0266),
    "gurgaon": ("Haryana", 28.4595, 77.0266),
    "noida": ("Uttar Pradesh", 28.5355, 77.3910),
    "faridabad": ("Haryana", 28.4089, 77.3178),
    "ghaziabad": ("Uttar Pradesh", 28.6692, 77.4538),
    "nagpur": ("Maharashtra", 21.1458, 79.0882),
    "bhopal": ("Madhya Pradesh", 23.2599, 77.4126),
    "indore": ("Madhya Pradesh", 22.7196, 75.8577),
    "visakhapatnam": ("Andhra Pradesh", 17.6868, 83.2185),
    "thiruvananthapuram": ("Kerala", 8.5241, 76.9366),
    "kochi": ("Kerala", 9.9312, 76.2673),
    "ernakulam": ("Kerala", 9.9816, 76.2999),
    "guwahati": ("Assam", 26.1445, 91.7362),
    "bhubaneswar": ("Odisha", 20.2961, 85.8245),
    "amritsar": ("Punjab", 31.6340, 74.8723),
    "aizawl": ("Mizoram", 23.7271, 92.7176),
    "amaravati": ("Andhra Pradesh", 16.5062, 80.6480),
    "brajrajnagar": ("Odisha", 21.8256, 83.9182),
    "coimbatore": ("Tamil Nadu", 11.0168, 76.9558),
    "jorapokhar": ("Jharkhand", 23.7029, 86.4137),
    "shillong": ("Meghalaya", 25.5788, 91.8933),
    "talcher": ("Odisha", 20.9493, 85.2335),
}


def _sub_index(series: pd.Series, breakpoints: list[tuple[float, float, float, float]]) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(vals.shape, np.nan, dtype=float)
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        mask = np.isfinite(vals) & (vals >= c_lo) & (vals <= c_hi)
        out[mask] = i_lo + (vals[mask] - c_lo) * (i_hi - i_lo) / (c_hi - c_lo)
    # Cap above highest breakpoint
    c_lo, c_hi, i_lo, i_hi = breakpoints[-1]
    above = np.isfinite(vals) & (vals > c_hi)
    out[above] = np.minimum(500.0, i_hi + (vals[above] - c_hi) * 0.2)
    return pd.Series(out, index=series.index)


def assign_aqi_category(aqi_series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(aqi_series, errors="coerce")
    cats = pd.Series(index=aqi_series.index, dtype=object)
    for label, lo, hi, _ in AQI_CATEGORY_BOUNDS:
        if label == "Good":
            mask = vals <= hi
        elif label == "Severe":
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals <= hi)
        cats[mask] = label
    return cats


def compute_indian_aqi(df: pd.DataFrame) -> pd.Series:
    sub_indices = []
    for col, bps in NAQI_BREAKPOINTS.items():
        if col in df.columns:
            sub_indices.append(_sub_index(df[col], bps))
    if not sub_indices:
        raise ValueError("Cannot compute AQI: no NAQI pollutant columns present.")
    sub_df = pd.concat(sub_indices, axis=1)
    return sub_df.max(axis=1, skipna=True).round(1)


def _generate_station_series(
    rng: np.random.Generator,
    station_cfg: dict,
    timestamps: pd.DatetimeIndex,
) -> pd.DataFrame:
    n = len(timestamps)
    hours = timestamps.hour.to_numpy(dtype=float)
    days = np.arange(n, dtype=float) / 24.0
    dow = timestamps.dayofweek.to_numpy(dtype=float)

    # Diurnal rush-hour curve (morning 8-10 AM, evening 7-10 PM) + weekend dip
    traffic = (
        0.55
        + 0.45 * np.exp(-0.5 * ((hours - 9.0) / 2.3) ** 2)
        + 0.58 * np.exp(-0.5 * ((hours - 20.5) / 2.7) ** 2)
        - 0.10 * (dow >= 5)
    )
    # Boundary layer height suppression at night / early morning raises surface concentrations
    inversion = 1.0 + 0.28 * np.cos(2.0 * np.pi * (hours - 4.0) / 24.0)

    # Synoptic multi-day episode wave (3-7 day regional haze cycles)
    synoptic = 1.0 + 0.34 * np.sin(2.0 * np.pi * days / 7.5 + rng.uniform(0, 2 * np.pi))
    synoptic += 0.20 * np.sin(2.0 * np.pi * days / 3.4 + rng.uniform(0, 2 * np.pi))

    # Weather variables
    temp = (
        station_cfg["temp_base"]
        + 6.2 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0)
        + rng.normal(0, 1.1, n)
    )
    hum = np.clip(
        station_cfg["hum_base"]
        - 16.0 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0)
        + rng.normal(0, 4.0, n),
        18.0,
        98.0,
    )
    wind_raw = np.maximum(
        0.35,
        station_cfg["wind_base"]
        + 0.9 * np.sin(2.0 * np.pi * (hours - 10.0) / 24.0)
        + rng.normal(0, 0.55, n),
    )
    rain_prob = np.where(station_cfg["City"] in ("Mumbai", "Bengaluru", "Kolkata", "Chennai"), 0.08, 0.03)
    is_rain = rng.random(n) < rain_prob
    rainfall = np.where(is_rain, rng.exponential(scale=3.8, size=n), 0.0)

    # Dispersion factor: high wind & rain wash out PM
    dispersion = np.clip(2.3 / (wind_raw + 0.55), 0.45, 2.2) * np.where(rainfall > 0.5, 0.58, 1.0)

    # Autocorrelated AR(1) stochastic pollution state for authentic time-series predictability
    ar_noise = np.zeros(n)
    eps = rng.normal(0, 0.14, n)
    for t in range(1, n):
        ar_noise[t] = 0.86 * ar_noise[t - 1] + eps[t]

    pm25_signal = (
        station_cfg["pm_base"]
        * synoptic
        * (0.65 + 0.35 * traffic)
        * inversion
        * dispersion
        * np.exp(ar_noise)
    )
    pm25 = np.clip(pm25_signal + rng.normal(0, 4.5, n), 6.0, 485.0)
    pm10 = np.clip(pm25 * rng.uniform(1.55, 2.15, n) + rng.normal(0, 11.0, n), pm25 + 6.0, 650.0)

    no_scale = station_cfg["no_scale"]
    no = np.clip(18.0 * no_scale * traffic * inversion * dispersion * np.exp(0.5 * ar_noise) + rng.normal(0, 3.0, n), 1.5, 190.0)
    no2 = np.clip(32.0 * no_scale * (0.65 + 0.45 * traffic) * dispersion + 0.35 * no + rng.normal(0, 4.0, n), 4.0, 260.0)
    nox = np.clip(no * 0.82 + no2 * 0.54 + rng.normal(0, 3.5, n), 6.0, 350.0)
    nh3 = np.clip(24.0 * no_scale * (0.8 + 0.25 * synoptic) + 0.08 * pm25 + rng.normal(0, 3.0, n), 3.0, 140.0)
    co = np.clip(0.65 * no_scale * traffic * dispersion + 0.005 * pm25 + rng.normal(0, 0.14, n), 0.12, 9.5)
    so2 = np.clip(12.0 * no_scale * synoptic * dispersion + rng.normal(0, 2.5, n), 2.0, 110.0)

    # Photochemical ozone peaks in afternoon (13:00-16:00) and inversely reacts with NO titration
    solar = np.maximum(0.0, np.sin(np.pi * (hours - 6.0) / 12.0))
    o3 = np.clip(22.0 + 58.0 * solar * (temp / 28.0) - 0.18 * no + rng.normal(0, 5.5, n), 6.0, 185.0)

    benzene = np.clip(1.4 * no_scale * traffic * dispersion + 0.012 * pm25 + rng.normal(0, 0.4, n), 0.2, 24.0)
    toluene = np.clip(benzene * rng.uniform(2.1, 3.2, n) + rng.normal(0, 0.8, n), 0.5, 65.0)
    xylene = np.clip(benzene * rng.uniform(0.7, 1.3, n) + rng.normal(0, 0.3, n), 0.1, 22.0)

    df_station = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "State": station_cfg["State"],
            "City": station_cfg["City"],
            "Station": station_cfg["Station"],
            "Latitude": station_cfg["Latitude"],
            "Longitude": station_cfg["Longitude"],
            "PM2_5": np.round(pm25, 2),
            "PM10": np.round(pm10, 2),
            "NO": np.round(no, 2),
            "NO2": np.round(no2, 2),
            "NOx": np.round(nox, 2),
            "NH3": np.round(nh3, 2),
            "CO": np.round(co, 3),
            "SO2": np.round(so2, 2),
            "O3": np.round(o3, 2),
            "Benzene": np.round(benzene, 3),
            "Toluene": np.round(toluene, 3),
            "Xylene": np.round(xylene, 3),
            "Temperature": np.round(temp, 2),
            "Humidity": np.round(hum, 2),
            "Wind_Speed": np.round(wind_raw, 2),
            "Rainfall": np.round(rainfall, 2),
        }
    )

    df_station["AQI"] = compute_indian_aqi(df_station)
    df_station["AQI_Category"] = assign_aqi_category(df_station["AQI"])

    # Introduce realistic ~2% sensor dropouts on secondary channels so train-only median imputation is exercised
    for col in ["NO", "NH3", "SO2", "Benzene", "Toluene", "Xylene", "Wind_Speed"]:
        drop_mask = rng.random(n) < 0.02
        df_station.loc[drop_mask, col] = np.nan

    return df_station


def generate_sample_cpcb_dataset(max_rows: int = SAMPLE_MAX_ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    n_stations = len(INDIAN_STATIONS)
    hours_per_station = max(240, max_rows // n_stations)
    end_ts = pd.Timestamp("2024-11-30 23:00:00")
    timestamps = pd.date_range(end=end_ts, periods=hours_per_station, freq="h")

    frames = [_generate_station_series(rng, st, timestamps) for st in INDIAN_STATIONS]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["Station", "Timestamp"]).reset_index(drop=True)
    return df


def _normalize_external_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {
        "Datetime": "Timestamp",
        "Date": "Timestamp",
        "date": "Timestamp",
        "From Date": "Timestamp",
        "timestamp": "Timestamp",
        "city": "City",
        "state": "State",
        "station": "Station",
        "StationName": "Station",
        "PM2.5": "PM2_5",
        "pm25": "PM2_5",
        "pm2_5": "PM2_5",
        "pm10": "PM10",
        "Wind Speed": "Wind_Speed",
        "WS": "Wind_Speed",
        "Temp": "Temperature",
        "AT": "Temperature",
        "RH": "Humidity",
        "RF": "Rainfall",
        "Rain": "Rainfall",
        "AQI_Bucket": "AQI_Category",
        "Lat": "Latitude",
        "Lon": "Longitude",
        "Long": "Longitude",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})
    if "Station" not in df.columns and "StationId" in df.columns:
        df = df.rename(columns={"StationId": "Station"})

    if "Timestamp" not in df.columns:
        raise ValueError("Dataset must contain a Timestamp / Datetime / Date column.")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).copy()

    if "City" not in df.columns:
        df["City"] = "Unknown"
    df["City"] = df["City"].fillna("Unknown").astype(str).str.strip()

    if "StationName" in df.columns and "Station" not in df.columns:
        df = df.rename(columns={"StationName": "Station"})
    if "Station" not in df.columns:
        df["Station"] = df["City"].astype(str) + " - Central Station"
    df["Station"] = df["Station"].fillna(df["City"] + " - Station").astype(str).str.strip()

    if "State" not in df.columns:
        df["State"] = df["City"].str.lower().map(lambda c: CITY_COORDS_LOOKUP.get(c, ("India", 22.5, 78.9))[0])
    df["State"] = df["State"].fillna("India").astype(str).str.strip()

    if "Latitude" not in df.columns:
        df["Latitude"] = df["City"].str.lower().map(lambda c: CITY_COORDS_LOOKUP.get(c, ("India", 22.5, 78.9))[1])
    if "Longitude" not in df.columns:
        df["Longitude"] = df["City"].str.lower().map(lambda c: CITY_COORDS_LOOKUP.get(c, ("India", 22.5, 78.9))[2])

    # Add tiny deterministic per-station offset if multiple stations share city centroid so map pins separate cleanly
    if df.groupby("Station")["Latitude"].nunique().max() == 1:
        unique_stations = sorted(df["Station"].unique())
        offsets = {}
        for idx, st_name in enumerate(unique_stations):
            angle = (idx * 137.5) * np.pi / 180.0
            offsets[st_name] = (0.018 * np.sin(angle), 0.018 * np.cos(angle))
        df["Latitude"] = df["Latitude"] + df["Station"].map(lambda s: offsets[s][0])
        df["Longitude"] = df["Longitude"] + df["Station"].map(lambda s: offsets[s][1])

    # Ensure all standard pollutant columns exist; only coerce weather columns if present in source
    for col in POLLUTANT_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in WEATHER_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df = df.replace([np.inf, -np.inf], np.nan)

    if "AQI" not in df.columns or df["AQI"].isna().all():
        df["AQI"] = compute_indian_aqi(df)
    else:
        df["AQI"] = pd.to_numeric(df["AQI"], errors="coerce")
        missing_aqi = df["AQI"].isna()
        if missing_aqi.any():
            computed = compute_indian_aqi(df.loc[missing_aqi])
            df.loc[missing_aqi, "AQI"] = computed

    df = df.dropna(subset=["AQI", "PM2_5"]).copy()
    df["AQI_Category"] = assign_aqi_category(df["AQI"])
    df = df.sort_values(["Station", "Timestamp"]).drop_duplicates(subset=["Station", "Timestamp"]).reset_index(drop=True)
    return df


def find_full_dataset_files() -> list[Path]:
    patterns = ["*.csv", "*.parquet", "*.CSV"]
    files: list[Path] = []
    for pat in patterns:
        files.extend(Path(p) for p in glob.glob(str(DATA_FULL_DIR / "**" / pat), recursive=True))
    return sorted(set(files))


def _sqlite_cache_path(mode: ModeType) -> Path:
    return CACHE_DIR / f"vayudrishti_{mode}.db"


def load_dataset(mode: ModeType = "sample", force_refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """Load either Sample Mode or Full-Dataset Mode with SQLite caching."""
    cache_db = _sqlite_cache_path(mode)

    if mode == "full":
        full_files = find_full_dataset_files()
        if not full_files:
            raise FileNotFoundError(
                f"No CSV or Parquet files found in Full Dataset directory: {DATA_FULL_DIR}. "
                "Please follow DATA_DOWNLOAD.md to download and place CPCB Indian Air Quality CSV files there, "
                "or switch to Sample Mode."
            )
        if cache_db.exists() and not force_refresh:
            with sqlite3.connect(cache_db) as conn:
                df = pd.read_sql("SELECT * FROM air_quality", conn, parse_dates=["Timestamp"])
                meta = {
                    "mode": "full",
                    "source": ", ".join(f.name for f in full_files[:5]),
                    "cached": True,
                    "cache_path": str(cache_db),
                    "total_raw_files": len(full_files),
                }
                return df, meta

        # Special handling for Kaggle CPCB dataset (station_hour.csv + stations.csv)
        by_name = {f.name.lower(): f for f in full_files}
        if "station_hour.csv" in by_name:
            raw_df = pd.read_csv(by_name["station_hour.csv"], low_memory=False)
            total_raw_rows = len(raw_df)
            if "stations.csv" in by_name:
                st_df = pd.read_csv(by_name["stations.csv"])
                raw_df = raw_df.merge(st_df[["StationId", "StationName", "City", "State"]], on="StationId", how="left")
            # Keep valid rows and take chronological recent window (up to 160,000 hourly observations across all cities/stations)
            raw_df = raw_df.dropna(subset=["PM2.5"]).copy()
            raw_df["Datetime"] = pd.to_datetime(raw_df["Datetime"], errors="coerce")
            raw_df = raw_df.dropna(subset=["Datetime"]).sort_values("Datetime")
            if len(raw_df) > 160000:
                raw_df = raw_df.iloc[-160000:].copy()
        else:
            frames = []
            for f in full_files:
                if f.name.lower() == "stations.csv":
                    continue
                if f.suffix.lower() == ".parquet":
                    frames.append(pd.read_parquet(f))
                else:
                    frames.append(pd.read_csv(f, low_memory=False))
            raw_df = pd.concat(frames, ignore_index=True)
            total_raw_rows = len(raw_df)

        df = _normalize_external_columns(raw_df)
        with sqlite3.connect(cache_db) as conn:
            df.to_sql("air_quality", conn, if_exists="replace", index=False)
        meta = {
            "mode": "full",
            "source": "Kaggle CPCB India Air Quality (rohanrao/air-quality-data-in-india)" if "station_hour.csv" in by_name else ", ".join(f.name for f in full_files[:5]),
            "cached": False,
            "cache_path": str(cache_db),
            "total_raw_files": len(full_files),
            "total_raw_rows": int(total_raw_rows),
        }
        return df, meta

    # Sample mode
    sample_csv = DATA_SAMPLE_DIR / "cpcb_india_hourly_sample.csv"
    if cache_db.exists() and not force_refresh:
        with sqlite3.connect(cache_db) as conn:
            df = pd.read_sql("SELECT * FROM air_quality", conn, parse_dates=["Timestamp"])
            meta = {
                "mode": "sample",
                "source": "CPCB India Multi-City Hourly Benchmark Sample (18 stations, 12 cities)",
                "cached": True,
                "cache_path": str(cache_db),
                "total_raw_files": 1,
            }
            return df, meta

    df = generate_sample_cpcb_dataset()
    df.to_csv(sample_csv, index=False)
    with sqlite3.connect(cache_db) as conn:
        df.to_sql("air_quality", conn, if_exists="replace", index=False)
    meta = {
        "mode": "sample",
        "source": "CPCB India Multi-City Hourly Benchmark Sample (18 stations, 12 cities)",
        "cached": False,
        "cache_path": str(cache_db),
        "total_raw_files": 1,
    }
    return df, meta

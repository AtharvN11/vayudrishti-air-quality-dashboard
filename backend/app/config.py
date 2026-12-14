"""Configuration, constants, NAQI breakpoints, and data dictionary for VayuDrishti."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DATA_SAMPLE_DIR = DATA_DIR / "sample"
DATA_FULL_DIR = Path(os.getenv("VAYU_FULL_DATA_DIR", str(DATA_DIR / "full")))
if not DATA_FULL_DIR.is_absolute():
    DATA_FULL_DIR = (BASE_DIR / DATA_FULL_DIR).resolve()

CACHE_DIR = BASE_DIR / "cache"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"

for _d in (DATA_SAMPLE_DIR, DATA_FULL_DIR, CACHE_DIR, SAVED_MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = int(os.getenv("VAYU_RANDOM_SEED", "42"))
SAMPLE_MAX_ROWS = int(os.getenv("VAYU_SAMPLE_MAX_ROWS", "12960"))
FULL_MAX_TRAIN_ROWS = int(os.getenv("VAYU_FULL_MAX_TRAIN_ROWS", "30000"))
DEFAULT_MODE = os.getenv("VAYU_MODE", "sample").lower()

POLLUTANT_COLS = [
    "PM2_5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]

WEATHER_COLS = [
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Rainfall",
]

TEMPORAL_COLS = [
    "Hour",
    "DayOfWeek",
    "Month",
    "Is_Weekend",
    "Hour_Sin",
    "Hour_Cos",
]

LAG_ROLLING_COLS = [
    "PM2_5_lag1",
    "PM10_lag1",
    "AQI_lag1",
    "PM2_5_roll3",
    "PM10_roll3",
    "AQI_roll3",
    "PM2_5_roll24",
    "AQI_roll24",
]

AQI_CATEGORIES = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]

AQI_CATEGORY_BOUNDS = [
    ("Good", 0, 50, "#10b981"),
    ("Satisfactory", 51, 100, "#84cc16"),
    ("Moderate", 101, 200, "#f59e0b"),
    ("Poor", 201, 300, "#f97316"),
    ("Very Poor", 301, 400, "#ef4444"),
    ("Severe", 401, 1000, "#991b1b"),
]

# Official CPCB Indian National Air Quality Index (NAQI) breakpoints:
# Each entry: (c_low, c_high, i_low, i_high)
NAQI_BREAKPOINTS: dict[str, list[tuple[float, float, float, float]]] = {
    "PM2_5": [
        (0, 30, 0, 50),
        (30, 60, 51, 100),
        (60, 90, 101, 200),
        (90, 120, 201, 300),
        (120, 250, 301, 400),
        (250, 500, 401, 500),
    ],
    "PM10": [
        (0, 50, 0, 50),
        (50, 100, 51, 100),
        (100, 250, 101, 200),
        (250, 350, 201, 300),
        (350, 430, 301, 400),
        (430, 700, 401, 500),
    ],
    "NO2": [
        (0, 40, 0, 50),
        (40, 80, 51, 100),
        (80, 180, 101, 200),
        (180, 280, 201, 300),
        (280, 400, 301, 400),
        (400, 600, 401, 500),
    ],
    "O3": [
        (0, 50, 0, 50),
        (50, 100, 51, 100),
        (100, 168, 101, 200),
        (168, 208, 201, 300),
        (208, 748, 301, 400),
        (748, 1000, 401, 500),
    ],
    "CO": [
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 60.0, 401, 500),
    ],
    "SO2": [
        (0, 40, 0, 50),
        (40, 80, 51, 100),
        (80, 380, 101, 200),
        (380, 800, 201, 300),
        (800, 1600, 301, 400),
        (1600, 2500, 401, 500),
    ],
    "NH3": [
        (0, 200, 0, 50),
        (200, 400, 51, 100),
        (400, 800, 101, 200),
        (800, 1200, 201, 300),
        (1200, 1800, 301, 400),
        (1800, 2500, 401, 500),
    ],
}

DATA_DICTIONARY = [
    {"column": "Timestamp", "dtype": "datetime64", "unit": "ISO-8601 Hourly", "group": "Metadata", "description": "Hourly monitoring timestamp in IST."},
    {"column": "State", "dtype": "string", "unit": "Categorical", "group": "Metadata", "description": "Indian State or Union Territory of the CPCB station."},
    {"column": "City", "dtype": "string", "unit": "Categorical", "group": "Metadata", "description": "Indian city where the monitoring station is located."},
    {"column": "Station", "dtype": "string", "unit": "Categorical", "group": "Metadata", "description": "Official CPCB CAAQMS monitoring station name."},
    {"column": "Latitude", "dtype": "float64", "unit": "degrees N", "group": "Metadata", "description": "Geographic latitude of the monitoring station."},
    {"column": "Longitude", "dtype": "float64", "unit": "degrees E", "group": "Metadata", "description": "Geographic longitude of the monitoring station."},
    {"column": "PM2_5", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Fine particulate matter <= 2.5 micrometers."},
    {"column": "PM10", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Coarse particulate matter <= 10 micrometers."},
    {"column": "NO", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Nitric oxide concentration."},
    {"column": "NO2", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Nitrogen dioxide concentration."},
    {"column": "NOx", "dtype": "float64", "unit": "ppb", "group": "Pollutant", "description": "Combined nitrogen oxides (NO + NO2)."},
    {"column": "NH3", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Ammonia concentration."},
    {"column": "CO", "dtype": "float64", "unit": "mg/m^3", "group": "Pollutant", "description": "Carbon monoxide concentration."},
    {"column": "SO2", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Sulfur dioxide concentration."},
    {"column": "O3", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Ground-level ozone concentration."},
    {"column": "Benzene", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Volatile aromatic hydrocarbon (C6H6)."},
    {"column": "Toluene", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Volatile aromatic hydrocarbon (C7H8)."},
    {"column": "Xylene", "dtype": "float64", "unit": "ug/m^3", "group": "Pollutant", "description": "Dimethylbenzene isomers concentration."},
    {"column": "Temperature", "dtype": "float64", "unit": "deg C", "group": "Weather", "description": "Ambient air temperature at station."},
    {"column": "Humidity", "dtype": "float64", "unit": "%", "group": "Weather", "description": "Relative humidity percentage."},
    {"column": "Wind_Speed", "dtype": "float64", "unit": "m/s", "group": "Weather", "description": "Horizontal wind speed."},
    {"column": "Rainfall", "dtype": "float64", "unit": "mm/hr", "group": "Weather", "description": "Hourly precipitation depth."},
    {"column": "AQI", "dtype": "float64", "unit": "Index (0-500)", "group": "Index", "description": "Indian CPCB National Air Quality Index (max sub-index)."},
    {"column": "AQI_Category", "dtype": "string", "unit": "6-Class Label", "group": "Index", "description": "NAQI Bucket: Good, Satisfactory, Moderate, Poor, Very Poor, Severe."},
    {"column": "PM2_5_lag1", "dtype": "float64", "unit": "ug/m^3", "group": "Engineered Lag", "description": "Previous hour PM2.5 at the same station (t-1)."},
    {"column": "PM10_lag1", "dtype": "float64", "unit": "ug/m^3", "group": "Engineered Lag", "description": "Previous hour PM10 at the same station (t-1)."},
    {"column": "AQI_lag1", "dtype": "float64", "unit": "Index", "group": "Engineered Lag", "description": "Previous hour AQI at the same station (t-1)."},
    {"column": "PM2_5_roll3", "dtype": "float64", "unit": "ug/m^3", "group": "Engineered Rolling", "description": "3-hour trailing rolling mean PM2.5 up to hour t."},
    {"column": "PM10_roll3", "dtype": "float64", "unit": "ug/m^3", "group": "Engineered Rolling", "description": "3-hour trailing rolling mean PM10 up to hour t."},
    {"column": "AQI_roll3", "dtype": "float64", "unit": "Index", "group": "Engineered Rolling", "description": "3-hour trailing rolling mean AQI up to hour t."},
    {"column": "PM2_5_roll24", "dtype": "float64", "unit": "ug/m^3", "group": "Engineered Rolling", "description": "24-hour trailing rolling mean PM2.5 up to hour t."},
    {"column": "AQI_roll24", "dtype": "float64", "unit": "Index", "group": "Engineered Rolling", "description": "24-hour trailing rolling mean AQI up to hour t."},
    {"column": "Target_Next_PM2_5", "dtype": "float64", "unit": "ug/m^3", "group": "Target (t+1)", "description": "Next-hour PM2.5 at the same station (regression target)."},
    {"column": "Target_Next_AQI", "dtype": "float64", "unit": "Index", "group": "Target (t+1)", "description": "Next-hour AQI at the same station (regression target)."},
    {"column": "Target_Next_AQI_Category", "dtype": "string", "unit": "6-Class Label", "group": "Target (t+1)", "description": "Next-hour NAQI severity category (classification target)."},
]

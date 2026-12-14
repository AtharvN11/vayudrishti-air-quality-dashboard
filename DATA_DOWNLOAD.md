# Dataset Download & Placement Guide — VayuDrishti

VayuDrishti supports two seamless execution modes:

1. **Full-Dataset Mode (`full`)** — Uses the real **CPCB India Hourly Air Quality Dataset** from Kaggle (`station_hour.csv` + `stations.csv` across 110 stations & 26 Indian cities).
2. **Sample Mode (`sample`)** — Built-in reproducible 12,960-row CPCB multi-city hourly benchmark across 18 authentic Indian stations & 12 cities (`backend/data/sample/cpcb_india_hourly_sample.csv`).

---

## Direct Kaggle Dataset Link (Verified & Active)

- **Kaggle Dataset Page:** https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
- **Direct ZIP Download Endpoint:** https://www.kaggle.com/![alt text](image.png)api/v1/datasets/download/rohanrao/air-quality-data-in-india
- **Dataset Title:** *Air Quality Data in India (2015–2020)* by Vopani (rohanrao) — official Central Pollution Control Board (CPCB) hourly & daily station telemetry (`station_hour.csv`, `stations.csv`, `city_hour.csv`).

### Alternative Reference Sources
- **XKDR CPCB Portal:** https://airquality.xkdr.org/
- **Kaggle Time-Series India Air Quality (2010–2023):** https://www.kaggle.com/datasets/abhishekjha/time-series-air-quality-data-of-india-2010-2023

---

## Placement & Pre-Training Instructions

Place the extracted `.csv` files (`station_hour.csv` and `stations.csv`) inside:
```
d:\ML DATASETS\MiniProject\backend\data\full\
```

Then prepare the SQLite cache and train all 12 ML assignments on the Kaggle dataset:
```powershell
backend\.venv\Scripts\python.exe backend\scripts\prepare_data.py --mode full --refresh
backend\.venv\Scripts\python.exe backend\scripts\train_all.py --mode full --force
```

Finally, click **Full Dataset** in the VayuDrishti header (active automatically when files are present in `backend/data/full/`).

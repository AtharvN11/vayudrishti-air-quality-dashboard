"""FastAPI application for VayuDrishti — India Air Quality ML Intelligence Dashboard."""
from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .data_loader import ModeType
from .ml_pipeline import engine

app = FastAPI(
    title="VayuDrishti API",
    description="12 Machine-Learning Operations on the CPCB India Hourly Air Quality Dataset",
    version="1.0.0",
)

cors_origins = os.getenv("VAYU_CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()] + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RegressionTrainRequest(BaseModel):
    mode: ModeType = "sample"
    feature_1a: str = "PM2_5"
    target_col: str = "Target_Next_PM2_5"
    selected_station: str | None = None
    selected_timestamp: str | None = None
    force_retrain: bool = False


class KMeansTrainRequest(BaseModel):
    mode: ModeType = "sample"
    feature_x: str = "PM2_5"
    feature_y: str = "PM10"
    scratch_k: int = 3
    elbow_k_override: int | None = None
    force_retrain: bool = False


class PredictRequest(BaseModel):
    mode: ModeType = "sample"
    station: str | None = None
    PM2_5: float | None = None
    PM10: float | None = None
    NO: float | None = None
    NO2: float | None = None
    NOx: float | None = None
    NH3: float | None = None
    CO: float | None = None
    SO2: float | None = None
    O3: float | None = None
    Temperature: float | None = None
    Humidity: float | None = None
    Wind_Speed: float | None = None
    Rainfall: float | None = None


def _handle_mode_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Internal ML pipeline error: {exc}")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "VayuDrishti ML API", **engine.get_mode_status()}


@app.get("/api/mode")
def mode_status() -> dict:
    return engine.get_mode_status()


@app.get("/api/data-dictionary")
def data_dictionary() -> dict:
    return engine.get_data_dictionary()


@app.get("/api/dataset/summary")
def dataset_summary(
    mode: ModeType = Query("sample"),
    city: str | None = Query(None),
    station: str | None = Query(None),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
) -> dict:
    try:
        return engine.get_dataset_summary(mode=mode, city=city, station=station, start_date=start_date, end_date=end_date)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/dataset/preview")
def dataset_preview(
    mode: ModeType = Query("sample"),
    city: str | None = Query(None),
    station: str | None = Query(None),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    search: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict:
    try:
        return engine.get_dataset_preview(
            mode=mode, city=city, station=station, start_date=start_date, end_date=end_date, search=search, limit=limit, offset=offset
        )
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/trends")
def aqi_trends(
    mode: ModeType = Query("sample"),
    city: str | None = Query(None),
    station: str | None = Query(None),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    pollutant: str = Query("PM2_5"),
) -> dict:
    try:
        return engine.get_trends(mode=mode, city=city, station=station, start_date=start_date, end_date=end_date, pollutant=pollutant)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/regression")
def train_regression_get(
    mode: ModeType = Query("sample"),
    feature_1a: str = Query("PM2_5"),
    target_col: str = Query("Target_Next_PM2_5"),
    selected_station: str | None = Query(None),
    selected_timestamp: str | None = Query(None),
    force_retrain: bool = Query(False),
) -> dict:
    try:
        return engine.train_regression(
            mode=mode,
            feature_1a=feature_1a,
            target_col=target_col,
            selected_station=selected_station,
            selected_timestamp=selected_timestamp,
            force_retrain=force_retrain,
        )
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.post("/api/train/regression")
def train_regression_post(req: RegressionTrainRequest) -> dict:
    try:
        return engine.train_regression(
            mode=req.mode,
            feature_1a=req.feature_1a,
            target_col=req.target_col,
            selected_station=req.selected_station,
            selected_timestamp=req.selected_timestamp,
            force_retrain=req.force_retrain,
        )
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/classification")
@app.post("/api/train/classification")
def train_classification(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        return engine.train_classification(mode=mode, force_retrain=force_retrain)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/pca")
@app.post("/api/train/pca")
def train_pca(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        res = engine.train_classification(mode=mode, force_retrain=force_retrain)
        return {"mode": mode, "assignment_2b": res["assignment_2b"], "assignment_2a_metrics": res["assignment_2a"]["metrics"]}
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/knn")
@app.post("/api/train/knn")
def train_knn(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        return engine.train_knn(mode=mode, force_retrain=force_retrain)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/svm")
@app.post("/api/train/svm")
def train_svm(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        return engine.train_svm(mode=mode, force_retrain=force_retrain)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/naive-bayes")
@app.post("/api/train/naive-bayes")
def train_naive_bayes(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        return engine.train_naive_bayes(mode=mode, force_retrain=force_retrain)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/decision-tree")
@app.post("/api/train/decision-tree")
def train_decision_tree(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        return engine.train_decision_tree(mode=mode, force_retrain=force_retrain)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/train/kmeans")
def train_kmeans_get(
    mode: ModeType = Query("sample"),
    feature_x: str = Query("PM2_5"),
    feature_y: str = Query("PM10"),
    scratch_k: int = Query(3, ge=2, le=6),
    elbow_k_override: int | None = Query(None),
    force_retrain: bool = Query(False),
) -> dict:
    try:
        return engine.train_kmeans(
            mode=mode,
            feature_x=feature_x,
            feature_y=feature_y,
            scratch_k=scratch_k,
            elbow_k_override=elbow_k_override,
            force_retrain=force_retrain,
        )
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.post("/api/train/kmeans")
def train_kmeans_post(req: KMeansTrainRequest) -> dict:
    try:
        return engine.train_kmeans(
            mode=req.mode,
            feature_x=req.feature_x,
            feature_y=req.feature_y,
            scratch_k=req.scratch_k,
            elbow_k_override=req.elbow_k_override,
            force_retrain=req.force_retrain,
        )
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.post("/api/train/all")
def train_all(mode: ModeType = Query("sample"), force_retrain: bool = Query(False)) -> dict:
    try:
        return engine.train_all(mode=mode, force_retrain=force_retrain)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/feature-importance")
def feature_importance(mode: ModeType = Query("sample")) -> dict:
    try:
        return engine.get_feature_importance(mode=mode)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/leaderboard")
def leaderboard(mode: ModeType = Query("sample")) -> dict:
    try:
        return engine.get_leaderboard(mode=mode)
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    try:
        return engine.predict_next_hour(mode=req.mode, payload=req.model_dump())
    except Exception as exc:
        raise _handle_mode_error(exc)


@app.get("/api/export")
def export_results(mode: ModeType = Query("sample"), format: Literal["json", "csv"] = Query("json")):
    try:
        if format == "csv":
            lb = engine.get_leaderboard(mode=mode)
            import io, csv
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["Type", "Rank", "Assignment", "Model", "PrimaryScore", "SecondaryScore", "Precision_or_RMSE", "Recall_or_MAE"])
            for r in lb["classification_leaderboard"]:
                writer.writerow(["Classification", r["rank"], r["assignment"], r["model"], round(r["f1_score"], 4), round(r["accuracy"], 4), round(r["precision"], 4), round(r["recall"], 4)])
            for r in lb["regression_leaderboard"]:
                writer.writerow(["Regression", r["rank"], r["assignment"], r["model"], round(r["r2"], 4), round(r["mse"], 4), round(r["rmse"], 4), round(r["mae"], 4)])
            return JSONResponse(
                content={"mode": mode, "filename": f"vayudrishti_leaderboard_{mode}.csv", "csv": buf.getvalue()}
            )
        return engine.export_results(mode=mode)
    except Exception as exc:
        raise _handle_mode_error(exc)

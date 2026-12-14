"""Automated API tests for VayuDrishti FastAPI endpoints and ML integrity."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app

client = TestClient(app)


def test_health_and_mode() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "full_dataset_available" in data


def test_dataset_summary_and_preview() -> None:
    s = client.get("/api/dataset/summary?mode=sample")
    assert s.status_code == 200
    summary = s.json()
    assert summary["mode"] == "sample"
    assert summary["total_records"] > 1000
    assert summary["n_cities"] >= 10
    assert summary["n_stations"] >= 12
    assert len(summary["stations_geo"]) >= 12
    assert len(summary["correlation_matrix"]["columns"]) >= 8

    p = client.get("/api/dataset/preview?mode=sample&limit=20")
    assert p.status_code == 200
    prev = p.json()
    assert len(prev["rows"]) == 20
    assert "AQI" in prev["columns"]


def test_trends_and_data_dictionary() -> None:
    t = client.get("/api/trends?mode=sample&pollutant=PM2_5")
    assert t.status_code == 200
    td = t.json()
    assert len(td["time_series"]) > 10
    assert len(td["diurnal_profile"]) == 24

    dd = client.get("/api/data-dictionary")
    assert dd.status_code == 200
    assert len(dd.json()["columns"]) >= 25
    assert len(dd.json()["naqi_breakpoints"]) == 6


def test_all_12_ml_endpoints() -> None:
    reg = client.get("/api/train/regression?mode=sample")
    assert reg.status_code == 200
    rj = reg.json()
    assert rj["assignment_1a"]["assignment"] == "1A"
    assert rj["assignment_1b"]["assignment"] == "1B"
    assert len(rj["assignment_1b"]["comparison"]) == 3
    assert rj["assignment_5b"]["assignment"] == "5B"
    assert len(rj["assignment_5b"]["grid_results"]) >= 5

    clf = client.get("/api/train/classification?mode=sample")
    assert clf.status_code == 200
    cj = clf.json()
    assert cj["assignment_2a"]["assignment"] == "2A"
    assert cj["assignment_2b"]["assignment"] == "2B"
    assert cj["assignment_2b"]["selected_components"] <= cj["assignment_2b"]["original_features"]

    knn = client.get("/api/train/knn?mode=sample")
    assert knn.status_code == 200
    kj = knn.json()
    assert kj["assignment_3a"]["assignment"] == "3A"
    assert kj["assignment_3b"]["assignment"] == "3B"
    assert len(kj["assignment_3a"]["grid_results"]) == 40

    km = client.get("/api/train/kmeans?mode=sample")
    assert km.status_code == 200
    kmj = km.json()
    assert kmj["assignment_4a"]["assignment"] == "4A"
    assert kmj["assignment_4a"]["iteration_count"] >= 1
    assert kmj["assignment_4b"]["assignment"] == "4B"
    assert len(kmj["assignment_4b"]["elbow_curve"]) == 10

    svm = client.get("/api/train/svm?mode=sample")
    assert svm.status_code == 200
    assert svm.json()["assignment_5a"]["assignment"] == "5A"

    nb = client.get("/api/train/naive-bayes?mode=sample")
    assert nb.status_code == 200
    assert nb.json()["assignment_6a"]["assignment"] == "6A"

    dt = client.get("/api/train/decision-tree?mode=sample")
    assert dt.status_code == 200
    dtj = dt.json()
    assert dtj["assignment_6b"]["assignment"] == "6B"
    assert "tree_structure" in dtj["assignment_6b"]

    fi = client.get("/api/feature-importance?mode=sample")
    assert fi.status_code == 200
    assert len(fi.json()["decision_tree_importance"]) > 5

    lb = client.get("/api/leaderboard?mode=sample")
    assert lb.status_code == 200
    lbj = lb.json()
    assert len(lbj["classification_leaderboard"]) == 7
    assert len(lbj["regression_leaderboard"]) >= 3


def test_predict_and_export() -> None:
    pred = client.post(
        "/api/predict",
        json={"mode": "sample", "PM2_5": 115.0, "PM10": 210.0, "NO2": 48.0, "Temperature": 24.0, "Humidity": 65.0},
    )
    assert pred.status_code == 200
    pj = pred.json()
    assert "regression_predictions" in pj
    assert "classification_predictions" in pj

    exp_json = client.get("/api/export?mode=sample&format=json")
    assert exp_json.status_code == 200
    assert "leaderboard" in exp_json.json()

    exp_csv = client.get("/api/export?mode=sample&format=csv")
    assert exp_csv.status_code == 200
    assert "csv" in exp_csv.json()

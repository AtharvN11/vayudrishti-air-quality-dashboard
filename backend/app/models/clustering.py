"""Assignments 4A (K-Means from Scratch) and 4B (K-Means with Elbow Method)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from ..config import RANDOM_SEED
from ..preprocessing import PreparedDatasetBundle


def _manual_kmeans_fit(
    data_array: np.ndarray,
    k: int = 3,
    max_iterations: int = 100,
    tolerance: float = 1e-4,
    seed: int = RANDOM_SEED,
) -> dict:
    """Pure NumPy implementation of K-Means (no sklearn.cluster.KMeans used)."""
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(len(data_array), size=k, replace=False)
    centroids = data_array[init_idx].copy()
    initial_centroids = centroids.copy()

    def assign_clusters(points: np.ndarray, cents: np.ndarray) -> np.ndarray:
        # Pairwise Euclidean distance: sqrt(sum((x - c)^2))
        diffs = points[:, np.newaxis, :] - cents[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=2))
        return np.argmin(dists, axis=1)

    def update_centroids(points: np.ndarray, labels: np.ndarray, prev_cents: np.ndarray) -> np.ndarray:
        new_cents = []
        for cluster_id in range(k):
            pts = points[labels == cluster_id]
            if len(pts) > 0:
                new_cents.append(np.mean(pts, axis=0))
            else:
                new_cents.append(prev_cents[cluster_id])
        return np.array(new_cents, dtype=float)

    history = []
    converged = False
    cluster_assignments = np.zeros(len(data_array), dtype=int)
    iterations_run = 0

    for it in range(1, max_iterations + 1):
        iterations_run = it
        cluster_assignments = assign_clusters(data_array, centroids)
        new_centroids = update_centroids(data_array, cluster_assignments, centroids)
        movement = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        history.append({"iteration": it, "centroid_movement": round(movement, 6)})
        if movement < tolerance:
            converged = True
            break

    cluster_assignments = assign_clusters(data_array, centroids)
    # Compute manual WCSS
    wcss = float(np.sum((data_array - centroids[cluster_assignments]) ** 2))

    return {
        "initial_centroids": initial_centroids,
        "final_centroids": centroids,
        "labels": cluster_assignments,
        "iteration_history": history,
        "iteration_count": iterations_run,
        "converged": converged,
        "wcss": wcss,
    }


def _detect_elbow_k(k_vals: list[int], wcss_vals: list[float]) -> int:
    """Detect elbow using maximum perpendicular distance from the K=1..10 chord."""
    x = np.array(k_vals, dtype=float)
    y = np.array(wcss_vals, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec) + 1e-12

    dists = []
    for xi, yi in zip(x_norm, y_norm):
        diff_x = p1[0] - xi
        diff_y = p1[1] - yi
        dist = abs(line_vec[0] * diff_y - line_vec[1] * diff_x) / line_len
        dists.append(float(dist))
    best_idx = int(np.argmax(dists))
    return int(k_vals[best_idx])


def run_clustering_suite(
    bundle: PreparedDatasetBundle,
    feature_x: str = "PM2_5",
    feature_y: str = "PM10",
    scratch_k: int = 3,
    elbow_k_override: int | None = None,
) -> dict:
    """Execute Assignment 4A (from scratch) and Assignment 4B (Elbow Method + sklearn KMeans)."""
    df = bundle.df_engineered.copy()
    valid_feats = ["PM2_5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Temperature", "Humidity", "Wind_Speed", "AQI"]
    if feature_x not in valid_feats or feature_x not in df.columns:
        feature_x = "PM2_5"
    if feature_y not in valid_feats or feature_y not in df.columns:
        feature_y = "PM10"
    if feature_x == feature_y:
        feature_y = "NO2" if feature_x != "NO2" else "PM10"

    scratch_k = max(2, min(6, int(scratch_k)))
    work_df = df.dropna(subset=[feature_x, feature_y]).reset_index(drop=True)
    raw_points = work_df[[feature_x, feature_y]].to_numpy(dtype=float)

    # Run 4A on standardized 2D space so scales don't distort Euclidean distance, and map centroids back to original units
    scaler = StandardScaler()
    scaled_points = scaler.fit_transform(raw_points)

    scratch_res = _manual_kmeans_fit(scaled_points, k=scratch_k, max_iterations=100, tolerance=1e-4, seed=RANDOM_SEED)
    labels_4a = scratch_res["labels"]
    init_cents_orig = scaler.inverse_transform(scratch_res["initial_centroids"])
    final_cents_orig = scaler.inverse_transform(scratch_res["final_centroids"])

    work_df["Cluster_4A"] = labels_4a
    profile_cols = [c for c in ["PM2_5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"] if c in work_df.columns]

    cluster_sizes_4a = [
        {"cluster": f"Cluster {c}", "cluster_id": int(c), "size": int((labels_4a == c).sum())}
        for c in range(scratch_k)
    ]

    pollution_profile_4a = []
    for c in range(scratch_k):
        sub = work_df[work_df["Cluster_4A"] == c]
        prof = {col: round(float(sub[col].mean()), 2) for col in profile_cols}
        prof["cluster"] = f"Cluster {c}"
        prof["size"] = int(len(sub))
        prof["dominant_category"] = str(sub["AQI_Category"].mode().iloc[0]) if len(sub) else "N/A"
        pollution_profile_4a.append(prof)

    city_dist_4a = (
        work_df.groupby(["Cluster_4A", "City"]).size().unstack(fill_value=0)
    )
    city_distribution_4a = [
        {"cluster": f"Cluster {int(idx)}", **{str(col): int(row[col]) for col in city_dist_4a.columns}}
        for idx, row in city_dist_4a.iterrows()
    ]

    station_dist_4a = (
        work_df.groupby(["Cluster_4A", "Station"]).size().unstack(fill_value=0)
    )
    station_distribution_4a = [
        {"cluster": f"Cluster {int(idx)}", **{str(col): int(row[col]) for col in station_dist_4a.columns}}
        for idx, row in station_dist_4a.iterrows()
    ]

    rng = np.random.default_rng(RANDOM_SEED)
    n_vis = min(1500, len(work_df))
    vis_idx = np.sort(rng.choice(len(work_df), size=n_vis, replace=False))

    scatter_4a = {
        "x": [round(float(raw_points[i, 0]), 2) for i in vis_idx],
        "y": [round(float(raw_points[i, 1]), 2) for i in vis_idx],
        "cluster": [int(labels_4a[i]) for i in vis_idx],
        "city": [str(work_df["City"].iloc[i]) for i in vis_idx],
        "station": [str(work_df["Station"].iloc[i]) for i in vis_idx],
        "aqi_category": [str(work_df["AQI_Category"].iloc[i]) for i in vis_idx],
        "centroids_x": [round(float(v), 2) for v in final_cents_orig[:, 0]],
        "centroids_y": [round(float(v), 2) for v in final_cents_orig[:, 1]],
    }

    assignment_4a = {
        "assignment": "4A",
        "title": "K-Means Clustering From Scratch (Manual NumPy)",
        "features": [feature_x, feature_y],
        "k": scratch_k,
        "initial_centroids": [[round(float(a), 3), round(float(b), 3)] for a, b in init_cents_orig],
        "final_centroids": [[round(float(a), 3), round(float(b), 3)] for a, b in final_cents_orig],
        "iteration_count": scratch_res["iteration_count"],
        "converged": scratch_res["converged"],
        "wcss_scaled": round(scratch_res["wcss"], 2),
        "iteration_history": scratch_res["iteration_history"],
        "cluster_sizes": cluster_sizes_4a,
        "pollution_profile": pollution_profile_4a,
        "city_distribution": city_distribution_4a,
        "station_distribution": station_distribution_4a,
        "scatter": scatter_4a,
        "preprocessing": f"StandardScaler on [{feature_x}, {feature_y}] -> Manual Euclidean Assignment & Centroid Update (inverse-transformed centroids)",
    }

    # ── Assignment 4B: K-Means with Elbow Method (K = 1..10) ──
    k_range = list(range(1, 11))
    elbow_rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        km.fit(scaled_points)
        elbow_rows.append({"k": k, "wcss": round(float(km.inertia_), 2)})

    detected_k = _detect_elbow_k(k_range, [r["wcss"] for r in elbow_rows])
    optimal_k = int(elbow_k_override) if (elbow_k_override and 2 <= elbow_k_override <= 10) else detected_k

    final_km = KMeans(n_clusters=optimal_k, random_state=RANDOM_SEED, n_init=10)
    labels_4b = final_km.fit_predict(scaled_points)
    cents_4b_orig = scaler.inverse_transform(final_km.cluster_centers_)
    work_df["Cluster_4B"] = labels_4b

    # Silhouette score (sampled for speed if large)
    sil_idx = rng.choice(len(scaled_points), size=min(3000, len(scaled_points)), replace=False)
    sil_4b = float(silhouette_score(scaled_points[sil_idx], labels_4b[sil_idx]))

    cluster_sizes_4b = [
        {"cluster": f"Cluster {c}", "cluster_id": int(c), "size": int((labels_4b == c).sum())}
        for c in range(optimal_k)
    ]

    pollution_profile_4b = []
    for c in range(optimal_k):
        sub = work_df[work_df["Cluster_4B"] == c]
        prof = {col: round(float(sub[col].mean()), 2) for col in profile_cols}
        prof["cluster"] = f"Cluster {c}"
        prof["size"] = int(len(sub))
        prof["centroid_x"] = round(float(cents_4b_orig[c, 0]), 2)
        prof["centroid_y"] = round(float(cents_4b_orig[c, 1]), 2)
        prof["dominant_category"] = str(sub["AQI_Category"].mode().iloc[0]) if len(sub) else "N/A"
        pollution_profile_4b.append(prof)

    # Crosstab with AQI Categories for post-clustering interpretation
    cat_ct = pd.crosstab(work_df["Cluster_4B"], work_df["AQI_Category"])
    aqi_distribution_4b = [
        {"cluster": f"Cluster {int(idx)}", **{str(col): int(row[col]) for col in cat_ct.columns}}
        for idx, row in cat_ct.iterrows()
    ]

    # Direct comparison between From-Scratch (4A) and sklearn KMeans at the same K = scratch_k
    km_same_k = KMeans(n_clusters=scratch_k, random_state=RANDOM_SEED, n_init=10)
    labels_same_k = km_same_k.fit_predict(scaled_points)
    ari_same_k = float(adjusted_rand_score(labels_4a, labels_same_k))

    scatter_4b = {
        "x": [round(float(raw_points[i, 0]), 2) for i in vis_idx],
        "y": [round(float(raw_points[i, 1]), 2) for i in vis_idx],
        "cluster": [int(labels_4b[i]) for i in vis_idx],
        "city": [str(work_df["City"].iloc[i]) for i in vis_idx],
        "station": [str(work_df["Station"].iloc[i]) for i in vis_idx],
        "aqi_category": [str(work_df["AQI_Category"].iloc[i]) for i in vis_idx],
        "centroids_x": [round(float(v), 2) for v in cents_4b_orig[:, 0]],
        "centroids_y": [round(float(v), 2) for v in cents_4b_orig[:, 1]],
    }

    assignment_4b = {
        "assignment": "4B",
        "title": "K-Means Clustering with Elbow Method",
        "features": [feature_x, feature_y],
        "elbow_curve": elbow_rows,
        "detected_elbow_k": detected_k,
        "selected_optimal_k": optimal_k,
        "silhouette_score": round(sil_4b, 4),
        "inertia_scaled": round(float(final_km.inertia_), 2),
        "cluster_sizes": cluster_sizes_4b,
        "pollution_profile": pollution_profile_4b,
        "aqi_category_crosstab": aqi_distribution_4b,
        "scatter": scatter_4b,
        "comparison_with_scratch": {
            "scratch_k": scratch_k,
            "scratch_wcss": round(scratch_res["wcss"], 2),
            "sklearn_same_k_wcss": round(float(km_same_k.inertia_), 2),
            "adjusted_rand_index": round(ari_same_k, 4),
            "summary": (
                f"At K={scratch_k}, manual from-scratch K-Means achieved WCSS={scratch_res['wcss']:.2f} "
                f"vs sklearn KMeans++ WCSS={km_same_k.inertia_:.2f} (ARI={ari_same_k:.4f})."
            ),
        },
        "preprocessing": f"StandardScaler on [{feature_x}, {feature_y}] -> Elbow Sweep K=1..10 -> KMeans(n_clusters={optimal_k})",
    }

    return {
        "assignment_4a": assignment_4a,
        "assignment_4b": assignment_4b,
    }

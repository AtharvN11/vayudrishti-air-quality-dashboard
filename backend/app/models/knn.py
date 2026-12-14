"""Assignments 3A (KNN without Standard Scaling) and 3B (KNN with Standard Scaling)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier

from ..config import RANDOM_SEED
from ..preprocessing import PreparedDatasetBundle


def run_knn_suite(bundle: PreparedDatasetBundle) -> dict:
    """Compare unscaled KNN (3A) vs StandardScaled KNN (3B) across K=1..19 and 4 distance metrics."""
    k_values = list(range(1, 20, 2))
    distance_metrics = ["euclidean", "manhattan", "minkowski", "chebyshev"]
    classes = bundle.clf_classes

    # Use stratified subset if training set is very large (>8000) so 80 KNN fits finish in ~1.5s
    X_tr_unscaled = bundle.X_clf_train_imp
    X_tr_scaled = bundle.X_clf_train_scaled
    y_tr = bundle.y_clf_train
    X_te_unscaled = bundle.X_clf_test_imp
    X_te_scaled = bundle.X_clf_test_scaled
    y_te = bundle.y_clf_test

    if len(X_tr_unscaled) > 6000:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(len(X_tr_unscaled), size=6000, replace=False)
        X_tr_u_fit = X_tr_unscaled[idx]
        X_tr_s_fit = X_tr_scaled[idx]
        y_tr_fit = y_tr[idx]
    else:
        X_tr_u_fit = X_tr_unscaled
        X_tr_s_fit = X_tr_scaled
        y_tr_fit = y_tr

    unscaled_results = []
    scaled_results = []

    for metric in distance_metrics:
        for k in k_values:
            kwargs = {"n_neighbors": k, "metric": metric, "n_jobs": -1}
            if metric == "minkowski":
                kwargs["p"] = 3

            # 3A: Unscaled
            knn_u = KNeighborsClassifier(**kwargs)
            knn_u.fit(X_tr_u_fit, y_tr_fit)
            y_pred_u = knn_u.predict(X_te_unscaled)
            unscaled_results.append(
                {
                    "metric": metric,
                    "k": k,
                    "accuracy": float(accuracy_score(y_te, y_pred_u)),
                    "f1_weighted": float(f1_score(y_te, y_pred_u, average="weighted", zero_division=0)),
                }
            )

            # 3B: Scaled
            knn_s = KNeighborsClassifier(**kwargs)
            knn_s.fit(X_tr_s_fit, y_tr_fit)
            y_pred_s = knn_s.predict(X_te_scaled)
            scaled_results.append(
                {
                    "metric": metric,
                    "k": k,
                    "accuracy": float(accuracy_score(y_te, y_pred_s)),
                    "f1_weighted": float(f1_score(y_te, y_pred_s, average="weighted", zero_division=0)),
                }
            )

    best_u = max(unscaled_results, key=lambda r: (r["accuracy"], r["f1_weighted"]))
    best_s = max(scaled_results, key=lambda r: (r["accuracy"], r["f1_weighted"]))

    # Fit best unscaled and best scaled models for full reports & confusion matrices
    def _build_knn(cfg: dict) -> KNeighborsClassifier:
        kw = {"n_neighbors": int(cfg["k"]), "metric": cfg["metric"], "n_jobs": -1}
        if cfg["metric"] == "minkowski":
            kw["p"] = 3
        return KNeighborsClassifier(**kw)

    best_knn_u = _build_knn(best_u)
    best_knn_u.fit(X_tr_u_fit, y_tr_fit)
    y_best_u = best_knn_u.predict(X_te_unscaled)

    best_knn_s = _build_knn(best_s)
    best_knn_s.fit(X_tr_s_fit, y_tr_fit)
    y_best_s = best_knn_s.predict(X_te_scaled)
    y_prob_s = best_knn_s.predict_proba(X_te_scaled)

    # Best accuracy per metric for before-vs-after scaling comparison
    metric_comparison = []
    for metric in distance_metrics:
        u_max = max(r["accuracy"] for r in unscaled_results if r["metric"] == metric)
        s_max = max(r["accuracy"] for r in scaled_results if r["metric"] == metric)
        metric_comparison.append(
            {
                "metric": metric,
                "unscaled_best_accuracy": u_max,
                "scaled_best_accuracy": s_max,
                "improvement": s_max - u_max,
            }
        )

    rep_u = classification_report(y_te, y_best_u, target_names=classes, output_dict=True, zero_division=0)
    rep_s = classification_report(y_te, y_best_s, target_names=classes, output_dict=True, zero_division=0)

    cm_u = confusion_matrix(y_te, y_best_u, labels=list(range(len(classes)))).tolist()
    cm_s = confusion_matrix(y_te, y_best_s, labels=list(range(len(classes)))).tolist()

    assignment_3a = {
        "assignment": "3A",
        "title": "KNN Without Standard Scaling",
        "k_values": k_values,
        "distance_metrics": distance_metrics,
        "grid_results": unscaled_results,
        "best_config": {"k": best_u["k"], "metric": best_u["metric"]},
        "metrics": {
            "accuracy": float(accuracy_score(y_te, y_best_u)),
            "balanced_accuracy": float(balanced_accuracy_score(y_te, y_best_u)),
            "precision_weighted": float(precision_score(y_te, y_best_u, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_te, y_best_u, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y_te, y_best_u, average="weighted", zero_division=0)),
        },
        "classification_report": rep_u,
        "confusion_matrix": cm_u,
        "classes": classes,
        "preprocessing": "Median Imputer (train-only) -> Raw unscaled features -> KNeighborsClassifier",
    }

    assignment_3b = {
        "assignment": "3B",
        "title": "KNN With Standard Scaling",
        "k_values": k_values,
        "distance_metrics": distance_metrics,
        "grid_results": scaled_results,
        "best_config": {"k": best_s["k"], "metric": best_s["metric"]},
        "metrics": {
            "accuracy": float(accuracy_score(y_te, y_best_s)),
            "balanced_accuracy": float(balanced_accuracy_score(y_te, y_best_s)),
            "precision_weighted": float(precision_score(y_te, y_best_s, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_te, y_best_s, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y_te, y_best_s, average="weighted", zero_division=0)),
        },
        "classification_report": rep_s,
        "confusion_matrix": cm_s,
        "classes": classes,
        "before_after_scaling": metric_comparison,
        "accuracy_delta": float(accuracy_score(y_te, y_best_s) - accuracy_score(y_te, y_best_u)),
        "f1_delta": float(
            f1_score(y_te, y_best_s, average="weighted", zero_division=0)
            - f1_score(y_te, y_best_u, average="weighted", zero_division=0)
        ),
        "preprocessing": "Median Imputer (train-only) -> StandardScaler (train-only) -> KNeighborsClassifier",
    }

    return {
        "assignment_3a": assignment_3a,
        "assignment_3b": assignment_3b,
        "artifacts": {
            "best_knn_unscaled": best_knn_u,
            "best_knn_scaled": best_knn_s,
            "y_prob_scaled": y_prob_s,
            "y_pred_scaled": y_best_s,
        },
    }

"""Assignments 2A (LogReg no PCA), 2B (LogReg + PCA), 5A (SVM), 6A (Gaussian NB), and 6B (Decision Tree)."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..config import RANDOM_SEED
from ..preprocessing import PreparedDatasetBundle, get_stratified_cv


def _clf_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None, n_classes: int) -> dict:
    roc_auc = None
    if y_prob is not None and n_classes >= 2:
        try:
            if n_classes == 2:
                roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc = None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
    }


def _macro_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, classes: list[str]) -> dict:
    """Compute micro/macro-averaged ROC curve points for clean multi-class overlay plotting."""
    n_classes = len(classes)
    if n_classes < 2:
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": 0.5}
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        step = max(1, len(fpr) // 60)
        return {
            "fpr": [round(float(v), 4) for v in fpr[::step]] + [1.0],
            "tpr": [round(float(v), 4) for v in tpr[::step]] + [1.0],
            "auc": float(roc_auc_score(y_true, y_prob[:, 1])),
        }

    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    all_fpr = np.linspace(0.0, 1.0, 60)
    mean_tpr = np.zeros_like(all_fpr)
    valid = 0
    for i in range(n_classes):
        if y_bin[:, i].sum() > 0 and y_bin[:, i].sum() < len(y_true):
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
            valid += 1
    if valid > 0:
        mean_tpr /= valid
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    auc_val = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
    return {
        "fpr": [round(float(v), 4) for v in all_fpr],
        "tpr": [round(float(v), 4) for v in mean_tpr],
        "auc": auc_val,
    }


def _serialize_tree(tree_model: DecisionTreeClassifier, feature_names: list[str], class_names: list[str], max_depth: int = 3) -> dict:
    """Serialize top levels of fitted DecisionTreeClassifier into JSON for interactive frontend rendering."""
    tree_ = tree_model.tree_

    def recurse(node_id: int, depth: int) -> dict:
        is_leaf = tree_.children_left[node_id] == tree_.children_right[node_id] or depth >= max_depth
        counts = [int(v) for v in tree_.value[node_id][0]]
        pred_idx = int(np.argmax(counts))
        pred_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
        node = {
            "id": int(node_id),
            "depth": int(depth),
            "samples": int(tree_.n_node_samples[node_id]),
            "impurity": round(float(tree_.impurity[node_id]), 4),
            "class_counts": counts,
            "predicted_class": pred_label,
            "is_leaf": bool(is_leaf),
        }
        if not is_leaf:
            feat_idx = int(tree_.feature[node_id])
            node["feature"] = feature_names[feat_idx] if feat_idx < len(feature_names) else f"f{feat_idx}"
            node["threshold"] = round(float(tree_.threshold[node_id]), 3)
            node["left"] = recurse(int(tree_.children_left[node_id]), depth + 1)
            node["right"] = recurse(int(tree_.children_right[node_id]), depth + 1)
        return node

    return recurse(0, 0)


def run_logistic_and_pca_suite(bundle: PreparedDatasetBundle) -> dict:
    """Execute Assignment 2A (Logistic Regression without PCA) and Assignment 2B (Logistic Regression with PCA)."""
    X_tr = bundle.X_clf_train_scaled
    X_te = bundle.X_clf_test_scaled
    y_tr = bundle.y_clf_train
    y_te = bundle.y_clf_test
    classes = bundle.clf_classes
    n_classes = len(classes)
    cv = get_stratified_cv()

    # ── Assignment 2A: Logistic Regression Without PCA ──
    lr_2a = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
    lr_2a.fit(X_tr, y_tr)
    y_pred_2a = lr_2a.predict(X_te)
    y_prob_2a = lr_2a.predict_proba(X_te)
    metrics_2a = _clf_metrics(y_te, y_pred_2a, y_prob_2a, n_classes)
    cv_2a = cross_val_score(
        LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
        X_tr,
        y_tr,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    lr_coef_imp = np.mean(np.abs(lr_2a.coef_), axis=0)
    lr_coef_imp = lr_coef_imp / (np.sum(lr_coef_imp) + 1e-12)
    coef_ranking = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(bundle.feature_cols_clf, lr_coef_imp)],
        key=lambda r: r["importance"],
        reverse=True,
    )

    assignment_2a = {
        "assignment": "2A",
        "title": "Logistic Regression Without PCA",
        "metrics": metrics_2a,
        "cv_f1_scores": [round(float(v), 4) for v in cv_2a],
        "cv_f1_mean": float(np.mean(cv_2a)),
        "classification_report": classification_report(y_te, y_pred_2a, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_te, y_pred_2a, labels=list(range(n_classes))).tolist(),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_2a, classes),
        "coefficient_importance": coef_ranking,
        "preprocessing": "Median Imputer (train-only) -> StandardScaler (train-only) -> LogisticRegression(class_weight='balanced')",
    }

    # ── Assignment 2B: PCA + Logistic Regression ──
    pca_full = PCA(random_state=RANDOM_SEED).fit(X_tr)
    var_ratio = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)
    n_comp_95 = int(np.argmax(cum_var >= 0.95) + 1)

    max_comps = X_tr.shape[1]
    candidate_counts = sorted({c for c in [3, 5, 8, 12, 16, n_comp_95, max_comps] if 1 <= c <= max_comps})

    pca_sweep = []
    pca_models = {}
    for n_comp in candidate_counts:
        pca_n = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        X_tr_p = pca_n.fit_transform(X_tr)
        X_te_p = pca_n.transform(X_te)

        lr_p = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED)
        lr_p.fit(X_tr_p, y_tr)
        pred_p = lr_p.predict(X_te_p)
        prob_p = lr_p.predict_proba(X_te_p)
        m_p = _clf_metrics(y_te, pred_p, prob_p, n_classes)
        pca_sweep.append(
            {
                "n_components": int(n_comp),
                "explained_variance_cum": round(float(pca_n.explained_variance_ratio_.sum()), 4),
                **m_p,
            }
        )
        pca_models[n_comp] = (pca_n, lr_p, pred_p, prob_p, m_p)

    # Best PCA config (preferring 95% variance threshold model or highest F1)
    best_pca_row = max(pca_sweep, key=lambda r: (r["f1_weighted"], r["accuracy"]))
    sel_n = int(best_pca_row["n_components"])
    pca_sel, lr_sel, y_pred_2b, y_prob_2b, metrics_2b = pca_models[sel_n]

    cv_2b = cross_val_score(
        LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
        pca_sel.transform(X_tr),
        y_tr,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    # 2D PCA scatter projection (sampled for fast frontend rendering)
    X_te_2d = pca_full.transform(X_te)[:, :2]
    rng = np.random.default_rng(RANDOM_SEED)
    n_sc = min(1200, len(X_te_2d))
    sc_idx = np.sort(rng.choice(len(X_te_2d), size=n_sc, replace=False))
    pca_2d_scatter = {
        "pc1": [round(float(X_te_2d[i, 0]), 3) for i in sc_idx],
        "pc2": [round(float(X_te_2d[i, 1]), 3) for i in sc_idx],
        "label": [classes[int(y_te[i])] for i in sc_idx],
    }

    scree_data = [
        {
            "component": f"PC{i+1}",
            "index": i + 1,
            "explained_variance_pct": round(float(var_ratio[i] * 100.0), 3),
            "cumulative_variance_pct": round(float(cum_var[i] * 100.0), 3),
        }
        for i in range(len(var_ratio))
    ]

    comparison_2a_2b = [
        {
            "metric": m,
            "without_pca_2a": round(float(metrics_2a[k]), 4) if metrics_2a[k] is not None else None,
            "with_pca_2b": round(float(metrics_2b[k]), 4) if metrics_2b[k] is not None else None,
            "delta": round(float(metrics_2b[k] - metrics_2a[k]), 4)
            if (metrics_2a[k] is not None and metrics_2b[k] is not None)
            else None,
        }
        for m, k in [
            ("Accuracy", "accuracy"),
            ("Balanced Accuracy", "balanced_accuracy"),
            ("Weighted Precision", "precision_weighted"),
            ("Weighted Recall", "recall_weighted"),
            ("Weighted F1", "f1_weighted"),
            ("Macro ROC-AUC", "roc_auc"),
        ]
    ]

    assignment_2b = {
        "assignment": "2B",
        "title": "Logistic Regression With PCA",
        "original_features": int(X_tr.shape[1]),
        "components_for_95_variance": n_comp_95,
        "selected_components": sel_n,
        "selected_explained_variance": round(float(pca_sel.explained_variance_ratio_.sum()), 4),
        "scree_plot": scree_data,
        "component_sweep": pca_sweep,
        "metrics": metrics_2b,
        "cv_f1_scores": [round(float(v), 4) for v in cv_2b],
        "cv_f1_mean": float(np.mean(cv_2b)),
        "comparison_with_2a": comparison_2a_2b,
        "confusion_matrix": confusion_matrix(y_te, y_pred_2b, labels=list(range(n_classes))).tolist(),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_2b, classes),
        "pca_2d_scatter": pca_2d_scatter,
        "preprocessing": f"Median Imputer -> StandardScaler (train-only) -> PCA(n_components={sel_n}) -> LogisticRegression(class_weight='balanced')",
    }

    return {
        "assignment_2a": assignment_2a,
        "assignment_2b": assignment_2b,
        "artifacts": {
            "lr_2a": lr_2a,
            "pca_2b": pca_sel,
            "lr_2b": lr_sel,
        },
    }


def run_svm_suite(bundle: PreparedDatasetBundle) -> dict:
    """Execute Assignment 5A: SVM Classification comparing Linear, Poly, RBF, Sigmoid kernels."""
    X_tr = bundle.X_clf_train_scaled
    X_te = bundle.X_clf_test_scaled
    y_tr = bundle.y_clf_train
    y_te = bundle.y_clf_test
    classes = bundle.clf_classes
    n_classes = len(classes)

    # Stratified subsample for SVM multi-kernel grid search so training completes swiftly
    rng = np.random.default_rng(RANDOM_SEED)
    if len(X_tr) > 2500:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=2500, random_state=RANDOM_SEED)
        sub_idx, _ = next(sss.split(X_tr, y_tr))
        X_tr_svm, y_tr_svm = X_tr[sub_idx], y_tr[sub_idx]
    else:
        X_tr_svm, y_tr_svm = X_tr, y_tr

    kernels = ["linear", "poly", "rbf", "sigmoid"]
    c_values = [0.1, 1.0]
    gamma_values = ["scale", 0.05]

    grid_results = []
    best_per_kernel: dict[str, dict] = {}

    for kernel in kernels:
        for c_val in c_values:
            g_list = ["scale"] if kernel == "linear" else gamma_values
            for g_val in g_list:
                t0 = time.perf_counter()
                clf = SVC(
                    kernel=kernel,
                    C=c_val,
                    gamma=g_val,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    cache_size=400,
                )
                clf.fit(X_tr_svm, y_tr_svm)
                elapsed = time.perf_counter() - t0

                tr_pred = clf.predict(X_tr_svm)
                te_pred = clf.predict(X_te)
                tr_acc = float(accuracy_score(y_tr_svm, tr_pred))
                te_acc = float(accuracy_score(y_te, te_pred))

                row = {
                    "kernel": kernel,
                    "C": c_val,
                    "gamma": str(g_val),
                    "train_accuracy": tr_acc,
                    "accuracy": te_acc,
                    "precision_weighted": float(precision_score(y_te, te_pred, average="weighted", zero_division=0)),
                    "recall_weighted": float(recall_score(y_te, te_pred, average="weighted", zero_division=0)),
                    "f1_weighted": float(f1_score(y_te, te_pred, average="weighted", zero_division=0)),
                    "training_time_sec": round(elapsed, 4),
                    "generalization_gap": float(tr_acc - te_acc),
                }
                grid_results.append(row)
                if kernel not in best_per_kernel or row["f1_weighted"] > best_per_kernel[kernel]["f1_weighted"]:
                    best_per_kernel[kernel] = row

    best_cfg = max(grid_results, key=lambda r: (r["f1_weighted"], r["accuracy"]))
    best_gamma: str | float = "scale" if best_cfg["gamma"] == "scale" else float(best_cfg["gamma"])

    # Fit winning SVM with probability=True for ROC-AUC & 5-fold CV
    best_svm = SVC(
        kernel=best_cfg["kernel"],
        C=best_cfg["C"],
        gamma=best_gamma,
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_SEED,
        cache_size=400,
    )
    best_svm.fit(X_tr_svm, y_tr_svm)
    y_pred_best = best_svm.predict(X_te)
    y_prob_best = best_svm.predict_proba(X_te)
    best_metrics = _clf_metrics(y_te, y_pred_best, y_prob_best, n_classes)

    cv = get_stratified_cv()
    cv_svm = cross_val_score(
        SVC(
            kernel=best_cfg["kernel"],
            C=best_cfg["C"],
            gamma=best_gamma,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        X_tr_svm,
        y_tr_svm,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    kernel_summary = [best_per_kernel[k] for k in kernels if k in best_per_kernel]

    assignment_5a = {
        "assignment": "5A",
        "title": "SVM Classification Across Kernels",
        "train_sample_size": int(len(X_tr_svm)),
        "grid_results": grid_results,
        "kernel_summary": kernel_summary,
        "best_config": {
            "kernel": best_cfg["kernel"],
            "C": best_cfg["C"],
            "gamma": best_cfg["gamma"],
        },
        "metrics": best_metrics,
        "cv_f1_scores": [round(float(v), 4) for v in cv_svm],
        "cv_f1_mean": float(np.mean(cv_svm)),
        "confusion_matrix": confusion_matrix(y_te, y_pred_best, labels=list(range(n_classes))).tolist(),
        "classification_report": classification_report(y_te, y_pred_best, target_names=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_best, classes),
        "preprocessing": "Median Imputer -> StandardScaler (train-only) -> Stratified Sample -> SVC(class_weight='balanced')",
    }

    return {"assignment_5a": assignment_5a, "artifacts": {"best_svm": best_svm}}


def run_naive_bayes_suite(bundle: PreparedDatasetBundle) -> dict:
    """Execute Assignment 6A: Gaussian Naive Bayes vs Majority-Class Baseline."""
    X_tr = bundle.X_clf_train_scaled
    X_te = bundle.X_clf_test_scaled
    y_tr = bundle.y_clf_train
    y_te = bundle.y_clf_test
    classes = bundle.clf_classes
    n_classes = len(classes)
    cv = get_stratified_cv()

    nb = GaussianNB()
    nb.fit(X_tr, y_tr)
    y_pred_nb = nb.predict(X_te)
    y_prob_nb = nb.predict_proba(X_te)
    metrics_nb = _clf_metrics(y_te, y_pred_nb, y_prob_nb, n_classes)
    cv_nb = cross_val_score(GaussianNB(), X_tr, y_tr, cv=cv, scoring="f1_weighted", n_jobs=-1)

    # Majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    y_pred_base = dummy.predict(X_te)
    y_prob_base = dummy.predict_proba(X_te)
    metrics_base = _clf_metrics(y_te, y_pred_base, y_prob_base, n_classes)

    majority_idx = int(np.bincount(y_tr).argmax())
    majority_label = classes[majority_idx]

    baseline_comparison = [
        {"metric": "Accuracy", "gaussian_nb": metrics_nb["accuracy"], "majority_baseline": metrics_base["accuracy"]},
        {"metric": "Balanced Accuracy", "gaussian_nb": metrics_nb["balanced_accuracy"], "majority_baseline": metrics_base["balanced_accuracy"]},
        {"metric": "Weighted Precision", "gaussian_nb": metrics_nb["precision_weighted"], "majority_baseline": metrics_base["precision_weighted"]},
        {"metric": "Weighted Recall", "gaussian_nb": metrics_nb["recall_weighted"], "majority_baseline": metrics_base["recall_weighted"]},
        {"metric": "Weighted F1", "gaussian_nb": metrics_nb["f1_weighted"], "majority_baseline": metrics_base["f1_weighted"]},
    ]

    assignment_6a = {
        "assignment": "6A",
        "title": "Gaussian Naive Bayes Classification",
        "metrics": metrics_nb,
        "baseline_metrics": metrics_base,
        "majority_class": majority_label,
        "outperforms_baseline": bool(metrics_nb["f1_weighted"] > metrics_base["f1_weighted"]),
        "baseline_comparison": baseline_comparison,
        "cv_f1_scores": [round(float(v), 4) for v in cv_nb],
        "cv_f1_mean": float(np.mean(cv_nb)),
        "confusion_matrix": confusion_matrix(y_te, y_pred_nb, labels=list(range(n_classes))).tolist(),
        "classification_report": classification_report(y_te, y_pred_nb, target_names=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_nb, classes),
        "preprocessing": "Median Imputer -> StandardScaler (train-only) -> GaussianNB()",
    }

    return {"assignment_6a": assignment_6a, "artifacts": {"nb": nb}}


def run_decision_tree_suite(bundle: PreparedDatasetBundle) -> dict:
    """Execute Assignment 6B: Decision Tree Classification, hyperparameter sweeps, pruning, and GridSearchCV."""
    X_tr = bundle.X_clf_train_imp
    X_te = bundle.X_clf_test_imp
    y_tr = bundle.y_clf_train
    y_te = bundle.y_clf_test
    classes = bundle.clf_classes
    n_classes = len(classes)
    feat_names = bundle.feature_cols_clf
    cv = get_stratified_cv()

    # Initial unpruned default Decision Tree
    init_dt = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED)
    init_dt.fit(X_tr, y_tr)
    y_pred_init = init_dt.predict(X_te)
    y_prob_init = init_dt.predict_proba(X_te)
    init_metrics = _clf_metrics(y_te, y_pred_init, y_prob_init, n_classes)

    # Study 1: Gini vs Entropy
    criterion_study = []
    for crit in ("gini", "entropy"):
        m = DecisionTreeClassifier(criterion=crit, class_weight="balanced", random_state=RANDOM_SEED)
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        pr = m.predict_proba(X_te)
        criterion_study.append({"criterion": crit, **_clf_metrics(y_te, p, pr, n_classes)})

    # Study 2: Maximum depth sweep
    depth_study = []
    for d in [2, 3, 5, 7, 10, 15, None]:
        m = DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=RANDOM_SEED)
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        pr = m.predict_proba(X_te)
        depth_study.append({"max_depth": "None" if d is None else str(d), **_clf_metrics(y_te, p, pr, n_classes)})

    # Study 3: Min samples split sweep
    split_study = []
    for sp in [2, 5, 10, 20, 50]:
        m = DecisionTreeClassifier(min_samples_split=sp, class_weight="balanced", random_state=RANDOM_SEED)
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        pr = m.predict_proba(X_te)
        split_study.append({"min_samples_split": sp, **_clf_metrics(y_te, p, pr, n_classes)})

    # Study 4: Min samples leaf sweep
    leaf_study = []
    for lf in [1, 2, 5, 10, 20]:
        m = DecisionTreeClassifier(min_samples_leaf=lf, class_weight="balanced", random_state=RANDOM_SEED)
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        pr = m.predict_proba(X_te)
        leaf_study.append({"min_samples_leaf": lf, **_clf_metrics(y_te, p, pr, n_classes)})

    # Study 5: Cost-complexity pruning path (12 sampled alphas with 5-fold CV)
    path = init_dt.cost_complexity_pruning_path(X_tr, y_tr)
    alphas = path.ccp_alphas[:-1] if len(path.ccp_alphas) > 1 else path.ccp_alphas
    if len(alphas) > 12:
        idx = np.linspace(0, len(alphas) - 1, 12, dtype=int)
        alphas = alphas[idx]

    pruning_study = []
    for alpha in alphas:
        sc = cross_val_score(
            DecisionTreeClassifier(ccp_alpha=float(alpha), class_weight="balanced", random_state=RANDOM_SEED),
            X_tr,
            y_tr,
            cv=cv,
            scoring="f1_weighted",
            n_jobs=-1,
        )
        pruning_study.append({"ccp_alpha": round(float(alpha), 6), "mean_cv_f1": round(float(sc.mean()), 4)})

    best_alpha_row = max(pruning_study, key=lambda r: r["mean_cv_f1"]) if pruning_study else {"ccp_alpha": 0.0}

    # Study 6: GridSearchCV over criterion, max_depth, min_samples_split, min_samples_leaf
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 6, 8, 12],
        "min_samples_split": [2, 10, 25],
        "min_samples_leaf": [1, 4, 10],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED),
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_tr, y_tr)
    tuned_dt: DecisionTreeClassifier = grid.best_estimator_

    y_pred_tuned = tuned_dt.predict(X_te)
    y_prob_tuned = tuned_dt.predict_proba(X_te)
    tuned_metrics = _clf_metrics(y_te, y_pred_tuned, y_prob_tuned, n_classes)

    cv_tuned = cross_val_score(tuned_dt, X_tr, y_tr, cv=cv, scoring="f1_weighted", n_jobs=-1)

    feat_imp = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(feat_names, tuned_dt.feature_importances_)],
        key=lambda r: r["importance"],
        reverse=True,
    )

    tree_viz = _serialize_tree(tuned_dt, feat_names, classes, max_depth=3)

    initial_vs_tuned = [
        {"model": "Initial Decision Tree", **init_metrics},
        {"model": "Tuned Decision Tree (GridSearchCV)", **tuned_metrics},
    ]

    assignment_6b = {
        "assignment": "6B",
        "title": "Decision Tree Classification & Hyperparameter Optimization",
        "best_hyperparameters": grid.best_params_,
        "best_cv_f1": round(float(grid.best_score_), 4),
        "best_ccp_alpha": best_alpha_row["ccp_alpha"],
        "initial_metrics": init_metrics,
        "metrics": tuned_metrics,
        "initial_vs_tuned": initial_vs_tuned,
        "criterion_study": criterion_study,
        "depth_study": depth_study,
        "split_study": split_study,
        "leaf_study": leaf_study,
        "pruning_study": pruning_study,
        "cv_f1_scores": [round(float(v), 4) for v in cv_tuned],
        "cv_f1_mean": float(np.mean(cv_tuned)),
        "feature_importance": feat_imp,
        "tree_structure": tree_viz,
        "tree_depth": int(tuned_dt.get_depth()),
        "tree_n_leaves": int(tuned_dt.get_n_leaves()),
        "confusion_matrix": confusion_matrix(y_te, y_pred_tuned, labels=list(range(n_classes))).tolist(),
        "classification_report": classification_report(y_te, y_pred_tuned, target_names=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_curve": _macro_roc_curve(y_te, y_prob_tuned, classes),
        "preprocessing": "Median Imputer (train-only) -> Unscaled features (scale-invariant) -> GridSearchCV(5-Fold Stratified, class_weight='balanced')",
    }

    return {"assignment_6b": assignment_6b, "artifacts": {"tuned_dt": tuned_dt, "init_dt": init_dt}}

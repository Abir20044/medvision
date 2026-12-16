import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..data import LABELS

CLASSIFIERS = {
    "Decision Tree": (lambda **p: DecisionTreeClassifier(class_weight="balanced", random_state=0, **p),
                      [{"max_depth": d, "min_samples_leaf": l} for d in (4, 6, 8, 12) for l in (20, 100)]),
    "SVM (RBF)": (lambda **p: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                                                   cache_size=1000, random_state=0, **p)),
                  [{"C": c, "gamma": "scale"} for c in (0.1, 1.0, 10.0)]),
    "Random Forest": (lambda **p: RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                         n_jobs=-1, random_state=0, **p),
                      [{"max_depth": d, "min_samples_leaf": l} for d in (10, None) for l in (5, 20)]),
}


def pathology_target(df):
    return (df[LABELS].sum(axis=1) > 0).astype(int).to_numpy()


def cnn_binary_score(pred_df):
    return pred_df[[f"p_{l}" for l in LABELS]].max(axis=1).to_numpy()


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def select_classifier(name, X_train, y_train, X_val, y_val, log=print):
    build, grid = CLASSIFIERS[name]
    results, best = [], None
    for params in grid:
        model = build(**params).fit(X_train, y_train)
        auc = roc_auc_score(y_val, scores(model, X_val))
        results.append({**params, "AUC_val": auc})
        log(f"  {name:14s} {params} → AUC val {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, params, model)
    return best[2], best[1], results


def binary_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    i = int(np.argmax(tpr - fpr))
    return float(thr[i]) if np.isfinite(thr[i]) else float(np.max(s))


def binary_metrics(y, s, threshold):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(s) >= threshold
    tp, fp = (pred & y).sum(), (pred & ~y).sum()
    fn, tn = (~pred & y).sum(), (~pred & ~y).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"AUC": roc_auc_score(y, s), "AUPRC": average_precision_score(y, s),
            "exactitude": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "spécificité": tn / max(tn + fp, 1),
            "F1": 2 * precision * recall / max(precision + recall, 1e-12),
            "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn)}


def bootstrap_auc(y, s, n=500, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5])


def paired_bootstrap_auc(y, s_a, s_b, n=500, seed=0):
    rng = np.random.default_rng(seed)
    y, s_a, s_b = np.asarray(y), np.asarray(s_a), np.asarray(s_b)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            diffs.append(roc_auc_score(y[idx], s_b[idx]) - roc_auc_score(y[idx], s_a[idx]))
    diffs = np.asarray(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return roc_auc_score(y, s_b) - roc_auc_score(y, s_a), np.percentile(diffs, [2.5, 97.5]), min(p, 1.0)

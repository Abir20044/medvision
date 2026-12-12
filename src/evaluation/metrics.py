import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from ..data import LABELS

MODEL_KEYS = {"resnet50": "resnet50", "densenet121": "densenet121", "vit-b16": "vit_b16", "swin-t": "swin_t"}
PREPROCESS_KEYS = {"none": "none", "clahe": "clahe", "mask": "mask", "clahe-mask": "clahe_mask"}


def parse_run(run):
    for key, model in MODEL_KEYS.items():
        if run.startswith(key + "-"):
            return model, PREPROCESS_KEYS[run[len(key) + 1:]]
    raise ValueError(f"Nom de run inconnu : {run}")


def fast_auc(y, p):
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(p)
    return (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr - fpr))
    return float(min(thr[i], 1.0))


def label_metrics(val_df, test_df):
    rows = []
    for label in LABELS:
        yv, pv = val_df[label].to_numpy(), val_df[f"p_{label}"].to_numpy()
        yt, pt = test_df[label].to_numpy(), test_df[f"p_{label}"].to_numpy()
        if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
            rows.append({"pathologie": label, "AUC": np.nan, "AUPRC": np.nan, "prévalence": yt.mean(), "seuil (val)": np.nan,
                         "precision": np.nan, "recall": np.nan, "spécificité": np.nan, "F1": np.nan,
                         "VP": 0, "FP": 0, "FN": 0, "VN": 0})
            continue
        thr = youden_threshold(yv, pv)
        pred = pt >= thr
        tp = int((pred & (yt == 1)).sum()); fp = int((pred & (yt == 0)).sum())
        fn = int((~pred & (yt == 1)).sum()); tn = int((~pred & (yt == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"pathologie": label, "AUC": roc_auc_score(yt, pt), "AUPRC": average_precision_score(yt, pt),
                     "prévalence": yt.mean(), "seuil (val)": thr, "precision": precision, "recall": recall,
                     "spécificité": tn / (tn + fp) if tn + fp else 0.0,
                     "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                     "VP": tp, "FP": fp, "FN": fn, "VN": tn})
    return pd.DataFrame(rows).set_index("pathologie")


def summary_metrics(per_label):
    cols = ["AUC", "AUPRC", "precision", "recall", "spécificité", "F1"]
    return per_label[cols].mean()


def bootstrap_mean_auc(test_df, n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = test_df[LABELS].to_numpy()
    p = test_df[[f"p_{l}" for l in LABELS]].to_numpy()
    means = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        means.append(np.nanmean([fast_auc(y[idx, j], p[idx, j]) for j in range(len(LABELS))]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(test_a, test_b, n=300, seed=0):
    merged = test_a.merge(test_b, on="image", suffixes=("_a", "_b"))
    y = merged[[f"{l}_a" for l in LABELS]].to_numpy()
    pa = merged[[f"p_{l}_a" for l in LABELS]].to_numpy()
    pb = merged[[f"p_{l}_b" for l in LABELS]].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        da = np.nanmean([fast_auc(y[idx, j], pa[idx, j]) for j in range(len(LABELS))])
        db = np.nanmean([fast_auc(y[idx, j], pb[idx, j]) for j in range(len(LABELS))])
        diffs.append(db - da)
    diffs = np.array(diffs)
    observed = np.nanmean([fast_auc(y[:, j], pb[:, j]) for j in range(len(LABELS))]) - \
        np.nanmean([fast_auc(y[:, j], pa[:, j]) for j in range(len(LABELS))])
    p_value = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"écart": float(observed), "IC95 bas": float(np.percentile(diffs, 2.5)),
            "IC95 haut": float(np.percentile(diffs, 97.5)), "p≈": min(p_value, 1.0)}

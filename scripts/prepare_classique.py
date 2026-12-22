import json
import os
import subprocess
import sys
import time
from getpass import getpass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_models import KAGGLE_USER, download, kaggle_exe
from src.data import LABELS
from src.evaluation import youden_threshold

OUT = ROOT / "models" / "classique"
DATA = OUT / "donnees"
CLASSIFIERS = {
    "svm": ("SVM (RBF)", lambda: make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced",
                                                                       cache_size=1000, random_state=0))),
    "arbre": ("Decision Tree", lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, class_weight="balanced",
                                                              random_state=0)),
    "rf": ("Random Forest", lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                                                           class_weight="balanced_subsample", random_state=0)),
}
KEY_FEATURES = ["forme_surface", "intensite_moyenne", "intensite_ecart_type", "intensite_entropie", "asymetrie_moyenne",
                "glcm_contrast_d1", "glcm_homogeneity_d1", "glcm_correlation_d1", "lbp_p8r1_9"]


def remote_files(dataset):
    r = subprocess.run([kaggle_exe(), "datasets", "files", f"{KAGGLE_USER}/{dataset}", "--page-size", "200"],
                       capture_output=True, text=True, timeout=300)
    names = []
    for line in r.stdout.splitlines()[2:]:
        parts = line.split()
        if parts:
            names.append(parts[0])
    return names


def fetch(dataset, filename):
    stem = filename.split(".")[0]
    local = [p for p in DATA.glob(f"{stem}.*") if p.stat().st_size > 0 and not p.name.endswith(".kaggle-partial")]
    if local:
        return local[0]
    candidates = [n for n in remote_files(dataset) if n.split("/")[-1].split(".")[0] == stem]
    if not candidates:
        raise RuntimeError(f"Aucun fichier « {stem} » dans {dataset}. Fichiers trouvés : {remote_files(dataset)[:20]}")
    name = candidates[0]
    path = download(dataset, name, DATA)
    return path


def scores(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def main():
    needed = ["features_train", "features_val", "train", "val"]
    if any(not list(DATA.glob(f"{f}.*")) for f in needed) and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = getpass("Token Kaggle : ").strip()
    print("Données :")
    feats = {s: pd.read_csv(fetch("medvision-classique", f"features_{s}.csv.gz")) for s in ("train", "val")}
    labels = {s: pd.read_csv(fetch("nih-chestxray14-splits", f"{s}.csv")) for s in ("train", "val")}
    features = [c for c in feats["train"].columns if c != "image"]
    medians = feats["train"][features].replace([np.inf, -np.inf], np.nan).median()
    data = {}
    for s in ("train", "val"):
        df = feats[s].merge(labels[s][["image"] + LABELS], on="image")
        X = df[features].replace([np.inf, -np.inf], np.nan).fillna(medians).to_numpy(np.float32)
        y = (df[LABELS].sum(axis=1) > 0).astype(int).to_numpy()
        data[s] = (X, y, df)
        print(f"  {s:5s} : {len(y)} radios, {y.mean():.1%} pathologiques")
    (Xtr, ytr, train_df), (Xva, yva, val_df) = data["train"], data["val"]
    reference = {f: {"sain": float(train_df.loc[ytr == 0, f].median()), "pathologique": float(train_df.loc[ytr == 1, f].median())}
                 for f in KEY_FEATURES if f in features}
    meta = {"features": features, "medians": medians.to_dict(), "reference": reference, "models": {}, "default": "svm"}
    for key, (label, build) in CLASSIFIERS.items():
        t0 = time.time()
        model = build().fit(Xtr, ytr)
        raw = scores(model, Xva)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, yva)
        calibration = {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}
        cal = np.interp(raw, calibration["x"], calibration["y"])
        threshold = youden_threshold(yva, cal)
        pred = cal >= threshold
        stats = {"auc_val": float(roc_auc_score(yva, raw)), "sensibilite": float((pred & (yva == 1)).sum() / (yva == 1).sum()),
                 "specificite": float((~pred & (yva == 0)).sum() / (yva == 0).sum())}
        joblib.dump(model, OUT / f"{key}.joblib")
        meta["models"][key] = {"label": label, "calibration": calibration, "threshold": float(threshold), **stats}
        print(f"  {label:14s} : AUC val {stats['auc_val']:.3f}, sensibilité {stats['sensibilite']:.2f}, "
              f"spécificité {stats['specificite']:.2f} ({time.time() - t0:.0f} s)")
    (OUT / "classique.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Terminé :", ", ".join(f"classique-{k}" for k in CLASSIFIERS))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()

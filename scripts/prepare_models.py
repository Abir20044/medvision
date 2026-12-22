import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from getpass import getpass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import LABELS
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_curve

from src.evaluation import youden_threshold

KAGGLE_USER = "mekaouiabir"
MODELS_DIR = ROOT / "models"
DEFAULT_RUNS = ["densenet121-none", "swin-t-none"]
TARGET_SPECIFICITY = 0.97


def specificity_threshold(y, p, target=TARGET_SPECIFICITY):
    fpr, tpr, thr = roc_curve(y, p)
    ok = [i for i in range(len(thr)) if 1 - fpr[i] >= target and thr[i] <= 1]
    return float(thr[ok[-1]]) if ok else 1.0


def calibrate(y, p):
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    return {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}


def apply_calibration(p, cal):
    return np.interp(p, cal["x"], cal["y"])


def rates(y, p, t):
    y = y.astype(bool)
    pred = p >= t
    return {"sensibilite": float((pred & y).sum() / max(y.sum(), 1)),
            "specificite": float((~pred & ~y).sum() / max((~y).sum(), 1))}


def kaggle_exe():
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle"))
    if not Path(exe).exists() and not shutil.which("kaggle"):
        sys.exit("Commande kaggle introuvable : pip install kaggle")
    return exe


def download(dataset, filename, dest):
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  téléchargement de {dataset}/{filename} depuis Kaggle...")
    try:
        r = subprocess.run([kaggle_exe(), "datasets", "download", "-d", f"{KAGGLE_USER}/{dataset}", "-f", filename,
                            "-p", str(dest), "--force"], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{dataset}/{filename} : téléchargement bloqué. Télécharge le fichier depuis kaggle.com et "
                           f"place-le dans {dest}")
    if r.returncode != 0:
        raise RuntimeError(f"{dataset}/{filename} : {(r.stdout + r.stderr).strip()[-300:]}")
    for partial in dest.glob("*.kaggle-partial"):
        partial.unlink()
    zipped = dest / f"{filename}.zip"
    if zipped.exists():
        with zipfile.ZipFile(zipped) as z:
            z.extractall(dest)
        zipped.unlink()
    if not (dest / filename).exists() or (dest / filename).stat().st_size == 0:
        raise RuntimeError(f"{filename} absent après téléchargement")
    return dest / filename


def main():
    parser = argparse.ArgumentParser(description="Télécharge les modèles entraînés et calcule leurs seuils de décision")
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    args = parser.parse_args()
    needs_kaggle = any(not ((MODELS_DIR / r / "best.pt").exists() and (MODELS_DIR / r / "best.pt").stat().st_size > 1_000_000
                            and (MODELS_DIR / r / f"{r}_val_predictions.csv").exists()) for r in args.runs)
    if needs_kaggle and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = getpass("Token Kaggle : ").strip()
    tmp = MODELS_DIR / "_tmp"
    for run in args.runs:
        out = MODELS_DIR / run
        print(f"{run} :")
        best = out / "best.pt"
        if best.exists() and best.stat().st_size > 1_000_000:
            print("  modèle déjà présent")
        else:
            download(f"medvision-run-{run}", "best.pt", out)
            print(f"  modèle téléchargé ({(out / 'best.pt').stat().st_size / 1e6:.0f} Mo)")
        local_val = out / f"{run}_val_predictions.csv"
        val = local_val if local_val.exists() else download("medvision-evaluation", f"{run}_val_predictions.csv", out)
        df = pd.read_csv(val)
        calibration, brier = {}, []
        for l in LABELS:
            y, raw = df[l].to_numpy(), df[f"p_{l}"].to_numpy()
            calibration[l] = calibrate(y, raw)
            df[f"p_{l}"] = apply_calibration(raw, calibration[l])
            brier.append((brier_score_loss(y, raw), brier_score_loss(y, df[f"p_{l}"])))
        print(f"  calibration isotonique : score de Brier moyen {np.mean([b[0] for b in brier]):.3f} → "
              f"{np.mean([b[1] for b in brier]):.3f} (plus bas = probabilités plus fiables)")
        modes = {"depistage": {l: youden_threshold(df[l], df[f"p_{l}"]) for l in LABELS},
                 "confirmation": {l: specificity_threshold(df[l], df[f"p_{l}"]) for l in LABELS}}
        for l in LABELS:
            modes["confirmation"][l] = max(modes["confirmation"][l], modes["depistage"][l])
        stats = {m: {l: rates(df[l].to_numpy(), df[f"p_{l}"].to_numpy(), t[l]) for l in LABELS} for m, t in modes.items()}
        (out / "thresholds.json").write_text(json.dumps({
            "run": run, "source": "prédictions de validation",
            "modes_description": {"depistage": "indice de Youden (sensibilité + spécificité maximales)",
                                  "confirmation": f"spécificité ≥ {TARGET_SPECIFICITY:.0%}"},
            "calibration": calibration, "prevalence": {l: float(df[l].mean()) for l in LABELS},
            "thresholds": modes["depistage"], "modes": modes, "stats": stats}, indent=2, ensure_ascii=False), encoding="utf-8")
        for m in modes:
            sens = sum(stats[m][l]["sensibilite"] for l in LABELS) / len(LABELS)
            spec = sum(stats[m][l]["specificite"] for l in LABELS) / len(LABELS)
            print(f"  seuils {m:12s} : sensibilité moyenne {sens:.2f}, spécificité moyenne {spec:.2f}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("Terminé. Modèles disponibles :", sorted(p.parent.name for p in MODELS_DIR.glob("*/best.pt") if p.stat().st_size > 1_000_000))


if __name__ == "__main__":
    main()

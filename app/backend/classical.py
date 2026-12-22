import json
import threading
import time

import cv2
import joblib
import numpy as np

from .config import MODELS_DIR

from src.classical import extract_features
from src.classical.features import lung_mask
from src.preprocessing import clahe

CLASSICAL_DIR = MODELS_DIR / "classique"


class ClassicalModel:
    family = "Classique"
    mode = "classique"

    def __init__(self, key, meta):
        self.key = key
        self.run = f"classique-{key}"
        self.meta = meta
        self.cfg = meta["models"][key]
        self.label = self.cfg["label"]
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = joblib.load(CLASSICAL_DIR / f"{self.key}.joblib")
            return self._model

    def predict(self, img):
        t0 = time.perf_counter()
        feats = extract_features(img)
        x = np.array([[feats.get(f, np.nan) for f in self.meta["features"]]], dtype=np.float32)
        medians = np.array([self.meta["medians"][f] for f in self.meta["features"]], dtype=np.float32)
        x = np.where(np.isfinite(x), x, medians)
        model = self.model
        raw = float(model.predict_proba(x)[0, 1] if hasattr(model, "predict_proba") else model.decision_function(x)[0])
        cal = self.cfg["calibration"]
        p = float(np.interp(raw, cal["x"], cal["y"]))
        anomaly = p >= self.cfg["threshold"]
        enhanced = clahe(img)
        mask, failed = lung_mask(enhanced)
        overlay = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        tint = overlay.copy()
        tint[mask] = (56, 189, 248)
        overlay = cv2.addWeighted(tint, 0.35, overlay, 0.65, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (56, 189, 248), 1, lineType=cv2.LINE_AA)
        results = {
            "mode": "classique", "probability": p, "raw_score": raw, "threshold": self.cfg["threshold"],
            "verdict": "anomalie" if anomaly else "normal", "segmentation_failed": bool(failed),
            "features": {f: float(feats[f]) for f in self.meta["reference"] if f in feats},
            "reference": self.meta["reference"],
            "validation": {k: self.cfg[k] for k in ("auc_val", "sensibilite", "specificite")},
            "predictions": [], "positives": [], "suspicion_elevee": [], "a_surveiller": [], "calibrated": True,
        }
        return results, int((time.perf_counter() - t0) * 1000), {"mask": overlay}

    def info(self):
        return {"run": self.run, "label": self.label, "family": self.family,
                "default": False, "thresholds_from_validation": True}


_cache = {}


def classical_models():
    path = CLASSICAL_DIR / "classique.json"
    if not path.exists():
        return {}
    stamp = path.stat().st_mtime
    if _cache.get("stamp") != stamp:
        meta = json.loads(path.read_text(encoding="utf-8"))
        _cache["stamp"] = stamp
        _cache["models"] = {f"classique-{k}": ClassicalModel(k, meta) for k in meta["models"]
                            if (CLASSICAL_DIR / f"{k}.joblib").exists()}
    return _cache["models"]

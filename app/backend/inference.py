import json
import sys
import threading
import time

import cv2
import numpy as np
import torch

from .config import DEFAULT_MODEL, MIN_PROBA_HIGH, MIN_PROBA_WATCH, MODELS_DIR, ROOT_DIR

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import LABELS
from src.evaluation import parse_run
from src.models import create_model
from src.xai import GradCAM, cam_to_image, overlay_cam, prepare_input, target_layer_for

from .classical import classical_models

IMAGE_SIZE = 256
RUN_LABELS = {
    "swin-t-none": ("Swin-T", "Transformer"),
    "vit-b16-none": ("ViT-B/16", "Transformer"),
    "densenet121-none": ("DenseNet-121", "CNN"),
    "densenet121-clahe": ("DenseNet-121 + CLAHE", "CNN"),
    "resnet50-none": ("ResNet-50", "CNN"),
}


class ImageError(ValueError):
    pass


def load_xray(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageError("Fichier illisible : envoyez une image PNG ou JPEG")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if min(img.shape) < 64:
        raise ImageError("Image trop petite (minimum 64 pixels de côté)")
    return cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


class DeepModel:
    mode = "deep"

    def __init__(self, run):
        self.run = run
        self.dir = MODELS_DIR / run
        self.label, self.family = RUN_LABELS.get(run, (run, "CNN" if run.startswith(("resnet", "densenet")) else "Transformer"))
        self.model_name, _ = parse_run(run)
        path = self.dir / "thresholds.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.thresholds = data.get("thresholds", {l: 0.5 for l in LABELS})
        modes = data.get("modes", {})
        self.confirmation = modes.get("confirmation", self.thresholds)
        self.stats = data.get("stats", {})
        self.calibration = data.get("calibration", {})
        self.prevalence = data.get("prevalence", {})
        self.thresholds_from_validation = path.exists()
        self._model = None
        self._lock = threading.Lock()
        self._cam_lock = threading.Lock()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                model = create_model(self.model_name, pretrained=False)
                state = torch.load(self.dir / "best.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(state["model"])
                self._model = model.eval()
            return self._model

    def predict(self, img):
        t0 = time.perf_counter()
        with torch.no_grad():
            raw = torch.sigmoid(self.model(prepare_input(img)))[0].numpy()
        ranking = sorted((self._describe(l, float(r)) for l, r in zip(LABELS, raw)),
                         key=lambda r: r["probability"], reverse=True)
        results = {"predictions": ranking,
                   "suspicion_elevee": [r["label"] for r in ranking if r["level"] == "élevée"],
                   "a_surveiller": [r["label"] for r in ranking if r["level"] == "à surveiller"],
                   "positives": [r["label"] for r in ranking if r["positive"]],
                   "thresholds_from_validation": self.thresholds_from_validation,
                   "calibrated": bool(self.calibration)}
        return results, int((time.perf_counter() - t0) * 1000), {}

    def _describe(self, label, raw):
        cal = self.calibration.get(label)
        p = float(np.interp(raw, cal["x"], cal["y"])) if cal else raw
        t_dep = max(float(self.thresholds[label]), MIN_PROBA_WATCH)
        t_conf = max(float(self.confirmation[label]), MIN_PROBA_HIGH, t_dep)
        level = "élevée" if p >= t_conf else "à surveiller" if p >= t_dep else "faible"
        return {"label": label, "probability": p, "raw_probability": raw, "prevalence": self.prevalence.get(label),
                "threshold": t_dep, "threshold_confirmation": t_conf,
                "level": level, "positive": p >= t_dep, "stats": {m: self.stats[m][label] for m in self.stats}}

    def gradcam(self, img, label):
        with self._cam_lock:
            tool = GradCAM(self.model, target_layer_for(self.model_name, self.model))
            try:
                cam, _ = tool(prepare_input(img), LABELS.index(label))
            finally:
                tool.remove()
        cam = cam_to_image(cam, IMAGE_SIZE)
        py, px = np.unravel_index(int(np.argmax(cam)), cam.shape)
        return overlay_cam(img, cam), (int(px), int(py))

    def info(self):
        return {"run": self.run, "label": self.label, "family": self.family, "default": self.run == DEFAULT_MODEL,
                "thresholds_from_validation": self.thresholds_from_validation}


_registry = {}


def available_models():
    runs = sorted(p.parent.name for p in MODELS_DIR.glob("*/best.pt") if p.stat().st_size > 1_000_000) if MODELS_DIR.exists() else []
    for run in runs:
        if run not in _registry:
            try:
                _registry[run] = DeepModel(run)
            except ValueError:
                continue
    models = {run: _registry[run] for run in runs if run in _registry}
    models.update(classical_models())
    return models


def get_model(run=None):
    models = available_models()
    if not models:
        return None
    if run:
        return models.get(run)
    return models.get(DEFAULT_MODEL) or next(iter(models.values()))

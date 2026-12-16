import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from ..preprocessing import clahe, segment_lungs

GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 3)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
LBP_CONFIGS = ((8, 1), (8, 3))
MIN_MASK_RATIO = 0.05
FEATURE_GROUPS = ("forme", "intensite", "asymetrie", "glcm", "lbp")


def feature_group(name):
    return name.split("_")[0]


def lung_mask(enhanced):
    mask = segment_lungs(enhanced, method="otsu", enhance_first=False, post="simple") > 0
    failed = mask.mean() < MIN_MASK_RATIO
    if failed:
        mask = np.zeros_like(mask)
        h, w = mask.shape
        mask[h // 8:7 * h // 8, w // 8:7 * w // 8] = True
    return mask, failed


def _intensity(values, prefix):
    values = values.astype(np.float32)
    hist = np.bincount(values.astype(np.uint8), minlength=256) / max(values.size, 1)
    nz = hist[hist > 0]
    p10, p25, p50, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90])
    return {f"{prefix}_moyenne": values.mean(), f"{prefix}_ecart_type": values.std(),
            f"{prefix}_asymetrie_stat": skew(values) if values.std() > 0 else 0.0,
            f"{prefix}_aplatissement": kurtosis(values) if values.std() > 0 else 0.0,
            f"{prefix}_entropie": -(nz * np.log2(nz)).sum(),
            f"{prefix}_p10": p10, f"{prefix}_p25": p25, f"{prefix}_p50": p50, f"{prefix}_p75": p75,
            f"{prefix}_p90": p90, f"{prefix}_iqr": p75 - p25}


def _glcm(img, mask):
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop, m = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    q = (crop.astype(np.int32) * GLCM_LEVELS // 256 + 1).astype(np.uint8)
    q[~m] = 0
    glcm = graycomatrix(q, GLCM_DISTANCES, GLCM_ANGLES, levels=GLCM_LEVELS + 1, symmetric=True, normed=False)
    glcm = glcm[1:, 1:].astype(np.float64)
    glcm /= np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1)
    out = {}
    for prop in GLCM_PROPS:
        values = graycoprops(glcm, prop)
        for i, d in enumerate(GLCM_DISTANCES):
            out[f"glcm_{prop.lower()}_d{d}"] = float(np.nan_to_num(values[i].mean()))
    return out


def _lbp(img, mask):
    out = {}
    for p, r in LBP_CONFIGS:
        codes = local_binary_pattern(img, p, r, method="uniform")[mask].astype(np.int32)
        hist = np.bincount(codes, minlength=p + 2) / max(codes.size, 1)
        out.update({f"lbp_p{p}r{r}_{k}": v for k, v in enumerate(hist)})
    return out


def extract_features(img):
    enhanced = clahe(img)
    mask, failed = lung_mask(enhanced)
    h, w = mask.shape
    left, right = mask.copy(), mask.copy()
    left[:, w // 2:] = False
    right[:, :w // 2] = False
    n_comp = cv2.connectedComponents(mask.astype(np.uint8))[0] - 1
    feats = {"forme_surface": mask.mean(), "forme_composantes": n_comp, "forme_echec_masque": float(failed),
             "forme_ratio_gauche_droite": left.sum() / max(right.sum(), 1)}
    feats.update(_intensity(enhanced[mask], "intensite"))
    vl = enhanced[left].astype(np.float32) if left.any() else np.zeros(1, np.float32)
    vr = enhanced[right].astype(np.float32) if right.any() else np.zeros(1, np.float32)
    feats.update({"asymetrie_moyenne": abs(vl.mean() - vr.mean()), "asymetrie_ecart_type": abs(vl.std() - vr.std()),
                  "asymetrie_mediane": abs(np.median(vl) - np.median(vr))})
    feats.update(_glcm(enhanced, mask))
    feats.update(_lbp(enhanced, mask))
    return {k: float(v) for k, v in feats.items()}


def _one(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return extract_features(img)


def extract_split(img_dir, names, workers=None, chunksize=64):
    paths = [os.path.join(img_dir, n) for n in names]
    workers = workers or os.cpu_count()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_one, paths, chunksize=chunksize))
    keep = [i for i, r in enumerate(rows) if r is not None]
    df = pd.DataFrame([rows[i] for i in keep])
    df.insert(0, "image", [names[i] for i in keep])
    return df

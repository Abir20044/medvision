import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import clear_border

from .contrast import to_uint8, clahe


def _blur(img, blur):
    img = to_uint8(img)
    return cv2.GaussianBlur(img, (blur, blur), 0) if blur else img


def otsu_mask(img, blur=5):
    _, mask = cv2.threshold(_blur(img, blur), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def adaptive_mask(img, block_size=101, c=2, blur=5):
    return cv2.adaptiveThreshold(_blur(img, blur), 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, c)


def kmeans_mask(img, k=3, blur=5, seed=0):
    b = _blur(img, blur)
    data = b.reshape(-1, 1).astype(np.float32)
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(b.shape)
    order = np.argsort(centers.ravel())
    for j in range(1, k):
        mask = np.isin(labels, order[:j]).astype(np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(5))
        if clear_border(opened.astype(bool)).sum() >= 0.05 * mask.size:
            return mask
    return (labels == order[0]).astype(np.uint8)


SEGMENTATION_METHODS = {"otsu": otsu_mask, "adaptive": adaptive_mask, "kmeans": kmeans_mask}


def _kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _largest_components(mask, n_components, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1][:n_components]
    keep = [i + 1 for i in order if areas[i] >= min_area]
    return np.isin(labels, keep).astype(np.uint8)


def postprocess(mask, open_size=5, close_size=11, n_components=2, min_area_ratio=0.01):
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    min_area = min_area_ratio * mask.size
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(open_size))
    inner = clear_border(opened.astype(bool)).astype(np.uint8)
    candidate = inner if inner.sum() >= min_area else opened
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, _kernel(close_size))
    lungs = _largest_components(candidate, n_components, min_area)
    return ndi.binary_fill_holes(lungs).astype(np.uint8)


def segment_lungs(img, method="otsu", enhance_first=True, post=True, **kwargs):
    img = to_uint8(img)
    if enhance_first:
        img = clahe(img)
    mask = SEGMENTATION_METHODS[method](img, **kwargs)
    return postprocess(mask) if post else mask


def apply_mask(img, mask, dilate=7):
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    if dilate:
        mask = cv2.dilate(mask, _kernel(dilate))
    return (to_uint8(img) * mask).astype(np.uint8)


def dice(pred, gt):
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2.0 * (p & g).sum() / s)


def iou(pred, gt):
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    u = (p | g).sum()
    return 1.0 if u == 0 else float((p & g).sum() / u)


def overlay(img, mask, color=(255, 60, 60), alpha=0.35):
    rgb = cv2.cvtColor(to_uint8(img), cv2.COLOR_GRAY2RGB)
    m = np.asarray(mask) > 0
    layer = rgb.copy()
    layer[m] = color
    out = cv2.addWeighted(layer, alpha, rgb, 1 - alpha, 0)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, 1)
    return out

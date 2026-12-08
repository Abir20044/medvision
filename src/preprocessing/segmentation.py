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
        if postprocess_anatomical(mask).sum() >= 0.05 * mask.size:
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


def _touches(stats, i, shape, sides):
    x, y, w, h = stats[i, :4]
    H, W = shape
    hits = {"top": y == 0, "bottom": y + h >= H, "left": x == 0, "right": x + w >= W}
    return any(hits[s] for s in sides)


def _split_merged(comp):
    H, W = comp.shape
    a, b = int(0.3 * W), int(0.7 * W)
    cols = comp[:, a:b].sum(axis=0)
    if cols.size == 0:
        return comp
    cut = a + int(np.argmin(cols))
    out = comp.copy()
    out[:, max(cut - 2, 0):cut + 3] = 0
    return out


def _pick_lungs(mask, min_area_ratio=0.01, max_area_ratio=0.35):
    H, W = mask.shape
    total = H * W
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best = {"left": (0, None), "right": (0, None)}
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area_ratio * total:
            continue
        comp = (labels == i).astype(np.uint8)
        x, y, w, h = stats[i, :4]
        if w > 0.5 * W and not _touches(stats, i, (H, W), ("left", "right", "bottom")):
            sub_mask = _split_merged(comp)
            if sub_mask.sum() < comp.sum() and cv2.connectedComponents(sub_mask)[0] - 1 >= 2:
                for side, (a, c) in _pick_lungs(sub_mask, min_area_ratio, max_area_ratio).items():
                    if c is not None and a > best[side][0]:
                        best[side] = (a, c)
                continue
        if area > max_area_ratio * total:
            continue
        if _touches(stats, i, (H, W), ("left", "right", "bottom")):
            continue
        cx, cy = cents[i]
        if abs(cx - W / 2) < 0.08 * W or not (0.15 * H <= cy <= 0.8 * H):
            continue
        side = "left" if cx < W / 2 else "right"
        if area > best[side][0]:
            best[side] = (area, comp)
    return best


def postprocess_anatomical(mask, open_sizes=(5, 9, 15), close_size=11, min_area_ratio=0.01, max_area_ratio=0.35):
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    chosen = None
    for k in open_sizes:
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(k))
        best = _pick_lungs(opened, min_area_ratio, max_area_ratio)
        found = [c for _, c in best.values() if c is not None]
        if chosen is None or len(found) > len(chosen):
            chosen = found
        if len(found) == 2:
            break
    out = np.zeros_like(mask)
    for comp in chosen:
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, _kernel(close_size))
        out |= ndi.binary_fill_holes(comp).astype(np.uint8)
    return out


def segment_lungs(img, method="otsu", enhance_first=True, post="anatomical", **kwargs):
    img = to_uint8(img)
    if enhance_first:
        img = clahe(img)
    mask = SEGMENTATION_METHODS[method](img, **kwargs)
    if post == "anatomical":
        return postprocess_anatomical(mask)
    if post == "simple":
        return postprocess(mask)
    return mask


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


def rle_decode(rle, height, width):
    mask = np.zeros(height * width, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        runs = np.asarray(rle.split(), dtype=np.int64)
        for start, length in zip(runs[0::2] - 1, runs[1::2]):
            mask[start:start + length] = 1
    return mask.reshape(height, width)


def chexmask_lungs(left_rle, right_rle, height, width, size=None):
    left = rle_decode(left_rle, height, width)
    right = rle_decode(right_rle, height, width)
    if left.any() and right.any():
        ly, lx = np.argwhere(left).mean(axis=0)
        ry, rx = np.argwhere(right).mean(axis=0)
        if abs(ly - ry) > abs(lx - rx):
            left, right = left.T, right.T
    mask = (left | right).astype(np.uint8)
    if size:
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return mask
import cv2
import numpy as np
from skimage.measure import shannon_entropy


def to_uint8(img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.shape[2] == 3 else cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return img


def linear_stretch(img, low=2, high=98):
    img = to_uint8(img)
    lo, hi = np.percentile(img, (low, high))
    if hi <= lo:
        return img.copy()
    out = (img.astype(np.float32) - lo) * 255.0 / (hi - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma_correction(img, gamma=0.8):
    img = to_uint8(img)
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def histogram_equalization(img):
    return cv2.equalizeHist(to_uint8(img))


def clahe(img, clip_limit=2.0, tile_grid=8):
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)).apply(to_uint8(img))


def denoise(img, method="median", ksize=3):
    img = to_uint8(img)
    if method == "median":
        return cv2.medianBlur(img, ksize)
    if method == "gaussian":
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    return img.copy()


def _identity(img):
    return to_uint8(img).copy()


CONTRAST_METHODS = {
    "original": _identity,
    "stretch": linear_stretch,
    "gamma": gamma_correction,
    "equalize": histogram_equalization,
    "clahe": clahe,
}


def enhance(img, method="clahe", denoise_method=None, ksize=3, **kwargs):
    img = to_uint8(img)
    if denoise_method:
        img = denoise(img, denoise_method, ksize)
    return CONTRAST_METHODS[method](img, **kwargs)


def contrast_metrics(img):
    img = to_uint8(img)
    return {"mean": float(img.mean()), "std": float(img.std()), "entropy": float(shannon_entropy(img))}

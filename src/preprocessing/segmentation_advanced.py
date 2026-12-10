import time

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import gaussian, sobel, threshold_sauvola
from skimage.segmentation import morphological_chan_vese, watershed

from .contrast import clahe, to_uint8
from .segmentation import adaptive_mask, postprocess


def _kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _prepare(img, clip=None):
    img = to_uint8(img)
    return clahe(img, clip_limit=clip) if clip else img


# Baseline : seuillage adaptatif gaussien + post-traitement simple (paramètres modifiables)
def adaptive_threshold_segmentation(img, block_size=101, c=2, blur=5, clip=None):
    return postprocess(adaptive_mask(_prepare(img, clip), block_size=block_size, c=c, blur=blur))


# Seuillage local de Sauvola : seuil = moyenne locale * (1 + k * (écart-type local / R - 1))
def sauvola_segmentation(img, window_size=101, k=0.2, blur=5, clip=None):
    img = _prepare(img, clip)
    smooth = cv2.GaussianBlur(img, (blur, blur), 0) if blur else img
    thresh = threshold_sauvola(smooth, window_size=window_size, k=k)
    return postprocess((smooth < thresh).astype(np.uint8))


# Contours actifs (Chan-Vese morphologique) initialisés par le masque adaptatif.
# constrain limite l'évolution à une bande autour de l'initialisation pour éviter les fuites vers le fond.
def chan_vese_segmentation(img, init_mask=None, num_iter=50, smoothing=2, lambda1=1.0, lambda2=1.0,
                           constrain=15, clip=None, init_params=None):
    img = _prepare(img, clip)
    if init_mask is None:
        init_mask = adaptive_threshold_segmentation(img, **(init_params or {}))
    if init_mask.sum() == 0:
        return init_mask
    level_set = morphological_chan_vese(img.astype(np.float32) / 255.0, num_iter=num_iter,
                                        init_level_set=init_mask.astype(np.int8), smoothing=smoothing,
                                        lambda1=lambda1, lambda2=lambda2).astype(np.uint8)
    if constrain:
        level_set &= cv2.dilate(init_mask, _kernel(constrain))
    return postprocess(level_set)


# Watershed à marqueurs : intérieur sûr = masque initial érodé, fond sûr = complément du masque dilaté.
# La zone incertaine entre les deux est attribuée selon le gradient de l'image.
def watershed_segmentation(img, init_mask=None, fg_erode=7, bg_dilate=15, sigma=1.0, clip=None, init_params=None):
    img = _prepare(img, clip)
    if init_mask is None:
        init_mask = adaptive_threshold_segmentation(img, **(init_params or {}))
    if init_mask.sum() == 0:
        return init_mask
    fg = cv2.erode(init_mask, _kernel(fg_erode)) if fg_erode else init_mask
    if fg.sum() == 0:
        fg = init_mask
    markers = np.zeros(img.shape, np.int32)
    markers[cv2.dilate(init_mask, _kernel(bg_dilate)) == 0] = 1
    labels, _ = ndi.label(fg)
    markers[labels > 0] = labels[labels > 0] + 1
    gradient = sobel(gaussian(img / 255.0, sigma=sigma))
    return postprocess((watershed(gradient, markers) > 1).astype(np.uint8))


# Statistiques globales utilisées pour l'adaptation des paramètres image par image
def image_stats(img):
    img = to_uint8(img).astype(np.float32)
    lap = cv2.Laplacian(img, cv2.CV_32F)
    hist = np.bincount(img.astype(np.uint8).ravel(), minlength=256) / img.size
    entropy = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    return {"mean": float(img.mean()), "std": float(img.std()), "local_contrast": float(np.abs(lap).mean()),
            "entropy": entropy}


# Choix des paramètres selon le contraste global de l'image : la table (bornes + paramètres par classe)
# est apprise sur l'ensemble de validation uniquement.
def adaptive_parameter_selection(img, edges, params_by_bin, stat="std"):
    value = image_stats(img)[stat]
    return params_by_bin[int(np.searchsorted(edges, value))]


def adaptive_by_stats_segmentation(img, edges, params_by_bin, stat="std"):
    return adaptive_threshold_segmentation(img, **adaptive_parameter_selection(img, edges, params_by_bin, stat))


SEGMENTERS = {
    "adaptive": adaptive_threshold_segmentation,
    "sauvola": sauvola_segmentation,
    "chan_vese": chan_vese_segmentation,
    "watershed": watershed_segmentation,
    "adaptive_by_stats": adaptive_by_stats_segmentation,
}


def timed(fn, img, **params):
    start = time.perf_counter()
    mask = fn(img, **params)
    return mask, time.perf_counter() - start


# Catégorisation automatique des échecs (Dice < 0,5) en 4 classes, à partir de la prédiction et de la référence
def failure_category(img, pred, gt, low_contrast_std=None):
    pred, gt = pred > 0, gt > 0
    inter = (pred & gt).sum()
    precision = inter / max(pred.sum(), 1)
    recall = inter / max(gt.sum(), 1)
    n_pred = cv2.connectedComponents(pred.astype(np.uint8))[0] - 1
    n_gt = cv2.connectedComponents(gt.astype(np.uint8))[0] - 1
    if pred.sum() == 0:
        return "A. Poumons incomplets"
    if low_contrast_std is not None and to_uint8(img).std() < low_contrast_std:
        return "D. Faible contraste"
    if n_pred == 1 and n_gt >= 2 and pred.sum() > 0.6 * gt.sum():
        return "C. Poumons fusionnés"
    if precision < 0.6:
        return "B. Inclusion de structures voisines"
    if recall < 0.6:
        return "A. Poumons incomplets"
    return "D. Faible contraste"

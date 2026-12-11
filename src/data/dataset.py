import glob
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from ..preprocessing import apply_mask, clahe, watershed_segmentation

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
PREPROCESSINGS = ("none", "clahe", "mask", "clahe_mask")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
WATERSHED_PARAMS = {"fg_erode": 11, "bg_dilate": 25, "sigma": 2.0}


def find_image_dir(root):
    return next(dp for dp, _, fs in os.walk(root) if any(f.endswith(".png") for f in fs))


def find_splits(root):
    return {s: glob.glob(f"{root}/**/{s}.csv", recursive=True)[0] for s in ("train", "val", "test")}


def build_transforms(train, size=224):
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.RandomAffine(degrees=7, translate=(0.03, 0.03)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.CenterCrop(size),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _mask_path(mask_dir, name):
    return os.path.join(mask_dir, name)


class ChestXrayDataset(Dataset):
    def __init__(self, df, img_dir, train=False, preprocess="none", mask_dir=None, size=224):
        if preprocess not in PREPROCESSINGS:
            raise ValueError(f"preprocess doit être dans {PREPROCESSINGS}")
        if "mask" in preprocess and not mask_dir:
            raise ValueError("preprocess avec masque : mask_dir est obligatoire (voir precompute_lung_masks)")
        self.df = df.reset_index(drop=True)
        self.names = self.df["image"].tolist()
        self.targets = self.df[LABELS].to_numpy(dtype=np.float32)
        self.img_dir = img_dir
        self.preprocess = preprocess
        self.mask_dir = mask_dir
        self.transform = build_transforms(train, size)

    def __len__(self):
        return len(self.names)

    def load_image(self, i):
        name = self.names[i]
        img = cv2.imread(os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(os.path.join(self.img_dir, name))
        if "clahe" in self.preprocess:
            img = clahe(img)
        if "mask" in self.preprocess:
            mask = cv2.imread(_mask_path(self.mask_dir, name), cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.any():
                img = apply_mask(img, mask > 0, dilate=7)
        return img

    def __getitem__(self, i):
        img = torch.from_numpy(self.load_image(i))[None].repeat(3, 1, 1)
        return self.transform(img), torch.from_numpy(self.targets[i]), self.names[i]


def compute_pos_weight(df, max_weight=50.0):
    pos = df[LABELS].sum().to_numpy(dtype=np.float64)
    neg = len(df) - pos
    return torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, max_weight), dtype=torch.float32)


def make_loaders(splits_dir, img_dir, preprocess="none", mask_dir=None, batch_size=64, num_workers=2,
                 size=224, frac=None, seed=42):
    paths = find_splits(splits_dir)
    dfs = {s: pd.read_csv(p) for s, p in paths.items()}
    if frac:
        dfs = {s: d.sample(frac=frac, random_state=seed) for s, d in dfs.items()}
    datasets = {s: ChestXrayDataset(d, img_dir, train=(s == "train"), preprocess=preprocess, mask_dir=mask_dir, size=size)
                for s, d in dfs.items()}
    loaders = {s: DataLoader(ds, batch_size=batch_size, shuffle=(s == "train"), num_workers=num_workers,
                             pin_memory=torch.cuda.is_available(), drop_last=(s == "train"),
                             persistent_workers=num_workers > 0)
               for s, ds in datasets.items()}
    return loaders, compute_pos_weight(dfs["train"]), dfs


def _segment_one(args):
    src, dst = args
    if os.path.exists(dst):
        return 0
    img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    mask = watershed_segmentation(img, **WATERSHED_PARAMS)
    cv2.imwrite(dst, (mask > 0).astype(np.uint8) * 255)
    return 1


def precompute_lung_masks(img_dir, names, out_dir, workers=None):
    os.makedirs(out_dir, exist_ok=True)
    tasks = [(os.path.join(img_dir, n), _mask_path(out_dir, n)) for n in names]
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        return sum(ex.map(_segment_one, tasks, chunksize=64))

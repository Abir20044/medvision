import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..data import build_transforms

BBOX_LABEL_MAP = {"Infiltrate": "Infiltration"}


def _vit_reshape(t):
    tokens = t[:, 1:, :]
    side = int(round(tokens.shape[1] ** 0.5))
    return tokens.reshape(t.shape[0], side, side, t.shape[2]).permute(0, 3, 1, 2)


def _nhwc_reshape(t):
    return t.permute(0, 3, 1, 2)


def target_layer_for(model_name, model):
    if model_name.startswith("densenet"):
        return model.features, None
    if model_name.startswith("resnet"):
        return model.layer4, None
    if model_name.startswith("vit"):
        return model.blocks[-1].norm1, _vit_reshape
    if model_name.startswith("swin"):
        return model.layers[-1].blocks[-1].norm1, _nhwc_reshape
    raise ValueError(f"Grad-CAM non défini pour {model_name}")


class GradCAM:
    def __init__(self, model, target_layer, reshape=None):
        if isinstance(target_layer, tuple):
            target_layer, reshape = target_layer
        self.model = model.eval()
        self.reshape = reshape
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(lambda g: setattr(self, "gradients", g))

    def __call__(self, x, class_idx):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            logits[0, class_idx].backward()
        acts, grads = self.activations, self.gradients
        if self.reshape is not None:
            acts, grads = self.reshape(acts), self.reshape(grads)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        prob = torch.sigmoid(logits[0, class_idx]).item()
        return cam.detach().cpu().numpy(), prob

    def remove(self):
        self.handle.remove()


def prepare_input(img_gray, size=224):
    x = torch.from_numpy(img_gray)[None].repeat(3, 1, 1)
    return build_transforms(False, size)(x)[None]


def cam_to_image(cam, image_size=256):
    crop = cam.shape[0]
    full = np.zeros((image_size, image_size), np.float32)
    o = (image_size - crop) // 2
    full[o:o + crop, o:o + crop] = cam
    return full


def box_metrics(cam, box, cam_threshold=0.5, tolerance=0):
    x, y, w, h = box
    H, W = cam.shape
    x0, y0 = max(int(np.floor(x)) - tolerance, 0), max(int(np.floor(y)) - tolerance, 0)
    x1, y1 = min(int(np.ceil(x + w)) + tolerance, W), min(int(np.ceil(y + h)) + tolerance, H)
    box_mask = np.zeros_like(cam, dtype=bool)
    box_mask[y0:y1, x0:x1] = True
    py, px = np.unravel_index(np.argmax(cam), cam.shape)
    hit = bool(box_mask[py, px])
    energy = float(cam[box_mask].sum() / cam.sum()) if cam.sum() > 0 else 0.0
    hot = cam >= cam_threshold
    union = (hot | box_mask).sum()
    iou = float((hot & box_mask).sum() / union) if union else 0.0
    return {"pointing_game": hit, "energie_dans_boite": energy, "iou": iou,
            "part_boite": float(box_mask.mean())}


def center_baseline(box, image_size=256, crop=224, tolerance=0):
    x, y, w, h = box
    c = image_size / 2
    return bool(x - tolerance <= c <= x + w + tolerance and y - tolerance <= c <= y + h + tolerance)


def overlay_cam(img_gray, cam, alpha=0.45):
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)

"""Per-attribute saliency maps (Grad-CAM) and where they fall relative to the animal.

For an attribute j, Grad-CAM weights the last convolutional stage by the gradient
of that attribute's logit, giving a coarse map of the regions that raise it.

`inside_box_ratio` measures how much of the map falls on the animal: the
fraction of saliency mass inside the detection box divided by the box's share
of the image. 1 = no preference (uniform map), >1 = concentrated on the animal,
<1 = mostly on the context (water, sky, ground...).
"""
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

ATTRIBUTE_GROUPS = {
    # attributes that cannot be seen in a photo
    "nonvisual": {"eggs", "milk", "backbone", "breathes", "venomous", "predator", "domestic"},
    # visible only sometimes, or mostly from the context
    "context": {"airborne", "aquatic", "toothed", "catsize"},
}


def attribute_group(name):
    for g, names in ATTRIBUTE_GROUPS.items():
        if name in names:
            return g
    return "visual"


class _AttrLogits(nn.Module):
    """Expose only the attribute logits, as Grad-CAM expects a single output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def target_layer(model, name="layer4"):
    """Last block of a timm ResNet stage: layer4 (stride 32, 7x7 at 224 px) or
    layer3 (stride 16, 14x14 at 224 px: finer maps, less semantic features)."""
    bb = model.backbone
    if hasattr(bb, name):
        return getattr(bb, name)[-1]
    raise ValueError(f"backbone has no {name}; set the target layer explicitly")


class AttributeCAM:
    def __init__(self, model, layer="layer4"):
        self.model = model.eval()
        self.cam = GradCAM(model=_AttrLogits(model), target_layers=[target_layer(model, layer)])

    def __call__(self, x, attr_idx):
        """x: (N,3,H,W); attr_idx: int or list of N ints -> (N,H,W) maps in [0,1]."""
        if isinstance(attr_idx, int):
            attr_idx = [attr_idx] * len(x)
        with torch.enable_grad():
            return self.cam(input_tensor=x, targets=[ClassifierOutputTarget(j) for j in attr_idx])


def box_pixels(box, img_w, img_h, region, img_size):
    """Map a detection box (normalized to the full photo) into the pixel frame of
    the network input: crop `region` -> Resize(shorter side) -> CenterCrop(img_size),
    mirroring data.build_transforms(train=False). region=(0,0,W,H) for full photos."""
    l, t, r, b = region
    cw, ch = r - l, b - t
    resize = int(img_size * 256 / 224)
    s = resize / min(cw, ch)
    ox, oy = (cw * s - img_size) / 2, (ch * s - img_size) / 2

    def tx(v):
        return float(np.clip(v, 0, img_size))
    x1 = tx((box.x1 * img_w - l) * s - ox)
    x2 = tx((box.x2 * img_w - l) * s - ox)
    y1 = tx((box.y1 * img_h - t) * s - oy)
    y2 = tx((box.y2 * img_h - t) * s - oy)
    return x1, y1, x2, y2


def inside_box_share(cam_map, box_px):
    """(fraction of saliency mass inside the box, fraction of the input the box covers)."""
    h, w = cam_map.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box_px)
    total = cam_map.sum()
    if x2 <= x1 or y2 <= y1 or total <= 0:
        return None, None
    return float(cam_map[y1:y2, x1:x2].sum() / total), (x2 - x1) * (y2 - y1) / (h * w)


def is_empty(m):
    """Grad-CAM can return an all-zero map (every weighted channel negative after ReLU)."""
    return float(np.std(m)) < 1e-6


def pearson(a, b):
    if is_empty(a) or is_empty(b):
        return None
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def map_similarity(maps):
    """Mean pairwise Pearson correlation between the non-empty saliency maps of one image."""
    maps = [m for m in maps if not is_empty(m)]
    if len(maps) < 2:
        return None
    flat = np.stack([m.ravel() for m in maps])
    c = np.corrcoef(flat)
    iu = np.triu_indices(len(maps), 1)
    return float(np.nanmean(c[iu]))


def inside_box_ratio(cam_map, box_px):
    """(saliency mass inside box / total mass) / (box area / image area)."""
    h, w = cam_map.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box_px)
    if x2 <= x1 or y2 <= y1:
        return None
    area = (x2 - x1) * (y2 - y1) / (h * w)
    if area >= 0.95:  # box fills the input: nothing to compare against
        return None
    total = cam_map.sum()
    if total <= 0:
        return None
    return float(cam_map[y1:y2, x1:x2].sum() / total / area)

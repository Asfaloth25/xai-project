"""Saliency methods for one attribute of the attribute network, all returning an
(H, W) numpy map where larger = more important for that attribute.

  gradcam_l4, gradcam_l3 : Grad-CAM on the last block of layer4 / layer3
  gradcampp_l4           : Grad-CAM++ on layer4
  ig                     : Integrated Gradients from a blurred baseline (|sum over channels|)
  rise                   : RISE (random masks, black-box); one pass gives maps for ALL attributes
  random                 : smooth random map (baseline)
"""
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_grad_cam import GradCAMPlusPlus

from .saliency import AttributeCAM, _AttrLogits, target_layer


class Explainers:
    def __init__(self, model, img_size, device, rise_masks=1000, rise_grid=7, rise_p=0.5,
                 ig_steps=32, seed=0):
        self.model, self.size, self.device = model.eval(), img_size, device
        self.cam4 = AttributeCAM(model, "layer4")
        self.cam3 = AttributeCAM(model, "layer3")
        self.campp = GradCAMPlusPlus(model=_AttrLogits(model), target_layers=[target_layer(model, "layer4")])
        self.ig_steps = ig_steps
        self.rng = np.random.default_rng(seed)
        self.rise_p = rise_p
        self.rise_masks = self._rise_masks(rise_masks, rise_grid, rise_p)
        self.grid4 = max(img_size // 32, 1)

    # ---- RISE -----------------------------------------------------------------
    def _rise_masks(self, n, s, p):
        """Masks as in the RISE paper: random s x s binary grid, bilinear upsampling
        to (s+1) cells, random shift, crop to the input size."""
        cell = int(np.ceil(self.size / s))
        up = (s + 1) * cell
        grid = (self.rng.random((n, 1, s, s)) < p).astype(np.float32)
        big = F.interpolate(torch.from_numpy(grid), size=(up, up), mode="bilinear", align_corners=False)
        out = torch.empty(n, 1, self.size, self.size)
        for i in range(n):
            dx, dy = self.rng.integers(0, cell, 2)
            out[i] = big[i, :, dy:dy + self.size, dx:dx + self.size]
        return out

    @torch.no_grad()
    def rise(self, x, baseline, batch=100):
        """x, baseline: (3,H,W) -> (A,H,W) maps for every attribute at once.

        Original RISE weights each mask by the class probability. Here the attribute
        probabilities are saturated (~0.99 even when half the photo is masked), so
        that sum is dominated by the random density of the masks themselves and the
        map is noise. We use the logit (not saturated) and centre it, i.e. the map is
        the covariance between "pixel visible" and the attribute score."""
        M = self.rise_masks
        scores = []
        for i in range(0, len(M), batch):
            m = M[i:i + batch].to(self.device)
            xin = x[None].to(self.device) * m + baseline[None].to(self.device) * (1 - m)
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                scores.append(self.model(xin)[0].float())            # (b, A) logits
            self.clear_hooks()
        s = torch.cat(scores)                                          # (N, A)
        s = s - s.mean(0, keepdim=True)
        m = M[:, 0].to(self.device)
        m = m - m.mean(0, keepdim=True)
        return (torch.einsum("na,nhw->ahw", s, m) / len(M)).cpu().numpy()

    def clear_hooks(self):
        """The Grad-CAM hooks copy the layer activations to CPU on EVERY forward pass and
        only reset them when a CAM is computed. RISE runs 1000 forward passes per photo,
        so without this the host memory grows by ~GBs per photo until the process is killed."""
        for c in (self.cam4.cam, self.cam3.cam, self.campp):
            c.activations_and_grads.clear()

    # ---- Integrated Gradients -------------------------------------------------
    def ig(self, x, baseline, j):
        alphas = torch.linspace(0, 1, self.ig_steps + 1, device=self.device)[1:]
        xb = baseline.to(self.device)[None]
        diff = x.to(self.device)[None] - xb
        path = (xb + alphas[:, None, None, None] * diff).requires_grad_(True)
        with torch.enable_grad():
            out = self.model(path)[0][:, j].sum()
            grads, = torch.autograd.grad(out, path)
        attr = (diff[0] * grads.mean(0)).sum(0)                        # (H, W)
        return attr.abs().detach().cpu().numpy()

    # ---- dispatch ---------------------------------------------------------------
    def explain(self, method, x, j, baseline, rise_cache=None):
        xin = x[None].to(self.device)
        if method == "gradcam_l4":
            return self.cam4(xin, j)[0]
        if method == "gradcam_l3":
            return self.cam3(xin, j)[0]
        if method == "gradcampp_l4":
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
            with torch.enable_grad():
                return self.campp(input_tensor=xin, targets=[ClassifierOutputTarget(j)])[0]
        if method == "ig":
            return self.ig(x, baseline, j)
        if method == "rise":
            return rise_cache[j]
        if method == "random":
            g = torch.from_numpy(self.rng.standard_normal((1, 1, self.grid4, self.grid4)).astype(np.float32))
            return F.interpolate(g, size=(self.size, self.size), mode="bilinear",
                                 align_corners=False)[0, 0].numpy()
        raise ValueError(method)

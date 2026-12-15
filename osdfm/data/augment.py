"""Crop sampling and photometric augmentation for pretraining.

`standard`   : DINOv2 recipe (colour jitter, grayscale, Gaussian blur, solarize).
`ophthalmic` : imaging-aware recipe for the ocular surface: mild colour changes (no hue / white balance on greyscale
               modalities, no grayscale on fluorescein, no solarize), plus the nuisances of slit-lamp / handheld
               photography: uneven illumination and vignetting, specular reflexes, defocus / motion blur, gamma,
               JPEG artefacts, sensor noise.
"""
import io
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter

GREY_MODS = {"meibography", "nir"}


# ---------------------------------------------------------------- geometry
def sample_crop(W, H, out_hw, scale=(0.35, 1.0), jitter=(1.0, 1.0), rng=random):
    """box (x0, y0, x1, y1) covering a `scale` fraction of the image with aspect ~ out aspect * jitter"""
    target = out_hw[1] / out_hw[0]
    area = W * H
    for _ in range(10):
        s = rng.uniform(*scale) * area
        ar = target * math.exp(rng.uniform(math.log(jitter[0]), math.log(jitter[1])))
        w, h = math.sqrt(s * ar), math.sqrt(s / ar)
        if w <= W and h <= H:
            x0, y0 = rng.uniform(0, W - w), rng.uniform(0, H - h)
            return x0, y0, x0 + w, y0 + h
    # fallback: the largest box of the target aspect, random position
    if W / H > target:
        w, h = H * target, H
    else:
        w, h = W, W / target
    x0, y0 = rng.uniform(0, W - w), rng.uniform(0, H - h)
    return x0, y0, x0 + w, y0 + h


def crop_resize(img, out_hw, scale, jitter, rng=random):
    box = sample_crop(img.width, img.height, out_hw, scale, jitter, rng)
    return img.resize((out_hw[1], out_hw[0]), Image.BICUBIC, box=box)


# ---------------------------------------------------------------- photometric helpers (tensor [3, H, W] in [0, 1])
def _grey(x):
    return (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)


def colour_jitter(x, b, c, s, h, rng):
    ops = [0, 1, 2, 3]
    rng.shuffle(ops)
    for o in ops:
        if o == 0 and b:
            x = x * rng.uniform(1 - b, 1 + b)
        elif o == 1 and c:
            m = _grey(x).mean()
            x = (x - m) * rng.uniform(1 - c, 1 + c) + m
        elif o == 2 and s:
            g = _grey(x)
            x = (x - g) * rng.uniform(1 - s, 1 + s) + g
        elif o == 3 and h:
            x = TF.adjust_hue(x.clamp(0, 1), rng.uniform(-h, h))
        x = x.clamp(0, 1)
    return x


def gaussian_blur(x, rng, sigma=(0.1, 2.0)):
    s = rng.uniform(*sigma)
    k = max(3, int(2 * math.ceil(3 * s) + 1))
    return TF.gaussian_blur(x, [k, k], [s, s])


def _conv(x, k):
    k = k / k.sum()
    pad = k.shape[-1] // 2
    return F.conv2d(F.pad(x.unsqueeze(1), (pad,) * 4, mode="reflect"), k[None, None]).squeeze(1)


def defocus_blur(x, rng, radius=(1.0, 3.0)):
    r = rng.uniform(*radius)
    n = int(math.ceil(r)) * 2 + 1
    yy, xx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing="ij")
    return _conv(x, ((xx ** 2 + yy ** 2) <= r * r).float())


def motion_blur(x, rng, length=(3, 9)):
    n = rng.randint(*length) | 1
    k = torch.zeros(n, n)
    k[n // 2] = 1
    k = TF.rotate(k[None], rng.uniform(0, 180), interpolation=TF.InterpolationMode.BILINEAR)[0]
    k = k.clamp_min(0)
    return _conv(x, k) if k.sum() > 0 else x


def illumination(x, rng, strength=(0.15, 0.5)):
    """linear gradient in a random direction and / or radial vignetting with a random centre"""
    _, H, W = x.shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    a = rng.uniform(*strength)
    if rng.random() < 0.5:
        t = rng.uniform(0, 2 * math.pi)
        g = 1 + a * 0.5 * (xx * math.cos(t) + yy * math.sin(t))
    else:
        cx, cy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        g = 1 - a * ((xx - cx) ** 2 + (yy - cy) ** 2) / 2
    return (x * g.clamp(0.2, 1.5)).clamp(0, 1)


def specular(x, rng, n=(1, 4)):
    """small saturated reflexes (the flash / slit reflex on the tear film)"""
    _, H, W = x.shape
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    spot = torch.zeros(H, W)
    for _ in range(rng.randint(*n)):
        cy, cx = rng.uniform(0.2, 0.8) * H, rng.uniform(0.2, 0.8) * W
        sy, sx = rng.uniform(0.005, 0.03) * H, rng.uniform(0.005, 0.03) * W
        spot = torch.maximum(spot, torch.exp(-((yy - cy) ** 2 / (2 * sy ** 2) + (xx - cx) ** 2 / (2 * sx ** 2))))
    return (x + spot * (1 - x)).clamp(0, 1)


def jpeg(img, rng, quality=(30, 90)):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(*quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------- recipes
class Augment:
    """crop -> photometric -> normalise. kind: 'global1' / 'global2' / 'local' (DINOv2 asymmetric blur / solarize)"""

    def __init__(self, recipe="ophthalmic", mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 global_scale=(0.35, 1.0), local_scale=(0.05, 0.35), aspect_jitter=(0.8, 1.25), hflip=0.5):
        assert recipe in ("standard", "ophthalmic", "none")
        self.recipe = recipe
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.global_scale, self.local_scale = tuple(global_scale), tuple(local_scale)
        self.aspect_jitter, self.hflip = tuple(aspect_jitter), hflip

    def __call__(self, img, out_hw, kind, modality="other", square=False, rng=random):
        scale = self.local_scale if kind == "local" else self.global_scale
        jitter = (1.0, 1.0) if square else self.aspect_jitter
        im = crop_resize(img, out_hw, scale, jitter, rng)
        if rng.random() < self.hflip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if self.recipe == "ophthalmic" and rng.random() < 0.2:
            im = jpeg(im, rng)
        x = TF.pil_to_tensor(im).float() / 255
        if self.recipe == "standard":
            x = self._standard(x, kind, rng)
        elif self.recipe == "ophthalmic":
            x = self._ophthalmic(x, kind, modality, rng)
        return (x - self.mean) / self.std

    def _standard(self, x, kind, rng):
        if rng.random() < 0.8:
            x = colour_jitter(x, 0.4, 0.4, 0.2, 0.1, rng)
        if rng.random() < 0.2:
            x = _grey(x).expand(3, -1, -1).clone()
        p_blur = {"global1": 1.0, "global2": 0.1, "local": 0.5}[kind]
        if rng.random() < p_blur:
            x = gaussian_blur(x, rng)
        if kind == "global2" and rng.random() < 0.2:
            x = torch.where(x >= 0.5, 1 - x, x)
        return x

    def _ophthalmic(self, x, kind, modality, rng):
        grey = modality in GREY_MODS
        if rng.random() < 0.8:
            x = colour_jitter(x, 0.3, 0.3, 0.0 if grey else 0.2, 0.0 if grey or modality == "fluorescein" else 0.02,
                              rng)
        if not grey and rng.random() < 0.3:  # white balance / camera colour gains
            x = (x * torch.empty(3, 1, 1).uniform_(0.9, 1.1)).clamp(0, 1)
        if rng.random() < 0.3:
            x = x.clamp_min(1e-6) ** math.exp(rng.uniform(math.log(0.7), math.log(1.5)))
        if rng.random() < 0.3:
            x = illumination(x, rng)
        if kind != "local" and rng.random() < 0.15:
            x = specular(x, rng)
        if modality not in ("fluorescein",) and not grey and rng.random() < 0.05:
            x = _grey(x).expand(3, -1, -1).clone()
        p_blur = {"global1": 0.5, "global2": 0.1, "local": 0.3}[kind]
        if rng.random() < p_blur:
            r = rng.random()
            x = gaussian_blur(x, rng) if r < 0.5 else defocus_blur(x, rng) if r < 0.8 else motion_blur(x, rng)
        if rng.random() < 0.15:
            x = (x + torch.randn_like(x[:1] if grey else x) * rng.uniform(0.01, 0.04)).clamp(0, 1)
        return x.clamp(0, 1)

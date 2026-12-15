"""ViT backbone on top of timm: DINOv3 (Eva + RoPE) or plain ViT (abs pos embed), any input size (multiple of the
patch), optional iBOT mask tokens, gradient checkpointing, intermediate layers for dense heads."""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..utils import WEIGHTS_DIR, clean_state_dict, create_timm


class Backbone(nn.Module):
    def __init__(self, name="vit_base_patch16_dinov3.lvd1689m", pretrained=True, ckpt=None, drop_path=0.0,
                 grad_ckpt=False, mean=None, std=None, **kwargs):
        super().__init__()
        self.vit = create_timm(name, pretrained=pretrained and not ckpt, num_classes=0, dynamic_img_size=True,
                                     drop_path_rate=drop_path, **kwargs)
        self.name = name
        if ckpt:
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)
            if isinstance(raw, dict):  # input normalisation saved with the teacher (non-DINOv3 initialisations)
                mean, std = mean or raw.get("mean"), std or raw.get("std")
            sd = clean_state_dict(raw)
            sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "fc_norm.", "decoder", "mask_token"))}
            missing, unexpected = self.vit.load_state_dict(sd, strict=False)
            print(f"[backbone] {ckpt}: missing {len(missing)} {missing[:5]} | unexpected {len(unexpected)} "
                  f"{unexpected[:5]}")
        self.embed_dim = self.vit.embed_dim
        self.patch = self.vit.patch_embed.patch_size[0]
        self.n_prefix = self.vit.num_prefix_tokens
        self.depth = len(self.vit.blocks)
        self.is_rope = getattr(self.vit, "rope", None) is not None
        self.mask_token = nn.Parameter(torch.zeros(1, self.embed_dim))
        self.grad_ckpt = grad_ckpt
        cfg = self.vit.pretrained_cfg
        self.mean = tuple(mean or cfg.get("mean", (0.485, 0.456, 0.406)))
        self.std = tuple(std or cfg.get("std", (0.229, 0.224, 0.225)))

    def tokens(self, x, masks=None):
        """-> (tokens after patch + position embedding [B, prefix + N, D], rope or None, (h, w) grid)"""
        x = self.vit.patch_embed(x)  # B h w D (dynamic_img_size -> NHWC)
        B, h, w, D = x.shape
        if masks is not None:
            x = torch.where(masks.view(B, h, w, 1), self.mask_token.to(x.dtype).view(1, 1, 1, D), x)
        if self.is_rope:
            x, rope = self.vit._pos_embed(x)
        else:
            x, rope = self.vit._pos_embed(x), None
        return self.vit.norm_pre(x), rope, (h, w)

    def _block(self, blk, x, rope):
        if self.grad_ckpt and self.training:
            return checkpoint(blk, x, rope=rope, use_reentrant=False) if self.is_rope else \
                checkpoint(blk, x, use_reentrant=False)
        return blk(x, rope=rope) if self.is_rope else blk(x)

    def forward(self, x, masks=None, layers=None):
        """masks: bool [B, N] (True = replaced by the mask token). -> dict cls [B, D], patch [B, N, D], grid (h, w);
        with `layers` (block indices) also `inter`: list of normed patch tokens [B, N, D] of those blocks"""
        x, rope, grid = self.tokens(x, masks)
        inter = []
        for i, blk in enumerate(self.vit.blocks):
            x = self._block(blk, x, rope)
            if layers is not None and i in layers:
                inter.append(self.vit.norm(x)[:, self.n_prefix:])
        x = self.vit.norm(x)
        out = {"cls": x[:, 0], "patch": x[:, self.n_prefix:], "grid": grid}
        if layers is not None:
            out["inter"] = inter
        return out

    def no_weight_decay_keys(self):
        return {"mask_token"}


def baseline_args(name, path="configs/baselines.yaml"):
    """Backbone(**baseline_args(name)) for a baseline of configs/baselines.yaml"""
    import yaml
    reg = yaml.safe_load(open(path, encoding="utf-8"))["baselines"]
    if name not in reg:
        raise KeyError(f"{name} not in {path}: {', '.join(reg)}")
    b = reg[name]
    ckpt = str(WEIGHTS_DIR / b["ckpt"]) if b.get("ckpt") else None
    return dict(name=b["model"], pretrained=not ckpt, ckpt=ckpt, mean=b.get("mean"),
                std=b.get("std"), **(b.get("kwargs") or {}))


def build_backbone(cfg):
    kw = dict(cfg.get("kwargs", {}) or {})
    if cfg.get("baseline"):  # initialise from a baseline of configs/baselines.yaml (model, weights, mean / std)
        return Backbone(**baseline_args(cfg.baseline), drop_path=cfg.get("drop_path", 0.0),
                        grad_ckpt=cfg.get("grad_ckpt", False))
    return Backbone(cfg.name, pretrained=cfg.get("pretrained", True), ckpt=cfg.get("ckpt"),
                    drop_path=cfg.get("drop_path", 0.0), grad_ckpt=cfg.get("grad_ckpt", False), **kw)

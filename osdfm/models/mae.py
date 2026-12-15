"""MAE baseline on a timm ViT with absolute position embeddings (e.g. vit_base_patch16_224.mae), any input size.
The encoder sees only the visible patches; the decoder uses 2D sin-cos position embeddings built for the batch's
grid, so aspect buckets work as in the DINO pipeline."""
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block

from ..utils import clean_state_dict, create_timm


def sincos_2d(h, w, dim, device=None):
    """[h * w, dim] fixed 2D sin-cos position embedding (MAE)"""
    assert dim % 4 == 0
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=device),
                            torch.arange(w, dtype=torch.float32, device=device), indexing="ij")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32, device=device) / (dim / 4))
    out = []
    for g in (gy, gx):
        a = g.flatten()[:, None] * omega[None]
        out += [a.sin(), a.cos()]
    return torch.cat(out, 1)


class MAE(nn.Module):
    def __init__(self, name="vit_base_patch16_224.mae", pretrained=True, ckpt=None, mask_ratio=0.75,
                 dec_dim=512, dec_depth=8, dec_heads=16, norm_pix=True, drop_path=0.0):
        super().__init__()
        self.vit = create_timm(name, pretrained=pretrained and not ckpt, num_classes=0, dynamic_img_size=True,
                                     drop_path_rate=drop_path)
        if ckpt:
            sd = clean_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
            sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "decoder", "mask_token"))}
            print("[mae]", self.vit.load_state_dict(sd, strict=False))
        assert getattr(self.vit, "rope", None) is None, "MAE baseline expects a ViT with absolute position embeddings"
        D = self.vit.embed_dim
        self.patch = self.vit.patch_embed.patch_size[0]
        self.n_prefix = self.vit.num_prefix_tokens
        self.mask_ratio, self.norm_pix = mask_ratio, norm_pix
        self.dec_embed = nn.Linear(D, dec_dim)
        self.dec_mask = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_blocks = nn.ModuleList([Block(dec_dim, dec_heads, 4.0, qkv_bias=True) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, self.patch ** 2 * 3)
        nn.init.normal_(self.dec_mask, std=0.02)
        cfg = self.vit.pretrained_cfg
        self.mean, self.std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))

    def encode(self, x):
        v = self.vit
        x = v.patch_embed(x)  # B h w D
        B, h, w, D = x.shape
        x = v._pos_embed(x)  # prefix + N tokens, position embedding interpolated to (h, w)
        N = h * w
        n_keep = max(1, int(N * (1 - self.mask_ratio)))
        noise = torch.rand(B, N, device=x.device)
        order = noise.argsort(1)
        keep = order[:, :n_keep]
        prefix, patches = x[:, :self.n_prefix], x[:, self.n_prefix:]
        patches = patches.gather(1, keep[..., None].expand(-1, -1, D))
        x = v.norm_pre(torch.cat([prefix, patches], 1))
        for blk in v.blocks:
            x = blk(x)
        return v.norm(x), order, n_keep, (h, w)

    def decode(self, z, order, n_keep, grid):
        h, w = grid
        B, N = z.shape[0], h * w
        y = self.dec_embed(z)
        prefix, vis = y[:, :self.n_prefix], y[:, self.n_prefix:]
        full = self.dec_mask.to(vis.dtype).expand(B, N, -1).clone()  # bf16 under autocast
        full.scatter_(1, order[:, :n_keep, None].expand(-1, -1, y.shape[-1]), vis)
        full = full + sincos_2d(h, w, y.shape[-1], y.device).to(full.dtype)[None]
        y = torch.cat([prefix, full], 1)
        for blk in self.dec_blocks:
            y = blk(y)
        return self.dec_pred(self.dec_norm(y))[:, self.n_prefix:]

    def patchify(self, img):
        p = self.patch
        B, C, H, W = img.shape
        x = img.reshape(B, C, H // p, p, W // p, p)
        return x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)

    def forward(self, img):
        z, order, n_keep, grid = self.encode(img)
        pred = self.decode(z, order, n_keep, grid)
        target = self.patchify(img)
        if self.norm_pix:
            mu, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
            target = (target - mu) / (var + 1e-6).sqrt()
        loss = ((pred.float() - target.float()) ** 2).mean(-1)
        mask = torch.ones_like(loss)
        mask.scatter_(1, order[:, :n_keep], 0)
        return (loss * mask).sum() / mask.sum()

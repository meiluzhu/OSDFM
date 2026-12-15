"""Projection heads: DINO / iBOT prototype head, dense segmentation decoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOHead(nn.Module):
    """MLP -> L2-normalised bottleneck -> prototypes with L2-normalised weights (weight norm with g = 1, as DINO)"""

    def __init__(self, in_dim, out_dim=16384, hidden=2048, bottleneck=256, nlayers=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(nlayers - 1):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, bottleneck))
        self.mlp = nn.Sequential(*layers)
        self.last = nn.Linear(bottleneck, out_dim, bias=False)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.last.weight, std=0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1, eps=1e-6)
        return F.linear(x, F.normalize(self.last.weight, dim=-1, eps=1e-6))


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SegDecoder(nn.Module):
    """Multi-level progressive-upsampling decoder for ViT features (all at 1/patch resolution):
    4 intermediate layers -> 1x1 projections -> concat -> conv -> x2 -> conv -> x2 -> conv -> classes (1/4) -> bilinear
    to the input size. `linear=True` is the frozen-feature linear baseline (BN + 1x1 conv on the last layer)."""

    def __init__(self, embed_dim, num_out, n_levels=4, dim=256, linear=False):
        super().__init__()
        self.linear = linear
        if linear:
            self.bn = nn.BatchNorm2d(embed_dim)
            self.cls = nn.Conv2d(embed_dim, num_out, 1)
            return
        self.proj = nn.ModuleList([nn.Conv2d(embed_dim, dim, 1) for _ in range(n_levels)])
        self.fuse = ConvBlock(dim * n_levels, dim)
        self.up1 = ConvBlock(dim, dim // 2)
        self.up2 = ConvBlock(dim // 2, dim // 4)
        self.cls = nn.Conv2d(dim // 4, num_out, 1)

    def forward(self, feats, size):
        """feats: list of [B, D, h, w] (last = deepest); size: output (H, W)"""
        if self.linear:
            return F.interpolate(self.cls(self.bn(feats[-1])), size=size, mode="bilinear", align_corners=False)
        x = self.fuse(torch.cat([p(f) for p, f in zip(self.proj, feats)], 1))
        x = self.up1(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        x = self.up2(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return F.interpolate(self.cls(x), size=size, mode="bilinear", align_corners=False)

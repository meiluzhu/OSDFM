"""Weight-space interpolation of a continued-pretraining teacher with its initialisation (model merging / WiSE-FT):
theta = a * theta_osdfm + (1 - a) * theta_init, per tensor, a = weight of the OSD model. No training; the output
is a plain timm state dict that the eval scripts load with --ckpt.

  python scripts/merge_weights.py runs/stageB/teacher_ep020.pth runs/merge/osdfm_B --alphas 0.25 0.5 0.75
  -> runs/merge/osdfm_B_a025.pth, _a050.pth, _a075.pth
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osdfm.utils import clean_state_dict, create_timm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="OSD teacher checkpoint")
    ap.add_argument("out_prefix")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--model", default="vit_base_patch16_dinov3.lvd1689m", help="timm name of the initialisation")
    args = ap.parse_args()
    init = create_timm(args.model, pretrained=True, num_classes=0).state_dict()
    sd = clean_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    sd = {k: v for k, v in sd.items() if k in init}
    missing = sorted(set(init) - set(sd))
    if missing:
        sys.exit(f"{len(missing)} tensors of {args.model} missing from {args.ckpt}: {missing[:5]}")
    floats = [k for k in init if init[k].is_floating_point()]
    diff = sum((sd[k].float() - init[k].float()).pow(2).sum() for k in floats).sqrt()
    norm = sum(init[k].float().pow(2).sum() for k in floats).sqrt()
    print(f"{len(init)} tensors | ||osd - init|| / ||init|| = {diff / norm:.4f}")
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    for a in args.alphas:
        out = {k: (a * sd[k].float() + (1 - a) * init[k].float()).to(init[k].dtype) if k in floats else sd[k]
               for k in init}
        path = f"{args.out_prefix}_a{round(a * 100):03d}.pth"
        torch.save(out, path)
        print("saved", path)


if __name__ == "__main__":
    main()

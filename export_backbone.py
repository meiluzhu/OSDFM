"""Export the teacher backbone of a training checkpoint as a plain timm state dict (load with
timm.create_model(name, pretrained=False).load_state_dict(torch.load(path)), or via --ckpt in the eval scripts).

  python export_backbone.py runs/stageB/last.pt osdfm_vitb16.pth [--model vit_base_patch16_dinov3.lvd1689m]
"""
import argparse

import timm
import torch

from osdfm.utils import clean_state_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--model", default=None, help="timm name (default: from the checkpoint)")
    ap.add_argument("--key", default="teacher", help="teacher / student / model (MAE)")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    name = args.model or ck.get("model_name") or ck.get("cfg", {}).get("model", {}).get("name")
    sd = clean_state_dict(ck[args.key] if args.key in ck else ck)
    m = timm.create_model(name, pretrained=False, num_classes=0)
    keep = set(m.state_dict())
    sd = {k: v for k, v in sd.items() if k in keep}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"{name}: {len(sd)} tensors | missing {missing} | unexpected {unexpected}")
    torch.save(m.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

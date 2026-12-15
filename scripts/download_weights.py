"""Download pretrained weights to $OSD_WEIGHTS (default OSDFM/weights/). Run it where there is internet; jobs on
compute nodes without network then load the weights from there (set OSD_WEIGHTS and HF_HOME to a shared folder).

  python scripts/download_weights.py                         # DINOv3 ViT-B/16 + MAE ViT-B/16
  python scripts/download_weights.py vit_small_patch16_dinov3.lvd1689m     # any other timm name
  python scripts/download_weights.py --baselines all         # every baseline of configs/baselines.yaml
  python scripts/download_weights.py --baselines ospm biomedclip
Baselines with `source: manual:raw/...` (OSPM, VisionFM: Google Drive) are converted once the raw file is in
$OSD_WEIGHTS/raw/, e.g.  gdown <google-drive-file-id> -O $OSD_WEIGHTS/raw/ospm.pth
External checkpoints are converted to timm keys and checked against the timm architecture (no missing block weights).
If the script itself cannot reach HuggingFace but an interactive python session can, paste this there instead:
  import timm, torch; m = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True)
  torch.save(m.state_dict(), "<OSD_WEIGHTS>/vit_base_patch16_dinov3.lvd1689m.pth")
"""
import argparse
import os
import sys
from pathlib import Path

import timm
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from osdfm.utils import clean_state_dict  # noqa: E402

DEFAULT = ["vit_base_patch16_dinov3.lvd1689m", "vit_base_patch16_224.mae"]
out = Path(os.environ.get("OSD_WEIGHTS", ROOT / "weights"))
out.mkdir(parents=True, exist_ok=True)


def get_timm(name):
    f = out / f"{name}.pth"
    if f.exists():
        print(f"[skip] {f} exists")
        return
    if name.split(".")[0] not in timm.list_models():
        sys.exit(f"timm {timm.__version__} does not know {name}: DINOv3 needs timm>=1.0.20 "
                 f"(new env as in README, or pip install -U 'timm>=1.0.20')")
    m = timm.create_model(name, pretrained=True)
    torch.save(m.state_dict(), f)
    print(f"[ok] {name}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params -> {f} "
          f"({f.stat().st_size / 2**20:.0f} MB)")


def get_external(name, b):
    """raw checkpoint (HF hub or $OSD_WEIGHTS/raw/) -> timm keys -> $OSD_WEIGHTS/<ckpt>"""
    f = out / b["ckpt"]
    if f.exists():
        print(f"[skip] {name}: {f} exists")
        return
    kind, src = b["source"].split(":", 1)
    hand = out / "raw" / f"{name}.pth"  # an hf: checkpoint downloaded by hand (e.g. gated repo fetched elsewhere)
    if kind == "hf" and hand.exists():
        raw = hand
    elif kind == "hf":
        from huggingface_hub import hf_hub_download
        repo, file = src.rsplit("/", 1)
        try:
            raw = hf_hub_download(repo, file)
        except Exception as e:  # gated repo without access / no login
            print(f"[fail] {name}: {repo}/{file}: {type(e).__name__}: {str(e)[:200]}")
            return
    else:
        raw = out / src
        if not raw.exists():
            print(f"[todo] {name}: download it by hand to {raw} (see the comment in configs/baselines.yaml)")
            return
    sd = torch.load(raw, map_location="cpu", weights_only=False)
    if b.get("prefix"):
        sd = {k[len(b["prefix"]):]: v for k, v in sd.items() if k.startswith(b["prefix"])}
    sd = clean_state_dict(sd)
    m = timm.create_model(b["model"], pretrained=False, num_classes=0, dynamic_img_size=True)
    pe = m.pos_embed
    if "pos_embed" in sd and sd["pos_embed"].shape != pe.shape:  # pretrained at another size: resample the grid
        from timm.layers import resample_abs_pos_embed
        n = int(round((pe.shape[1] - m.num_prefix_tokens) ** 0.5))
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (n, n), num_prefix_tokens=m.num_prefix_tokens)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(("head.", "fc_norm."))]
    if missing:
        print(f"[fail] {name}: {len(missing)} timm keys missing from {raw}: {missing[:6]} | checkpoint keys "
              f"{list(sd)[:6]}")
        return
    torch.save(m.state_dict(), f)
    print(f"[ok] {name}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params -> {f}; ignored "
          f"{len(unexpected)} checkpoint keys {unexpected[:4]}")


ap = argparse.ArgumentParser()
ap.add_argument("timm_names", nargs="*")
ap.add_argument("--baselines", nargs="*", help="names in configs/baselines.yaml, or `all`")
args = ap.parse_args()
if args.baselines is None:
    for n in args.timm_names or DEFAULT:
        get_timm(n)
else:
    reg = yaml.safe_load(open(ROOT / "configs/baselines.yaml", encoding="utf-8"))["baselines"]
    for n in (list(reg) if args.baselines in ([], ["all"]) else args.baselines):
        if n not in reg:
            sys.exit(f"{n} not in configs/baselines.yaml: {', '.join(reg)}")
        get_external(n, reg[n]) if reg[n].get("ckpt") else get_timm(reg[n]["model"])

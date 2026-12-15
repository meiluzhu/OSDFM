"""MAE baseline: continued masked-image-modelling pretraining on the same pool, same aspect buckets and sampling.

  torchrun --nproc_per_node 4 train_mae.py --config configs/mae.yaml
"""
import argparse
import contextlib
import math
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from osdfm.data.pretrain import build_pretrain_loader
from osdfm.models.mae import MAE
from osdfm.utils import (Logger, Smoothed, barrier, cosine_schedule, init_dist, is_main, load_cfg, log_env, param_groups,
                         rank, save_ckpt, seed_all, world)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("opts", nargs="*")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.opts)
    device = init_dist()
    seed_all(cfg.get("seed", 0) + rank())
    out = Path(cfg.out_dir)
    log = Logger(out)
    log_env(out, batch_per_gpu=cfg.train.batch_size, accum=cfg.train.get("accum", 1))

    mc = cfg.model
    model = MAE(mc.name, mc.get("pretrained", True), mc.get("ckpt"), mc.get("mask_ratio", 0.75),
                mc.get("dec_dim", 512), mc.get("dec_depth", 8), mc.get("dec_heads", 16), mc.get("norm_pix", True),
                mc.get("drop_path", 0.0)).to(device)
    loader, sampler, ipe_micro = build_pretrain_loader(cfg, rank(), world(), "single", model.mean, model.std,
                                                       model.patch)
    accum = cfg.train.get("accum", 1)
    ipe = ipe_micro // accum
    total = ipe * cfg.train.epochs

    oc = cfg.optim
    gbs = cfg.train.batch_size * world() * accum
    lr = oc.lr * gbs / 256  # MAE linear scaling rule
    groups = param_groups(model, 1.0, oc.get("layer_decay", 1.0), len(model.vit.blocks))
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    lr_s = cosine_schedule(lr, oc.get("min_lr", 1e-6), total, oc.warmup_epochs * ipe)
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if world() > 1 else model
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()

    it = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        it = ck["it"]
        print(f"[resume] {last} at iteration {it}")

    meter, t0 = Smoothed(), time.time()
    while it < total:
        epoch = it // ipe
        sampler.set_epoch(epoch)
        data = iter(loader)
        for _ in range(it % ipe, ipe):
            for g in opt.param_groups:
                g["lr"] = lr_s[it] * g["lr_scale"]
                g["weight_decay"] = oc.wd if g["apply_wd"] else 0.0
            tot = 0.0
            for micro in range(accum):
                x = next(data)["globals"].to(device, non_blocking=True)
                sync = contextlib.nullcontext() if (micro == accum - 1 or world() == 1) else ddp.no_sync()
                with sync:
                    with amp:
                        loss = ddp(x)
                    (loss / accum).backward()
                tot += float(loss) / accum
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), oc.get("clip_grad", 3.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            it += 1
            meter.update(loss=tot, grad_norm=gn)
            if it % cfg.train.get("log_every", 20) == 0 or it == total:
                dt = (time.time() - t0) / cfg.train.get("log_every", 20)
                t0 = time.time()
                log.log(it, epoch=epoch, **meter.pop(), lr=lr_s[it - 1], res=f"{x.shape[2]}x{x.shape[3]}",
                        s_per_it=dt)
            if it % cfg.train.get("save_every", 2000) == 0 or it % ipe == 0 or it == total:
                save_ckpt(last, model=model.state_dict(), opt=opt.state_dict(), it=it, model_name=mc.name)
                ep_done = it // ipe
                if it % ipe == 0 and (ep_done % cfg.train.get("keep_every_epochs", 10) == 0 or it == total):
                    enc = {k[4:]: v for k, v in model.state_dict().items() if k.startswith("vit.")}
                    save_ckpt(out / f"encoder_ep{ep_done:03d}.pth", model=enc, model_name=mc.name, it=it)
            if it >= total:
                break
    barrier()
    if is_main():
        print("[done]", out)


if __name__ == "__main__":
    main()

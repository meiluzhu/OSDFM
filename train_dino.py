"""Continued self-supervised pretraining on the OSD pool: DINO (CLS) + iBOT (masked patches) + KoLeo, Sinkhorn-Knopp
teacher centering, EMA teacher; stage B adds Gram anchoring at high resolution (DINOv2 / DINOv3 recipe).

  torchrun --nproc_per_node 4 train_dino.py --config configs/dino_stageA.yaml
  torchrun --nproc_per_node 4 train_dino.py --config configs/dino_stageB.yaml init_from=runs/stageA/last.pt
Any config key can be overridden as key.sub=value. Resumes from <out_dir>/last.pt automatically.
"""
import argparse
import contextlib
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from osdfm.data.pretrain import MODALITIES, build_pretrain_loader
from osdfm.losses import DINOLoss, GramLoss, IBOTPatchLoss, KoLeoLoss, grouped_sinkhorn_knopp, sinkhorn_knopp
from osdfm.models.backbone import Backbone, baseline_args, build_backbone
from osdfm.models.heads import DINOHead
from osdfm.utils import (Logger, Smoothed, all_reduce, barrier, clean_state_dict, cosine_schedule, init_dist,
                         is_main, load_cfg, log_env, param_groups, rank, save_ckpt, seed_all, world)


class SSL(nn.Module):
    """backbone + DINO head (+ separate iBOT head). Called as the student (all student compute in one forward, so
    DDP sees a single graph)."""

    def __init__(self, cfg):
        super().__init__()
        self.backbone = build_backbone(cfg.model)
        D, h = self.backbone.embed_dim, cfg.head
        self.dino_head = DINOHead(D, h.out_dim, h.hidden, h.bottleneck)
        self.ibot_head = DINOHead(D, h.get("ibot_out_dim", h.out_dim), h.hidden, h.bottleneck) \
            if h.get("separate_ibot", True) else None

    def ibot(self):
        return self.ibot_head if self.ibot_head is not None else self.dino_head

    def forward(self, globals_, locals_=None, masks=None):
        g = self.backbone(globals_, masks=masks)
        cls = g["cls"]
        if locals_ is not None:
            cls = torch.cat([cls, self.backbone(locals_)["cls"]])
        out = {"dino": self.dino_head(cls), "cls_g": g["cls"], "patch_g": g["patch"], "grid": g["grid"]}
        sel = masks if masks is not None else torch.zeros(g["patch"].shape[:2], dtype=torch.bool,
                                                          device=g["patch"].device)
        out["ibot"] = self.ibot()(g["patch"][sel])  # may be empty; keeps the head in the graph
        return out


@torch.no_grad()
def teacher_targets(teacher, globals_, masks, n_g, temp, sk_iters, mods=None, sk_min_group=16):
    """mods [B] (modality id per image) -> Sinkhorn-Knopp within each modality (loss.sk_group=modality)"""
    g = teacher.backbone(globals_)
    if mods is None:
        sk = lambda logits, grp, **kw: sinkhorn_knopp(logits, temp, sk_iters, **kw)
    else:
        sk = lambda logits, grp, **kw: grouped_sinkhorn_knopp(logits, temp, grp, len(MODALITIES), sk_iters, sk_min_group)
    probs = [sk(c, mods) for c in teacher.dino_head(g["cls"]).chunk(n_g)]
    patch = g["patch"][masks]
    n_total = int(all_reduce(torch.tensor([patch.shape[0]], device=patch.device)).item())
    grp = mods.repeat(n_g)[:, None].expand_as(masks)[masks] if mods is not None else None
    ibot = sk(teacher.ibot()(patch), grp, n_total=n_total) if n_total else None
    return probs, ibot


@torch.no_grad()
def gram_targets(gram_bb, globals_, grid, upscale):
    """patch tokens of the frozen Gram teacher, optionally computed at `upscale` x resolution and pooled back"""
    if upscale > 1:
        x = F.interpolate(globals_, scale_factor=upscale, mode="bicubic", align_corners=False)
        p = gram_bb(x)["patch"]
        B, _, D = p.shape
        h, w = grid
        p = p.transpose(1, 2).reshape(B, D, h * upscale, w * upscale)
        return F.adaptive_avg_pool2d(p.float(), (h, w)).flatten(2).transpose(1, 2)
    return gram_bb(globals_)["patch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("opts", nargs="*", help="key.sub=value overrides")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.opts)
    device = init_dist()
    seed_all(cfg.get("seed", 0) + rank())
    out = Path(cfg.out_dir)
    log = Logger(out)
    if is_main():
        import yaml
        (out / "config.yaml").write_text(yaml.safe_dump(_plain(cfg), sort_keys=False), encoding="utf-8")
    log_env(out, batch_per_gpu=cfg.train.batch_size, accum=cfg.train.get("accum", 1))

    # ---------------------------------------------------------------- model
    student = SSL(cfg).to(device)
    teacher = copy.deepcopy(student)
    if cfg.get("init_from"):  # e.g. stage B from stage A: student + teacher incl. heads
        ck = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        print("[init] student", student.load_state_dict(ck["student"], strict=False))
        print("[init] teacher", teacher.load_state_dict(ck["teacher"], strict=False))
    teacher.requires_grad_(False).eval()
    bb = student.backbone
    mean, std, patch = bb.mean, bb.std, bb.patch

    gc = cfg.get("gram", {}) or {}
    gram_bb = None
    if gc.get("weight", 0) > 0:
        if gc.get("ckpt") == "source":  # the original pretrained model (e.g. DINOv3) as the Gram teacher
            gram_bb = Backbone(cfg.model.name, pretrained=True, **dict(cfg.model.get("kwargs", {}) or {}))
        elif gc.get("ckpt"):
            gram_bb = Backbone(cfg.model.name, pretrained=False, ckpt=gc.ckpt, **dict(cfg.model.get("kwargs", {}) or {}))
        else:
            gram_bb = copy.deepcopy(teacher.backbone)
        gram_bb = gram_bb.to(device).requires_grad_(False).eval()
    # feature distillation to the frozen initialisation (11-08): 1 - cos between student and source features of the
    # global crops (CLS + unmasked patch tokens), against forgetting the general features of the original model
    dc = cfg.get("distill", {}) or {}
    src_bb = None
    if dc.get("weight", 0) > 0:
        src_bb = (Backbone(**baseline_args(cfg.model.baseline)) if cfg.model.get("baseline") else
                  Backbone(cfg.model.name, pretrained=True, **dict(cfg.model.get("kwargs", {}) or {})))
        src_bb = src_bb.to(device).requires_grad_(False).eval()

    # ---------------------------------------------------------------- data
    loader, sampler, ipe_micro = build_pretrain_loader(cfg, rank(), world(), "multicrop", mean, std, patch)
    accum = cfg.train.get("accum", 1)
    ipe = ipe_micro // accum
    total = ipe * cfg.train.epochs

    # ---------------------------------------------------------------- optimiser + schedules
    oc = cfg.optim
    gbs = cfg.train.batch_size * world() * accum
    lr = oc.lr * math.sqrt(gbs / 1024) if oc.get("sqrt_scaling", True) else oc.lr * gbs / 1024
    groups = []
    for g in param_groups(student.backbone, 1.0, oc.get("layer_decay", 1.0), bb.depth):
        groups.append({**g, "backbone": True, "names": ["backbone." + n for n in g["names"]]})
    heads = nn.ModuleDict({"dino_head": student.dino_head, **({"ibot_head": student.ibot_head}
                                                                if student.ibot_head is not None else {})})
    for g in param_groups(heads, 1.0):
        groups.append({**g, "backbone": False, "lr_scale": g["lr_scale"] * oc.get("head_lr_scale", 1.0)})
    opt = torch.optim.AdamW(groups, lr=lr, betas=tuple(oc.get("betas", (0.9, 0.999))))
    warm = oc.warmup_epochs * ipe
    freeze_bb = int(oc.get("freeze_backbone_epochs", 0) * ipe)
    lr_s = cosine_schedule(lr, oc.get("min_lr", 1e-6), total, warm)
    wd_s = cosine_schedule(oc.wd, oc.get("wd_end", oc.wd), total)
    mom_s = cosine_schedule(cfg.teacher.momentum, 1.0, total)
    tt = cfg.teacher
    temp_warm = int(tt.temp_warmup_epochs * ipe)
    temp_s = [tt.temp_start + (tt.temp - tt.temp_start) * min(1.0, i / max(temp_warm, 1)) for i in range(total)]
    freeze_last = int(oc.get("freeze_last_layer_epochs", 1) * ipe)

    sdp = DDP(student, device_ids=[device.index] if device.type == "cuda" else None) if world() > 1 else student
    lc = cfg.loss
    dino_loss, ibot_loss = DINOLoss(lc.get("student_temp", 0.1)), IBOTPatchLoss(lc.get("student_temp", 0.1))
    koleo, gram_loss = KoLeoLoss(), GramLoss()
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()

    start = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        if gram_bb is not None and "gram" in ck:
            gram_bb.load_state_dict(ck["gram"])
        start = ck["it"]
        print(f"[resume] {last} at iteration {start}")

    # ---------------------------------------------------------------- loop
    it = start
    meter = Smoothed()
    t0 = time.time()
    while it < total:
        epoch = it // ipe
        sampler.set_epoch(epoch)
        data = iter(loader)
        for _ in range(it % ipe, ipe):
            for g in opt.param_groups:
                frozen = g["backbone"] and it < freeze_bb
                g["lr"] = 0.0 if frozen else lr_s[it] * g["lr_scale"]
                g["weight_decay"] = wd_s[it] if g["apply_wd"] else 0.0
            temp = temp_s[it]
            stats = {}
            for micro in range(accum):
                batch = next(data)
                gl = batch["globals"].to(device, non_blocking=True)
                lo = batch["locals"].to(device, non_blocking=True) if "locals" in batch else None
                masks = batch["masks"].to(device, non_blocking=True)
                n_g = 2
                sync = contextlib.nullcontext() if (micro == accum - 1 or world() == 1) else sdp.no_sync()
                with sync:
                    with amp:
                        mods = batch["mods"].to(device) if lc.get("sk_group", "none") == "modality" else None
                        t_probs, t_ibot = teacher_targets(teacher, gl, masks, n_g, temp, lc.get("sk_iters", 3),
                                                          mods, lc.get("sk_min_group", 16))
                        s = sdp(gl, lo, masks)
                        n_crops = s["dino"].shape[0] // (gl.shape[0] // n_g)
                        l_dino = dino_loss(list(s["dino"].chunk(n_crops)), t_probs, n_g)
                        l_koleo = sum(koleo(c) for c in s["cls_g"].chunk(n_g)) / n_g
                        if t_ibot is not None and s["ibot"].shape[0]:
                            w = (1.0 / masks.sum(-1).clamp_min(1).float())[:, None].expand_as(masks)[masks]
                            l_ibot = ibot_loss(s["ibot"], t_ibot, w)
                        else:
                            l_ibot = s["ibot"].sum() * 0.0
                        loss = lc.dino * l_dino + lc.ibot * l_ibot + lc.koleo * l_koleo
                        parts = {"dino": l_dino, "ibot": l_ibot, "koleo": l_koleo}
                        if gram_bb is not None and it >= gc.get("start_epoch", 0) * ipe:
                            gt = gram_targets(gram_bb, gl, s["grid"], gc.get("upscale", 1))
                            l_gram = gram_loss(s["patch_g"], gt)
                            loss = loss + gc.weight * l_gram
                            parts["gram"] = l_gram
                        if src_bb is not None:
                            with torch.no_grad():
                                src = src_bb(gl)
                            cos = lambda a, b: 1 - F.cosine_similarity(a.float(), b.float(), dim=-1)
                            l_dcls = cos(s["cls_g"], src["cls"]).mean()
                            l_dpatch = cos(s["patch_g"], src["patch"])[~masks].mean()
                            l_dist = dc.get("cls", 1.0) * l_dcls + dc.get("patch", 1.0) * l_dpatch
                            loss = loss + dc.weight * l_dist
                            parts["distill"] = l_dist
                    (loss / accum).backward()
                for k, v in parts.items():
                    stats[k] = stats.get(k, 0.0) + float(v.detach()) / accum
                stats["loss"] = stats.get("loss", 0.0) + float(loss.detach()) / accum
            if it < freeze_last:
                for m in (student.dino_head, student.ibot_head):
                    if m is not None and m.last.weight.grad is not None:
                        m.last.weight.grad = None
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), oc.get("clip_grad", 3.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():  # EMA teacher
                m = mom_s[it]
                ps = [p.detach() for p in student.parameters()]
                pt = list(teacher.parameters())
                torch._foreach_mul_(pt, m)
                torch._foreach_add_(pt, ps, alpha=1 - m)
            if gram_bb is not None and gc.get("update_every") and (it + 1) % gc.update_every == 0:
                gram_bb.load_state_dict(teacher.backbone.state_dict())
            it += 1
            meter.update(**stats, grad_norm=gn)
            if it % cfg.train.get("log_every", 20) == 0 or it == total:
                dt = (time.time() - t0) / cfg.train.get("log_every", 20)
                t0 = time.time()
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
                log.log(it, epoch=epoch, **meter.pop(), lr=lr_s[it - 1], mom=mom_s[it - 1], temp=temp,
                        res=f"{gl.shape[2]}x{gl.shape[3]}", s_per_it=dt, mem_gb=mem)
            if it % cfg.train.get("save_every", 2000) == 0 or it % ipe == 0 or it == total:
                state = {"student": student.state_dict(), "teacher": teacher.state_dict(), "opt": opt.state_dict(),
                         "it": it, "cfg": _plain(cfg)}
                if gram_bb is not None:
                    state["gram"] = gram_bb.state_dict()
                save_ckpt(last, **state)
                ep_done = it // ipe
                if it % ipe == 0 and (ep_done % cfg.train.get("keep_every_epochs", 10) == 0 or it == total):
                    save_ckpt(out / f"teacher_ep{ep_done:03d}.pth", teacher=teacher.backbone.state_dict(),
                              model_name=teacher.backbone.name, mean=list(teacher.backbone.mean),
                              std=list(teacher.backbone.std), it=it)
            if it >= total:
                break
    barrier()
    if is_main():
        print("[done]", out)


def _plain(d):
    if isinstance(d, dict):
        return {k: _plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_plain(v) for v in d]
    return d


if __name__ == "__main__":
    main()

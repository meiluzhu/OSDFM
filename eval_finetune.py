"""Supervised evaluation: full fine-tuning (layer-wise lr decay) or frozen backbone + trained head, for
classification / multi-label / regression / segmentation tasks. Model selection on val; the best checkpoint is scored
on test and on the external sets. One GPU per run (tasks are small); run several in parallel on the 4 GPUs.
One fixed recipe for every backbone (no per-model tuning), after RETFound (Zhou et al., Nature 2023, main_finetune.py):
AdamW, base lr 5e-3 x batch / 256, layer decay 0.65, weight decay 0.05, drop path 0.2, 10 warmup epochs + cosine to
1e-6, label smoothing 0.1, 50 epochs (segmentation: 100); the epoch with the best val score is kept.
Per-row test / external predictions are always saved next to the result (runs/<name>_preds.npz) for
scripts/summarize.py (CV folds pooled, bootstrap CIs).

  python eval_finetune.py --task slide_epiphora --ckpt runs/stageA/teacher_ep100.pth --tag osdfm_A
  python eval_finetune.py --task mgd1k_seg --ckpt ... --mode frozen --head linear
  python eval_finetune.py --task slitnet_mk --ckpt ... --split fold:3          # one CV rotation
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from osdfm import jsonl
from osdfm.data.downstream import IGNORE, TaskDataset, build_task
from osdfm.evaluation import PRIMARY, SegMeter, split_file, subsample, task_metrics
from osdfm.models.backbone import Backbone, baseline_args
from osdfm.models.heads import SegDecoder
from osdfm.utils import cosine_schedule, env_info, param_groups, resolve_workers


class Net(nn.Module):
    def __init__(self, bb, task, head="dec", frozen=False):
        super().__init__()
        self.bb, self.kind, self.frozen = bb, task.kind, frozen
        D, d = bb.embed_dim, bb.depth
        if self.kind == "seg":
            self.layers = [3, 5, 7, 11] if d == 12 else [d // 4 - 1, d // 2 - 1, 3 * d // 4 - 1, d - 1]
            self.head = SegDecoder(D, task.num_out, len(self.layers), linear=(head == "linear"))
        else:
            self.layers = None
            self.head = nn.Sequential(nn.LayerNorm(2 * D), nn.Dropout(0.1), nn.Linear(2 * D, task.num_out))
        if frozen:
            self.bb.requires_grad_(False)

    def forward(self, x):
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            if self.frozen:
                self.bb.eval()
            o = self.bb(x, layers=self.layers)
        if self.kind != "seg":
            return self.head(torch.cat([o["cls"], o["patch"].mean(1)], 1))
        h, w = o["grid"]
        feats = [f.transpose(1, 2).reshape(f.shape[0], -1, h, w) for f in o["inter"]]
        # the grid may cover a padded input (patch 14 with dynamic_img_pad): upsample to it, crop to the image
        H, W = x.shape[-2:]
        return self.head([f.float() for f in feats], (h * self.bb.patch, w * self.bb.patch))[..., :H, :W]


def seg_loss(logits, target, binary):
    logits = logits.float()
    if binary:
        valid = (target != IGNORE).float()
        t = (target == 1).float()
        bce = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
        p = torch.sigmoid(logits) * valid
        inter, den = (p * t).flatten(2).sum(-1), (p + t * valid).flatten(2).sum(-1)
        has = valid.flatten(2).sum(-1) > 0
        dice = 1 - (2 * inter + 1) / (den + 1)
        return bce + (dice[has].mean() if has.any() else 0.0)
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    valid = (target != IGNORE)
    p = logits.softmax(1) * valid[:, None]
    t = F.one_hot(target.clamp_max(logits.shape[1] - 1), logits.shape[1]).permute(0, 3, 1, 2).float() * valid[:, None]
    inter, den = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    dice = 1 - (2 * inter[1:] + 1) / (den[1:] + 1)  # foreground classes
    return ce + dice.mean()


def save_preds(path, preds, eval_sets, seg):
    """<set>__rows / __y / __p (task row index, target, probability or value), or <set>__seg__<class>: [n, 4]
    (task row, inter, |gt|, |pred|) per image; val is not saved (model selection only)"""
    arr = {}
    for k, v in preds.items():
        if k == "val":
            continue
        rows = eval_sets[k]
        if seg:
            for c, a in v.items():
                arr[f"{k}__seg__{c}"] = np.concatenate([rows[a[:, :1]], a[:, 1:]], 1)
        else:
            arr[f"{k}__rows"], arr[f"{k}__y"], arr[f"{k}__p"] = rows, v[0], v[1]
    np.savez_compressed(path, **arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--tasks-yaml", default="configs/tasks.yaml")
    ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--model", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--baseline", default=None, help="name in configs/baselines.yaml (sets model / weights / mean)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--mode", default="finetune", choices=["finetune", "frozen"])
    ap.add_argument("--head", default="dec", choices=["dec", "linear"], help="segmentation head")
    ap.add_argument("--split", default="official")
    ap.add_argument("--frac", type=float, default=None, help="label fraction of the train split")
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="base lr for batch 256 (default 5e-3 ft, 3e-2 frozen)")
    ap.add_argument("--layer-decay", type=float, default=0.65)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.2)
    ap.add_argument("--warmup", type=float, default=10, help="warmup epochs")
    ap.add_argument("--smoothing", type=float, default=0.1, help="label smoothing (single-label cls)")
    ap.add_argument("--balanced", action="store_true", help="class-balanced sampling (cls)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--size", type=int, nargs=2, default=None, help="H W override")
    ap.add_argument("--workers", type=int, default=-1, help="-1 = auto (allocated CPUs - 1, max 12)")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--out", default="results/finetune")
    ap.add_argument("--overwrite", action="store_true", help="re-run even if this run's predictions exist")
    ap.add_argument("--save-masks", type=int, default=0,
                    help="segmentation: save the predicted masks of the first N test images (public tasks only, for "
                         "figures) to <out>/masks/<run>.npz; use a separate --out")
    args = ap.parse_args()
    args.workers = resolve_workers(args.workers)

    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = dict(r.split("=", 1) for r in args.roots)
    task = build_task(args.task, args.tasks_yaml, roots)
    seg = task.kind == "seg"
    frozen = args.mode == "frozen"
    epochs = args.epochs or (100 if seg else 50)
    bs = args.batch or (8 if seg else 32)
    base_lr = args.lr or (3e-2 if frozen else 5e-3)
    tag = args.tag or args.baseline or (Path(args.ckpt).stem if args.ckpt else args.model)
    out = Path(args.out)
    run_name = f"{args.task}__{tag}__{args.mode}{'_' + args.head if seg else ''}__{split_file(args.split)}" \
               f"__s{args.seed}{f'__frac{args.frac:g}' if args.frac else ''}{f'__{args.shots}shot' if args.shots else ''}"
    if not args.overwrite and (out / "runs" / f"{run_name}_preds.npz").exists():  # resumable job queues
        print(f"[done] {run_name} already in {out / 'runs'}")
        return

    bkw =baseline_args(args.baseline) if args.baseline else \
        dict(name=args.model, pretrained=args.pretrained, ckpt=args.ckpt)
    bb = Backbone(**bkw, drop_path=0.0 if frozen else args.drop_path, grad_ckpt=args.grad_ckpt)
    net = Net(bb, task, args.head, frozen).to(device)

    sp = task.splits(args.split).to_numpy()
    train = np.flatnonzero(sp == "train")
    train = subsample(train, task.y, task.kind, np.random.default_rng(args.seed), shots=args.shots, frac=args.frac)
    kw = dict(mean=bb.mean, std=bb.std, size=args.size)
    ds_tr = TaskDataset(task, train, train=True, **kw)
    sampler = None
    if args.balanced and task.kind == "cls":
        cnt = np.bincount(task.y[train], minlength=task.num_out)
        wts = 1.0 / cnt[task.y[train]]
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(wts, dtype=torch.double), len(train))
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=bs, shuffle=sampler is None, sampler=sampler,
                                        num_workers=args.workers, drop_last=len(train) > bs, pin_memory=True,
                                        persistent_workers=args.workers > 0)
    eval_sets = {k: np.flatnonzero(sp == k) for k in ["val", "test"] + task.external}
    eval_sets = {k: v for k, v in eval_sets.items() if len(v)}
    dl_ev = {k: torch.utils.data.DataLoader(TaskDataset(task, v, **kw), batch_size=bs, num_workers=args.workers)
             for k, v in eval_sets.items()}

    y_mu = y_sd = None
    if task.kind == "reg":
        y_mu, y_sd = float(task.y[train].mean()), float(task.y[train].std() + 1e-8)

    # ---------------------------------------------------------------- optimiser
    lr = base_lr * bs / 256
    groups = []
    if not frozen:
        groups += [{**g, "names": None} for g in param_groups(net.bb, args.wd, args.layer_decay, bb.depth)]
    groups += [{**g, "names": None} for g in param_groups(net.head, args.wd)]
    opt = torch.optim.AdamW(groups, lr=lr)
    ipe = len(dl_tr)
    total = epochs * ipe
    lr_s = cosine_schedule(lr, 1e-6, total, int(args.warmup * ipe))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu",
                                                                                                    enabled=False)

    def loss_fn(out, y):
        if task.kind == "cls":
            return F.cross_entropy(out.float(), y, label_smoothing=args.smoothing)
        if task.kind == "multilabel":
            return F.binary_cross_entropy_with_logits(out.float(), y)
        if task.kind == "reg":
            return F.mse_loss(out.float().squeeze(1), (y - y_mu) / y_sd)
        return seg_loss(out, y, task.seg_type == "binary")

    @torch.no_grad()
    def evaluate(dl):
        net.eval()
        meter = SegMeter(task.classes, task.eval_classes, task.seg_type == "binary") if seg else None
        ys, outs = [], []
        for x, y in dl:
            with amp:
                o = net(x.to(device, non_blocking=True))
            if seg:
                meter.update(o.float().cpu(), y)
                continue
            o = o.float().cpu()
            o = o.softmax(1) if task.kind == "cls" else o.sigmoid() if task.kind == "multilabel" else \
                o.squeeze(1) * y_sd + y_mu
            outs.append(o.numpy()), ys.append(y.numpy())
        if seg:
            return meter.result(), meter.arrays()
        y, o = np.concatenate(ys), np.concatenate(outs)
        return task_metrics(task.kind, y, o, task.classes if task.kind == "multilabel" else None), (y, o)

    # ---------------------------------------------------------------- train
    prim = PRIMARY[task.kind]
    best, best_state, best_ep, hist = -math.inf, None, -1, []
    it = 0
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        tl = 0.0
        for x, y in dl_tr:
            for g in opt.param_groups:
                g["lr"] = lr_s[it] * g["lr_scale"]
            with amp:
                logits = net(x.to(device, non_blocking=True))
            loss = loss_fn(logits, y.to(device, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            tl += float(loss)
            it += 1
        if (ep + 1) % args.eval_every == 0 or ep == epochs - 1:
            vm, _ = evaluate(dl_ev["val"]) if "val" in dl_ev else ({prim: -tl}, None)
            score = vm[prim]
            hist.append({"epoch": ep, "train_loss": tl / max(ipe, 1), **{f"val_{k}": v for k, v in vm.items()
                                                                          if isinstance(v, (int, float))}})
            if np.isfinite(score) and score > best:
                best, best_ep = score, ep
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
            print(f"[{args.task}] ep {ep:3d} loss {tl / max(ipe, 1):.4f} val {prim} {score:.4f} "
                  f"(best {best:.4f} @ {best_ep}) {time.time() - t0:.0f}s", flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)
    res, preds = {}, {}
    for k, dl in dl_ev.items():
        res[k], preds[k] = evaluate(dl)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    rec = {"task": args.task, "model": tag, "mode": args.mode, "head": args.head if seg else "linear",
           "split": args.split, "seed": args.seed, "frac": args.frac, "shots": args.shots, "n_train": int(len(train)),
           "epochs": epochs, "best_epoch": best_ep, **res, "env": env_info()}
    jsonl.append(out / "results.jsonl", rec)  # per-process shard: parallel jobs
    (out / "runs" / f"{run_name}.json").write_text(json.dumps({**rec, "history": hist, "args": vars(args)}, indent=1),
                                                   encoding="utf-8")
    save_preds(out / "runs" / f"{run_name}_preds.npz", preds, eval_sets, seg)
    if args.save_masks and seg and "test" in eval_sets:
        no_images = {"ossn_seg"}  # Roboflow OSSN set: untraced provenance, patient names in the source file names
        if task.spec["root"] != "public" or args.task in no_images:
            print(f"[save-masks] {args.task}: not a public image set, no masks written")
        else:
            rows = eval_sets["test"][:args.save_masks]  # fixed: the first N test images, not selected by result
            dl = torch.utils.data.DataLoader(TaskDataset(task, rows, **kw), batch_size=bs, num_workers=args.workers)
            net.eval()
            masks = []
            with torch.no_grad():
                for x, _ in dl:
                    with amp:
                        o = net(x.to(device, non_blocking=True)).float().cpu()
                    m = (o.sigmoid() > 0.5) if task.seg_type == "binary" else o.argmax(1)
                    masks.append(m.numpy().astype(np.uint8))
            (out / "masks").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "masks" / f"{run_name}.npz", rows=rows, masks=np.concatenate(masks),
                                classes=np.array(task.classes), seg_type=task.seg_type)
            print(f"[save-masks] {len(rows)} test masks -> {out / 'masks' / (run_name + '.npz')}")
    print(json.dumps({k: {m: v for m, v in r.items() if m in (prim, "bacc", "f1", "map", "mae", "pearson", "mdice",
                                                                 "miou")} for k, r in res.items()}, indent=1))


if __name__ == "__main__":
    main()

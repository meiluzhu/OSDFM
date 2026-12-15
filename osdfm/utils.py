"""Distributed setup, config, schedules, checkpoints, logging."""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml


# ---------------------------------------------------------------- distributed
def init_dist():
    """torchrun sets RANK / WORLD_SIZE / LOCAL_RANK; a plain `python train.py` runs single-process."""
    if "RANK" in os.environ and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def is_dist():
    return dist.is_available() and dist.is_initialized()


def rank():
    return dist.get_rank() if is_dist() else 0


def world():
    return dist.get_world_size() if is_dist() else 1


def is_main():
    return rank() == 0


def all_reduce(t, op=None):
    if is_dist():
        dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
    return t


def barrier():
    if is_dist():
        dist.barrier()


def cpu_count():
    """CPUs this process may actually use: Slurm allocation > cgroup quota (docker / k8s) > affinity mask"""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if os.environ.get("SLURM_CPUS_ON_NODE"):
        n = min(n, int(os.environ["SLURM_CPUS_ON_NODE"]))
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


def resolve_workers(v, cap=12):
    """num_workers: int, or "auto" / -1 = CPUs per GPU process - 1 (capped)"""
    if v not in (None, "auto", -1):
        return int(v)
    local = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    return max(1, min(cap, cpu_count() // local - 1))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- config
class Cfg(dict):
    """dict with attribute access (nested)"""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(v) for v in d]
    return d


def load_cfg(path, overrides=()):
    """YAML config (`base: other.yaml` is merged first) + `a.b=value` overrides (value parsed as YAML)."""
    path = Path(path)
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in d:
        base = load_cfg(path.parent / d.pop("base"))
        d = _merge(dict(base), d)
    for o in overrides:
        k, v = o.split("=", 1)
        cur = d
        keys = k.split(".")
        for kk in keys[:-1]:
            cur = cur.setdefault(kk, {})
        cur[keys[-1]] = yaml.safe_load(v)
    return _wrap(d)


def _merge(a, b):
    for k, v in b.items():
        a[k] = _merge(dict(a[k]), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


# ---------------------------------------------------------------- schedules
def cosine_schedule(base, final, total, warmup=0, warmup_start=0.0, freeze=0):
    """per-iteration values: `freeze` iterations at 0, linear warmup, then cosine from base to final"""
    out = np.zeros(total)
    w = np.linspace(warmup_start, base, warmup) if warmup else np.array([])
    rest = total - freeze - warmup
    t = np.arange(max(rest, 0))
    c = final + 0.5 * (base - final) * (1 + np.cos(np.pi * t / max(rest, 1)))
    out[freeze:] = np.concatenate([w, c])[: total - freeze]
    return out


# ---------------------------------------------------------------- params
def param_groups(model, wd, layer_decay=1.0, num_layers=None, lr_scale_fn=None):
    """AdamW groups: no weight decay for biases / norms / tokens; optional layer-wise lr decay (ViT blocks.<i>)."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or n.endswith(".bias") or "token" in n or "pos_embed" in n or "gamma" in n
        scale = 1.0
        if num_layers is not None and layer_decay != 1.0:
            scale = layer_decay ** (num_layers + 1 - layer_id(n, num_layers))
        if lr_scale_fn is not None:
            scale *= lr_scale_fn(n)
        key = (no_wd, scale)
        g = groups.setdefault(key, {"params": [], "weight_decay": 0.0 if no_wd else wd, "lr_scale": scale,
                                    "apply_wd": not no_wd, "names": []})
        g["params"].append(p)
        g["names"].append(n)
    return list(groups.values())


def layer_id(name, num_layers):
    """0 = embeddings, i+1 = blocks.i, num_layers + 1 = everything after the blocks (norm, heads)"""
    if any(k in name for k in ("patch_embed", "cls_token", "reg_token", "mask_token", "pos_embed", "rope")):
        return 0
    if ".blocks." in f".{name}":
        i = name.split("blocks.")[1].split(".")[0]
        return int(i) + 1
    return num_layers + 1


# ---------------------------------------------------------------- checkpoints
def save_ckpt(path, **state):
    if not is_main():
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


WEIGHTS_DIR = Path(os.environ.get("OSD_WEIGHTS", Path(__file__).resolve().parents[1] / "weights"))


def create_timm(name, pretrained=True, **kw):
    """timm.create_model, but pretrained weights come from WEIGHTS_DIR/<name>.pth when that file exists
    (compute nodes without internet: fetch them once on the login node with scripts/download_weights.py)."""
    import timm
    local = WEIGHTS_DIR / f"{name}.pth"
    if not (pretrained and local.exists()):
        if pretrained and os.environ.get("HF_HUB_OFFLINE") == "1":
            raise FileNotFoundError(f"{local} not found and HF_HUB_OFFLINE=1: run scripts/download_weights.py "
                                    f"{name} on a machine with internet first")
        return timm.create_model(name, pretrained=pretrained, **kw)
    m = timm.create_model(name, pretrained=False, **kw)
    sd = torch.load(local, map_location="cpu", weights_only=True)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(("head.", "fc_norm."))]
    assert not missing, f"{local}: missing {missing[:5]}"
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[weights] {name} <- {local}")
    return m


def clean_state_dict(sd):
    """accept checkpoints from this repo (teacher / student / backbone), timm, MAE or RETFound style"""
    for k in ("teacher", "model", "state_dict", "backbone"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    out = {}
    for k, v in sd.items():
        for p in ("module.", "backbone.", "vit.", "encoder."):
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v
    return out


# ---------------------------------------------------------------- machine / software record
def env_info():
    """host, GPU type and count, library versions: stored with every run and result so that runs compared in the
    paper can be checked to come from the same machine and software"""
    import platform
    import timm
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"host": platform.node(), "gpu": gpu, "world": world(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "timm": timm.__version__}


def log_env(out_dir, **extra):
    """append env_info() to <out_dir>/env.jsonl (one line per launch: resumed segments may run elsewhere)"""
    if is_main():
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **env_info(), **extra}
        with open(Path(out_dir) / "env.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print("[env]", rec)


# ---------------------------------------------------------------- logging
class Logger:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.t0 = time.time()
        if is_main():
            self.out.mkdir(parents=True, exist_ok=True)

    def log(self, it, **vals):
        if not is_main():
            return
        vals = {k: (float(v) if torch.is_tensor(v) or isinstance(v, (np.floating, float)) else v) for k, v in vals.items()}
        vals = {"it": it, "time_min": round((time.time() - self.t0) / 60, 2), **vals}
        with open(self.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(vals) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in vals.items()), flush=True)


class Smoothed:
    def __init__(self):
        self.s, self.n = {}, {}

    def update(self, **kw):
        for k, v in kw.items():
            v = float(v)
            if math.isfinite(v):
                self.s[k] = self.s.get(k, 0.0) + v
                self.n[k] = self.n.get(k, 0) + 1

    def pop(self):
        out = {k: self.s[k] / self.n[k] for k in self.s}
        self.s, self.n = {}, {}
        return out

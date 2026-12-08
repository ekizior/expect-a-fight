from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from drafter.data import FEATURES, Sample


@dataclass
class TrainConfig:
    dim: int = 192
    n_layers: int = 3
    n_heads: int = 4
    epochs: int = 15
    minibatch: int = 192
    lr: float = 3e-4
    weight_decay: float = 1e-4
    value_coef: float = 0.5
    max_grad_norm: float = 5.0
    seed: int = 0


def make_net(cfg: TrainConfig) -> nn.Module:
    from ppo.model import RunPolicyNet

    torch.manual_seed(cfg.seed)
    return RunPolicyNet(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads)


def losses(net: nn.Module, mb: list[Sample]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ppo.model import collate

    dev = next(net.parameters()).device
    logits, value, _ = net(collate([s.feat for s in mb], dev))
    t = np.zeros(tuple(logits.shape), dtype=np.float32)
    for i, s in enumerate(mb):
        t[i, : len(s.target)] = s.target
    target = torch.from_numpy(t).to(dev)
    logp = F.log_softmax(logits, dim=-1)
    pi = -(target * torch.where(target > 0, logp, torch.zeros_like(logp))).sum(-1)
    ret = torch.tensor([s.ret for s in mb], dtype=torch.float32, device=dev)
    v = (value - ret) ** 2
    agree = (logits.argmax(-1) == torch.tensor([s.champion_idx for s in mb], device=dev)).float()
    return pi, v, agree, logp


def entropy(samples: list[Sample]) -> float:
    return sum(-sum(p * math.log(p) for p in s.target if p > 0) for s in samples) / max(1, len(samples))


@torch.no_grad()
def evaluate(net: nn.Module, samples: list[Sample], minibatch: int = 512) -> dict:
    net.eval()
    tot = torch.zeros(3, dtype=torch.float64, device=next(net.parameters()).device)
    for i in range(0, len(samples), minibatch):
        pi, v, agree, _ = losses(net, samples[i : i + minibatch])
        tot += torch.stack([pi.sum(), v.sum(), agree.sum()]).double()
    net.train()
    n = max(1, len(samples))
    pi_s, v_s, a_s = (float(x) / n for x in tot.cpu())
    return {"ce": pi_s, "kl": pi_s - entropy(samples), "v_mse": v_s, "agree": a_s}


def save_policy(net: nn.Module, path: Path, cfg: TrainConfig, extra: dict) -> None:
    arch = {"dim": cfg.dim, "n_layers": cfg.n_layers, "n_heads": cfg.n_heads}
    torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "cfg": {"features": FEATURES, **arch}, **extra}, path)


def train(train_s: list[Sample], val_s: list[Sample], out: Path, cfg: TrainConfig, log=print, device: str = "cpu") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out / "best.pt", out / "last.pt"
    if (out / "done.json").exists():
        log(f"[train] {out} already done")
        return best_path
    net = make_net(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)
    start, best = 0, math.inf
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best = ck["epoch"] + 1, ck["best_val_ce"]
        log(f"[train] resumed {out} at epoch {start}")
    (out / "train_config.json").write_text(json.dumps(asdict(cfg) | {"n_train": len(train_s), "n_val": len(val_s), "features": FEATURES, "device": device}, indent=2) + "\n")
    log(f"[train] {len(train_s)} train / {len(val_s)} val samples, target entropy train {entropy(train_s):.4f} val {entropy(val_s):.4f}")
    for ep in range(start, cfg.epochs):
        t0 = time.time()
        order = np.random.default_rng(cfg.seed * 1000 + ep).permutation(len(train_s))
        tl = torch.zeros((), dtype=torch.float64, device=device)
        ta = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, len(order), cfg.minibatch):
            mb = [train_s[j] for j in order[i : i + cfg.minibatch]]
            pi, v, agree, _ = losses(net, mb)
            loss = pi.mean() + cfg.value_coef * v.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            tl += loss.detach().double() * len(mb)
            ta += agree.sum().double()
        sched.step()
        ev = evaluate(net, val_s)
        row = {"epoch": ep, "train_loss": float(tl) / len(order), "train_agree": float(ta) / len(order), **{f"val_{k}": x for k, x in ev.items()}, "seconds": round(time.time() - t0, 1)}
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"[train] epoch {ep}: " + " ".join(f"{k}={x:.4f}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()))
        if ev["ce"] < best:
            best = ev["ce"]
            save_policy(net, best_path, cfg, {"epoch": ep, "val": ev})
        save_policy(net, last_path, cfg, {"epoch": ep, "best_val_ce": best, "optimizer": opt.state_dict(), "scheduler": sched.state_dict()})
    ck = torch.load(best_path, map_location="cpu", weights_only=True)
    (out / "done.json").write_text(json.dumps({"best_epoch": ck["epoch"], "val": ck["val"]}, indent=2) + "\n")
    log(f"[train] done: best epoch {ck['epoch']} val {ck['val']}")
    return best_path

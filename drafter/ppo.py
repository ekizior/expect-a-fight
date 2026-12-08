from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from drafter import data
from drafter.bc import TrainConfig, make_net, save_policy


@dataclass
class PPOSettings:
    lam: float = 0.97
    gamma: float = 1.0
    entropy_coef: float = 0.01
    clip: float = 0.2
    clip_high: float | None = None
    epochs: int = 2
    minibatch: int = 192
    policy_lr: float = 3e-5
    value_lr: float = 1e-4
    weight_decay: float = 1e-4
    adam_eps: float = 1e-8
    value_coef: float = 0.5
    max_grad_norm: float = 5.0
    adv_decay: float = 5e-4
    advantage: str = "gae"
    dynamic_sampling: bool = False
    std_eps: float = 1e-6

    def spire(self):
        from ppo.trainer import PPOConfig

        return PPOConfig(minibatch=self.minibatch, epochs=self.epochs, clip=self.clip, gamma=self.gamma, lam=self.lam,
                         value_coef=self.value_coef, aux_coef=0.0, policy_lr=self.policy_lr, value_lr=self.value_lr,
                         weight_decay=self.weight_decay, adam_eps=self.adam_eps, max_grad_norm=self.max_grad_norm,
                         adv_decay=self.adv_decay)


def gae(values: list[float], terminal: float, gamma: float, lam: float) -> list[float]:
    adv, out = 0.0, [0.0] * len(values)
    for t in reversed(range(len(values))):
        nxt = values[t + 1] if t + 1 < len(values) else 0.0
        r = terminal if t == len(values) - 1 else 0.0
        adv = r + gamma * nxt - values[t] + gamma * lam * adv
        out[t] = adv
    return out


def group_advantages(runs: dict[tuple[int, int], dict], s: PPOSettings) -> tuple[dict[tuple[int, int], float], dict]:
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for k in runs:
        groups[k[0]].append(k)
    out, dropped = {}, 0
    for keys in groups.values():
        rs = np.array([data.run_return(runs[k]) for k in keys])
        if len(rs) < 2 or (s.dynamic_sampling and rs.std() < s.std_eps):
            dropped += 1
            continue
        if s.advantage == "grpo":
            a = (rs - rs.mean()) / (rs.std() + s.std_eps)
        elif s.advantage == "drgrpo":
            a = rs - rs.mean()
        elif s.advantage == "rloo":
            a = rs - (rs.sum() - rs) / (len(rs) - 1)
        else:
            raise ValueError(f"unknown advantage {s.advantage!r}")
        out |= dict(zip(keys, a.tolist()))
    return out, {"groups": len(groups), "groups_dropped": dropped}


def transitions(rows: list[dict], runs: dict[tuple[int, int], dict], s: PPOSettings) -> list:
    from ppo import schema
    from ppo.encoder import featurize_row
    from ppo.trainer import Transition

    features = schema.parse_features(data.FEATURES)
    by_run: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in rows:
        if data.run_key(r) in runs:
            by_run[data.run_key(r)].append(r)
    group = group_advantages(runs, s)[0] if s.advantage != "gae" else None
    out = []
    for key, rs in by_run.items():
        if group is not None and key not in group:
            continue
        rs.sort(key=lambda r: r["reward_index"])
        values = [r["student_value"] for r in rs]
        R = data.run_return(runs[key])
        if group is None:
            advs = gae(values, R, s.gamma, s.lam)
            rets = [a + v for a, v in zip(advs, values)]
        else:
            advs, rets = [group[key]] * len(rs), [R] * len(rs)
        for r, v, a, ret in zip(rs, values, advs, rets):
            feat = featurize_row(r["obs"], r["actions"], r["metrics"], features=features)
            out.append(Transition(feat=feat, action_idx=r["chosen"], old_logprob=math.log(max(r["student_probs"][r["chosen"]], 1e-30)),
                                  value=v, advantage=a, ret=ret))
    return out


def load_net(path: Path, device: str) -> torch.nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["cfg"]
    net = make_net(TrainConfig(dim=c["dim"], n_layers=c["n_layers"], n_heads=c["n_heads"]))
    net.load_state_dict(ck["state_dict"])
    return net.to(device)


@torch.no_grad()
def logprob_gap(net: torch.nn.Module, trans: list, n: int = 256) -> float:
    from ppo.model import collate

    mb = trans[:n]
    if not mb:
        return 0.0
    dev = next(net.parameters()).device
    net.eval()
    logits, _, _ = net(collate([t.feat for t in mb], dev))
    net.train()
    lp = torch.log_softmax(logits, -1).gather(1, torch.tensor([[t.action_idx] for t in mb], device=dev)).squeeze(1)
    return float((lp.cpu() - torch.tensor([t.old_logprob for t in mb])).abs().max())


def rollout_stats(rows: list[dict], runs: dict[int, dict]) -> dict:
    ok = list(runs.values())
    n = max(1, len(ok))
    return {"runs": len(ok), "win_rate": sum(r["won"] for r in ok) / n, "mean_floor": sum(r["total_floor"] for r in ok) / n,
            "mean_return": sum(data.run_return(r) for r in ok) / n, "decisions": len(rows),
            "agree_champion": sum(r["chosen"] == r["champion_idx"] for r in rows) / max(1, len(rows)),
            "student_greedy_agree_champion": sum(int(np.argmax(r["student_probs"])) == r["champion_idx"] for r in rows) / max(1, len(rows))}


def policy_cfg(path: Path) -> TrainConfig:
    c = torch.load(path, map_location="cpu", weights_only=True)["cfg"]
    return TrainConfig(dim=c["dim"], n_layers=c["n_layers"], n_heads=c["n_heads"])


def update(policy_in: Path, state_in: Path | None, rollout: Path, out: Path, s: PPOSettings, device: str, seed: int, log=print) -> dict:
    from ppo.trainer import RunningMoments, make_optimizer, ppo_update

    t0 = time.time()
    rows, runs = data.load_run_dir(rollout)
    rows = [r for r in rows if "student_probs" in r]
    trans = transitions(rows, runs, s)
    pcfg = s.spire()
    net = load_net(policy_in, device)
    opt = make_optimizer(net, pcfg)
    adv_norm = RunningMoments(decay=s.adv_decay)
    rng = np.random.default_rng(seed)
    if state_in is not None:
        st = torch.load(state_in, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        adv_norm.mean, adv_norm.sq, adv_norm.inited = st["adv_norm"]
        rng.bit_generator.state = st["rng"]
    gap = logprob_gap(net, trans)
    if s.clip_high is None:
        stats = ppo_update(net, opt, trans, pcfg, adv_norm, s.entropy_coef, rng, torch.device(device))
    else:
        from drafter import clip_higher

        stats = clip_higher.ppo_update(net, opt, trans, pcfg, adv_norm, s.entropy_coef, rng, s.clip, s.clip_high, torch.device(device))
    out.mkdir(parents=True, exist_ok=True)
    save_policy(net, out / "policy.pt", policy_cfg(policy_in), {"settings": asdict(s)})
    torch.save({"optimizer": opt.state_dict(), "adv_norm": (adv_norm.mean, adv_norm.sq, adv_norm.inited), "rng": rng.bit_generator.state},
               out / "state.pt")
    advs = np.array([t.advantage for t in trans]) if trans else np.zeros(1)
    ginfo = group_advantages(runs, s)[1] if s.advantage != "gae" else {}
    res = {**rollout_stats(rows, runs), **ginfo, "transitions": len(trans), "logprob_gap": gap, "adv_mean": float(advs.mean()), "adv_std": float(advs.std()),
           **{f"update_{k}": float(v) for k, v in stats.items()}, "update_seconds": round(time.time() - t0, 1)}
    (out / "update.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def train_loop(cfg: dict, out: Path, procs: int, log=print) -> Path:
    import shutil

    from drafter.harness import REPO, RunConfig, run_batch

    s = PPOSettings(**cfg["ppo"])
    out.mkdir(parents=True, exist_ok=True)
    policy = out / "iter_000" / "policy.pt"
    if not policy.exists():
        policy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / cfg["init"], policy)
    state = None
    for it in range(1, cfg["iterations"] + 1):
        d = out / f"iter_{it:03d}"
        if (d / "update.json").exists():
            policy, state = d / "policy.pt", d / "state.pt"
            continue
        start = cfg["seed_start"] + (it - 1) * cfg["seed_stride"]
        g = cfg.get("group_size", 1)
        if cfg["runs_per_iter"] % g:
            raise ValueError(f"runs_per_iter {cfg['runs_per_iter']} is not a multiple of group_size {g}")
        rc = RunConfig(arm=f"{cfg['arm']}-rollout", drafter="student-sample", **cfg["harness"], procs=procs, checkpoint=str(policy),
                       seed_start=start, n_seeds=cfg["runs_per_iter"] // g, group_size=g)
        t0 = time.time()
        log(f"[iter {it}] rollout: {policy.relative_to(out)} on seeds {start}..{start + rc.n_seeds - 1} x {g}")
        run_batch(rc, d / "rollout", resume=True, log=log)
        roll_s = round(time.time() - t0, 1)
        res = update(policy, state, d / "rollout", d, s, cfg["device"], cfg.get("seed", 0) * 100_000 + it, log)
        res = {"iter": it, "rollout_seconds": roll_s, **res}
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        log(f"[iter {it}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))
        policy, state = d / "policy.pt", d / "state.pt"
    log(f"[done] final policy: {policy}")
    return policy

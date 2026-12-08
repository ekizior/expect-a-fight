from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from drafter import drafters
from drafter.data import run_key

REPO = Path(__file__).resolve().parent.parent
SPIRE = REPO / "spire-mentor"


@dataclass
class RunConfig:
    arm: str
    drafter: str
    character: str = "Ironclad"
    ascension: int = 10
    sims: int = 1000
    boss_sims: int = 4000
    act1: str = "roll"
    seed_start: int = 135_000_000
    n_seeds: int = 1
    procs: int = 8
    game_timeout_s: float = 3600.0
    max_steps: int | None = None
    checkpoint: str | None = None
    group_size: int = 1
    notes: str = ""
    seeds: list[int] = field(default_factory=list)

    def seed_list(self) -> list[int]:
        return self.seeds or list(range(self.seed_start, self.seed_start + self.n_seeds))


_POLICY: dict[str, Any] = {}


def champion_path(character: str) -> Path:
    import champions

    return Path(champions.onnx_path(character.lower()))


def champion_policy(character: str) -> Any:
    from ppo.onnx_policy import OnnxPolicy

    if character not in _POLICY:
        _POLICY[character] = OnnxPolicy(str(champion_path(character)))
    return _POLICY[character]


def is_card_reward(actions: list[dict[str, Any]]) -> bool:
    from ppo.encoder import fine_surface

    return fine_surface(actions) == "card-reward"


def route(d: Any, pol: Any, drafter: Any, rng: random.Random) -> tuple[int, dict[str, Any] | None]:
    probs, value = pol.distribution(d.obs, d.actions, d.metrics)
    champ = drafters.greedy(probs)
    if not is_card_reward(d.actions):
        return champ, None
    info = {"probs": probs, "value": value, "champion_idx": champ}
    if drafters.skip_index(d.actions) is None:
        return champ, info | {"chosen": champ, "chooser": "champion", "forced": True}
    chosen = drafter.choose(d, probs, value, rng)
    if not 0 <= chosen < len(d.actions):
        raise IndexError(f"drafter {drafter.name} returned {chosen} for {len(d.actions)} actions")
    return chosen, info | {"chosen": chosen, "chooser": drafter.name, "forced": False} | getattr(drafter, "last", {})


def play_run(seed: int, cfg: RunConfig, drafter: Any | None = None, member: int = 0) -> tuple[dict, list[dict]]:
    from ppo.env import Decision, PpoRunEnv
    from ppo.workers import _reached_second_boss

    drafter = drafter or drafters.make(cfg.drafter, cfg.checkpoint)
    pol = champion_policy(cfg.character)
    rng = random.Random(f"{drafter.name}-drafter/{seed}" + (f"/{member}" if member else ""))
    env = PpoRunEnv(
        seed=seed,
        ascension=cfg.ascension,
        character=cfg.character,
        sims=cfg.sims,
        boss_sims=cfg.boss_sims,
        act1=cfg.act1,
    )
    if cfg.max_steps is not None:
        env.max_steps = cfg.max_steps
    t0 = time.time()
    rewards: list[dict] = []
    out = env.reset()
    n_dec = 0
    while isinstance(out, Decision):
        idx, info = route(out, pol, drafter, rng)
        if info is not None:
            o = out.obs
            rewards.append(
                {
                    "seed": seed,
                    "member": member,
                    "drafter": drafter.name,
                    "reward_index": len(rewards),
                    "decision_index": n_dec,
                    "step": out.step_index,
                    "floor": out.metrics["total_floor"],
                    "act_index": out.metrics["act_index"],
                    "offered": o.get("card_reward_option_ids"),
                    "offered_upgraded": o.get("card_reward_option_upgraded"),
                    "offered_enchantments": o.get("card_reward_option_enchantments"),
                    "bundles": o.get("card_reward_bundles"),
                    "actions": out.actions,
                    **info,
                    "metrics": out.metrics,
                    "obs": o,
                }
            )
        n_dec += 1
        out = env.step(idx)
    m = out.metrics
    row = {
        "seed": seed,
        "member": member,
        "drafter": drafter.name,
        "act1": env.rm.act1,
        "won": out.won,
        "outcome": out.outcome,
        "total_floor": m["total_floor"],
        "act_index": m["act_index"],
        "hp": m["hp"],
        "max_hp": m["max_hp"],
        "deck_size": m["deck_size"],
        "reached_second_boss": _reached_second_boss(env.rm),
        "n_card_rewards": sum(not r["forced"] for r in rewards),
        "n_forced_card_rewards": sum(r["forced"] for r in rewards),
        "n_decisions": out.decisions,
        "steps": out.steps,
        "wall_s": round(time.time() - t0, 2),
    }
    return row, rewards


_STARTS: Any = None


def _init(starts: Any) -> None:
    global _STARTS
    _STARTS = starts


def _worker(i: int, seed: int, cfg: RunConfig, member: int = 0) -> tuple[dict, list[dict]]:
    _STARTS[i] = time.time()
    try:
        return play_run(seed, cfg, member=member)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:
        return {"seed": seed, "member": member, "drafter": cfg.drafter, "outcome": "error", "won": False, "error": repr(e)}, []


def _git_sha(path: Path) -> dict[str, Any]:
    sha = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(path), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    return {"sha": sha, "dirty": dirty}


def provenance(cfg: RunConfig) -> dict[str, Any]:
    from ppo.wheel_guard import wheel_identity

    onnx = champion_path(cfg.character)
    pol = champion_policy(cfg.character)
    return {
        "spire_mentor": _git_sha(SPIRE),
        "repo": _git_sha(REPO),
        "wheel": wheel_identity(),
        "champion_onnx": onnx.name,
        "champion_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "champion_features": sorted(pol.features),
        "checkpoint_sha256": hashlib.sha256(Path(cfg.checkpoint).read_bytes()).hexdigest() if cfg.checkpoint else None,
        "sts2_env": {k: v for k, v in os.environ.items() if k.startswith("STS2_")},
        "python": sys.version,
        "argv": sys.argv,
    }


def done_seeds(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    return {run_key(json.loads(l)) for l in path.read_text().splitlines() if l.strip()}


def same_config(old: dict[str, Any], new: dict[str, Any]) -> bool:
    defaults = {f.name: f.default for f in fields(RunConfig) if f.default is not MISSING}
    keys = (set(old) | set(new)) - {"procs"}
    return all(old.get(k, defaults.get(k)) == new.get(k, defaults.get(k)) for k in keys)


def run_batch(cfg: RunConfig, out_dir: Path, resume: bool = False, log: Any = print) -> list[dict]:
    sts2_env = sorted(k for k in os.environ if k.startswith("STS2_"))
    if sts2_env:
        raise RuntimeError(f"STS2_* variables set, which change the engine or search: {sts2_env}")
    if out_dir.exists() and not resume:
        raise FileExistsError(f"{out_dir} exists; pass resume to continue it")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = cfg.seed_list()
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())["config"]
        new = asdict(cfg) | {"seeds": seeds}
        if not same_config(old, new):
            raise ValueError(f"config differs from the one in {cfg_path}")
    else:
        cfg_path.write_text(json.dumps({"config": asdict(cfg) | {"seeds": seeds}, **provenance(cfg)}, indent=2) + "\n")
    runs_path = out_dir / "runs.jsonl"
    done = done_seeds(runs_path)
    todo = [(s, m) for s in seeds for m in range(cfg.group_size) if (s, m) not in done]
    log(f"[{cfg.arm}] {len(todo)}/{len(seeds) * cfg.group_size} runs to play ({len(seeds)} seeds x {cfg.group_size}), procs={cfg.procs}")
    ctx = mp.get_context("spawn")
    starts = ctx.Array("d", len(todo), lock=False)
    rows: list[dict] = []
    t0 = time.time()
    with (
        ctx.Pool(cfg.procs, initializer=_init, initargs=(starts,)) as pool,
        open(runs_path, "a") as runs_f,
        open(out_dir / "card_rewards.jsonl", "a") as cr_f,
    ):
        pending = {pool.apply_async(_worker, (i, s, cfg, m)): (i, s, m) for i, (s, m) in enumerate(todo)}
        while pending:
            ready = [ar for ar in pending if ar.ready()]
            now = time.time()
            for ar in list(pending):
                i, s, m = pending[ar]
                if ar in ready:
                    try:
                        row, crs = ar.get()
                    except Exception as e:
                        row, crs = {"seed": s, "member": m, "drafter": cfg.drafter, "outcome": "error", "won": False, "error": repr(e)}, []
                elif starts[i] > 0 and now - starts[i] > cfg.game_timeout_s:
                    row, crs = {"seed": s, "member": m, "drafter": cfg.drafter, "outcome": "timeout", "won": False, "age_s": round(now - starts[i], 1)}, []
                else:
                    continue
                del pending[ar]
                for cr in crs:
                    cr_f.write(json.dumps(cr) + "\n")
                runs_f.write(json.dumps(row) + "\n")
                cr_f.flush()
                runs_f.flush()
                rows.append(row)
                wins = sum(bool(r.get("won")) for r in rows)
                log(
                    f"[{cfg.arm}] {len(rows)}/{len(todo)} seed={s}" + (f"/{m}" if cfg.group_size > 1 else "") + f" {row['outcome']} floor={row.get('total_floor')} "
                    f"wall={row.get('wall_s')}s | won {wins}/{len(rows)} | elapsed {time.time() - t0:.0f}s"
                )
            if pending and not ready:
                time.sleep(0.5)
        if any(r["outcome"] == "timeout" for r in rows):
            pool.terminate()
    return rows

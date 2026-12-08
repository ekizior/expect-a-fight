from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from drafter import data, drafters
from drafter.harness import RunConfig, champion_policy, is_card_reward, route


@dataclass
class ForkConfig:
    k: int = 8
    close_p: float = 0.95
    control_frac: float = 0.1


def fork_seed(seed: int, decision_index: int, k: int) -> int:
    return (seed * 1_000_003 + decision_index * 8_191 + k) & 0x7FFF_FFFF


def unit(*parts: Any) -> float:
    h = hashlib.sha256("/".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def start(seed: int, cfg: RunConfig) -> Any:
    from ppo.env import PpoRunEnv

    env = PpoRunEnv(seed=seed, ascension=cfg.ascension, character=cfg.character, sims=cfg.sims, boss_sims=cfg.boss_sims, act1=cfg.act1)
    if cfg.max_steps is not None:
        env.max_steps = cfg.max_steps
    return env


def replay_to(seed: int, cfg: RunConfig, decision_index: int, member: int = 0) -> tuple[Any, Any, Any, random.Random]:
    from ppo.env import Decision

    drafter = drafters.make(cfg.drafter, cfg.checkpoint)
    pol = champion_policy(cfg.character)
    rng = random.Random(f"{drafter.name}-drafter/{seed}" + (f"/{member}" if member else ""))
    env = start(seed, cfg)
    out = env.reset()
    for _ in range(decision_index):
        if not isinstance(out, Decision):
            raise RuntimeError(f"seed {seed} ended before decision {decision_index}")
        idx, _ = route(out, pol, drafter, rng)
        out = env.step(idx)
    if not isinstance(out, Decision) or not is_card_reward(out.actions):
        raise RuntimeError(f"seed {seed} decision {decision_index} is not a card reward")
    return env, out, drafter, rng


def playout(env: Any, d: Any, idx: int, s: int, cfg: RunConfig, drafter: Any, rng: random.Random) -> dict:
    from ppo.env import Decision, PpoRunEnv

    t0 = time.time()
    pol = champion_policy(cfg.character)
    rm = env.rm.clone()
    rm.reseed_run(s)
    f = PpoRunEnv.from_fork(rm, like=env, sims=cfg.sims, boss_sims=cfg.boss_sims, max_steps=env.max_steps, agent_seed=s)
    f._pending_actions = list(d.actions)
    out = f.step(idx)
    next_offer, n_rewards = None, 0
    while isinstance(out, Decision):
        i, info = route(out, pol, drafter, rng)
        if info is not None:
            n_rewards += 1
            if next_offer is None:
                next_offer = out.obs.get("card_reward_option_ids")
        out = f.step(i)
    m = out.metrics
    run = {"won": bool(out.won), "total_floor": m["total_floor"]}
    return {"won": run["won"], "outcome": out.outcome, "total_floor": m["total_floor"], "act_index": m["act_index"],
            "return": data.run_return(run), "next_offer": next_offer, "n_card_rewards": n_rewards, "steps": out.steps,
            "wall_s": round(time.time() - t0, 2)}


def fork_option(seed: int, decision_index: int, option: int, cfg: RunConfig, fc: ForkConfig, offered: Any = None) -> list[dict]:
    env, d, drafter, _ = replay_to(seed, cfg, decision_index)
    if offered is not None and d.obs.get("card_reward_option_ids") != offered:
        raise RuntimeError(f"replay of seed {seed} decision {decision_index} offers {d.obs.get('card_reward_option_ids')}, logged {offered}")
    rows = []
    for k in range(fc.k):
        s = fork_seed(seed, decision_index, k)
        r = playout(env, d, option, s, cfg, drafter, random.Random(f"fork/{seed}/{decision_index}/{k}"))
        rows.append({"seed": seed, "decision_index": decision_index, "option": option, "k": k, "reseed": s} | r)
    return rows


def select_states(rewards: list[dict], fc: ForkConfig) -> list[dict]:
    out = []
    for r in rewards:
        if r.get("member", 0) != 0 or not data.drafted(r) or "student_probs" not in r:
            continue
        top = max(r["student_probs"])
        close = top < fc.close_p
        if close or unit("control", r["seed"], r["decision_index"]) < fc.control_frac:
            out.append(r | {"close": close})
    return out


def _task(args: tuple) -> tuple[tuple, list[dict]]:
    key, cfg, fc, offered = args
    seed, dec, opt = key
    try:
        return key, fork_option(seed, dec, opt, cfg, fc, offered)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:
        return key, [{"seed": seed, "decision_index": dec, "option": opt, "outcome": "error", "error": repr(e)}]


def done_tasks(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    rows = data.read_jsonl(path)
    return {(r["seed"], r["decision_index"], r["option"]) for r in rows if r.get("outcome") != "error"}


def run_forks(cfg: RunConfig, fc: ForkConfig, out_dir: Path, log: Any = print) -> int:
    rewards = data.read_jsonl(out_dir / "card_rewards.jsonl")
    states = select_states(rewards, fc)
    fc_path = out_dir / "fork_config.json"
    if fc_path.exists() and json.loads(fc_path.read_text()) != asdict(fc):
        raise ValueError(f"fork config differs from the one in {fc_path}")
    fc_path.write_text(json.dumps(asdict(fc), indent=2) + "\n")
    state_rows = [{k: s[k] for k in ("seed", "reward_index", "decision_index", "floor", "act_index", "offered", "offered_upgraded",
                                     "probs", "champion_idx", "student_probs", "student_value", "chosen", "close")} | {"actions": s["actions"]}
                  for s in states]
    (out_dir / "fork_states.jsonl").write_text("".join(json.dumps(r) + "\n" for r in state_rows))
    forks_path = out_dir / "forks.jsonl"
    done = done_tasks(forks_path)
    if forks_path.exists():
        kept = [l for l in forks_path.read_text().splitlines() if l.strip() and json.loads(l).get("outcome") != "error"]
        forks_path.write_text("".join(l + "\n" for l in kept))
    todo = [((s["seed"], s["decision_index"], o), cfg, fc, s["offered"]) for s in states for o in range(len(s["actions"]))
            if (s["seed"], s["decision_index"], o) not in done]
    n_close = sum(s["close"] for s in states)
    log(f"[forks] {len(states)} states ({n_close} close, {len(states) - n_close} control), {len(todo)} option tasks to play, k={fc.k}, procs={cfg.procs}")
    t0, n, errors = time.time(), 0, 0
    with mp.get_context("spawn").Pool(cfg.procs) as pool, open(forks_path, "a") as f:
        for key, rows in pool.imap_unordered(_task, todo):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += 1
            errors += rows[0].get("outcome") == "error"
            log(f"[forks] {n}/{len(todo)} seed={key[0]} dec={key[1]} opt={key[2]} "
                + (f"ERROR {rows[0]['error'][:120]}" if rows[0].get("outcome") == "error" else f"wins {sum(r['won'] for r in rows)}/{len(rows)} wall {sum(r['wall_s'] for r in rows):.0f}s")
                + f" | errors {errors} | elapsed {time.time() - t0:.0f}s")
    return errors

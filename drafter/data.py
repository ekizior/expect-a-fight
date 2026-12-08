from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drafter import drafters

FEATURES = "card_mods,reward_upgrade"


@dataclass
class Sample:
    feat: Any
    target: list[float]
    ret: float
    seed: int
    champion_idx: int


def run_key(r: dict) -> tuple[int, int]:
    return r["seed"], r.get("member", 0)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run_return(run: dict) -> float:
    from ppo.rewards import ShapingConfig, base_value

    return base_value({"total_floor": run["total_floor"], "ascension": 10}, bool(run["won"]), ShapingConfig())


def drafted(row: dict) -> bool:
    return not row.get("forced", False) and drafters.skip_index(row["actions"]) is not None


def load_run_dir(run_dir: Path) -> tuple[list[dict], dict[tuple[int, int], dict]]:
    runs = {run_key(r): r for r in read_jsonl(run_dir / "runs.jsonl") if r["outcome"] not in ("error", "timeout")}
    rows = [r for r in read_jsonl(run_dir / "card_rewards.jsonl") if run_key(r) in runs and drafted(r)]
    return rows, runs


def featurize(rows: list[dict], runs: dict[tuple[int, int], dict]) -> list[Sample]:
    from ppo import schema
    from ppo.encoder import featurize_row

    features = schema.parse_features(FEATURES)
    out = []
    for r in rows:
        feat = featurize_row(r["obs"], r["actions"], r["metrics"], features=features)
        if feat.n_actions != len(r["probs"]):
            raise ValueError(f"seed {r['seed']} step {r['step']}: {feat.n_actions} actions vs {len(r['probs'])} probs")
        z = sum(r["probs"])
        out.append(Sample(feat, [p / z for p in r["probs"]], run_return(runs[run_key(r)]), r["seed"], r["champion_idx"]))
    return out


def check_featurization(rows: list[dict], character: str = "Ironclad") -> float:
    from drafter.harness import champion_policy

    pol = champion_policy(character)
    worst = 0.0
    for r in rows:
        probs, _ = pol.distribution(r["obs"], r["actions"], r["metrics"])
        worst = max(worst, max(abs(a - b) for a, b in zip(probs, r["probs"])))
    return worst


def is_val(seed: int, val_mod: int) -> bool:
    return seed % val_mod == 0

from __future__ import annotations

import random
from typing import Any


def greedy(probs: list[float]) -> int:
    return max(range(len(probs)), key=probs.__getitem__)


def skip_index(actions: list[dict[str, Any]]) -> int | None:
    for i, a in enumerate(actions):
        if a.get("action") == "pick_card_reward" and a.get("idx") is None:
            return i
    return None


class ChampionDrafter:
    name = "champion"

    def choose(self, d: Any, probs: list[float], value: float, rng: random.Random) -> int:
        return greedy(probs)


class RandomDrafter:
    name = "random"

    def choose(self, d: Any, probs: list[float], value: float, rng: random.Random) -> int:
        return rng.randrange(len(d.actions))


class SkipDrafter:
    name = "skip"

    def choose(self, d: Any, probs: list[float], value: float, rng: random.Random) -> int:
        i = skip_index(d.actions)
        if i is None:
            raise RuntimeError(f"card reward without a skip action: {d.actions!r}")
        return i


class StudentDrafter:
    name = "student"

    def __init__(self, checkpoint: str) -> None:
        import torch
        from ppo.net_policy import NetPolicy

        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True).get("cfg", {})
        arch = {k: cfg[k] for k in ("dim", "n_layers", "n_heads") if k in cfg}
        self.policy = NetPolicy(checkpoint, **arch)
        if not self.policy.features:
            raise ValueError(f"{checkpoint} has no feature set in its cfg")

    def choose(self, d: Any, probs: list[float], value: float, rng: random.Random) -> int:
        own, _ = self.policy.distribution(d.obs, d.actions, d.metrics)
        return greedy(own)


def sample(probs: list[float], rng: random.Random) -> int:
    u, acc = rng.random() * sum(probs), 0.0
    for i, p in enumerate(probs):
        acc += p
        if u < acc:
            return i
    return max(i for i, p in enumerate(probs) if p > 0)


class SamplingStudentDrafter(StudentDrafter):
    name = "student-sample"

    def choose(self, d: Any, probs: list[float], value: float, rng: random.Random) -> int:
        own, v = self.policy.distribution(d.obs, d.actions, d.metrics)
        self.last = {"student_probs": own, "student_value": v}
        return sample(own, rng)


DRAFTERS = {c.name: c for c in (ChampionDrafter, RandomDrafter, SkipDrafter, StudentDrafter, SamplingStudentDrafter)}
_CACHE: dict[tuple[str, str | None], Any] = {}


def make(name: str, checkpoint: str | None = None) -> Any:
    key = (name, checkpoint)
    if key not in _CACHE:
        if name in ("student", "student-sample"):
            if not checkpoint:
                raise ValueError(f"the {name} drafter needs a checkpoint")
            _CACHE[key] = DRAFTERS[name](checkpoint)
        else:
            _CACHE[key] = DRAFTERS[name]()
    return _CACHE[key]

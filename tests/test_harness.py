import random
from types import SimpleNamespace

import pytest

from drafter import drafters, harness
from drafter.harness import RunConfig, play_run, route

SEEDS = [135_000_000, 135_000_001, 135_000_002]
CFG = RunConfig(arm="test", drafter="champion", sims=20, boss_sims=40)

CARD = [{"action": "pick_card_reward", "idx": 0}, {"action": "pick_card_reward", "idx": 1}, {"action": "pick_card_reward", "idx": None}]
PATH = [{"action": "choose_map_node", "col": 0, "row": 1}, {"action": "choose_map_node", "col": 2, "row": 1}]


class FixedPolicy:
    def __init__(self, probs):
        self.probs = probs

    def distribution(self, obs, actions, metrics):
        return self.probs[: len(actions)], 0.5


class Spy:
    name = "spy"

    def __init__(self, inner=None):
        self.inner = inner or drafters.ChampionDrafter()
        self.calls = []

    def choose(self, d, probs, value, rng):
        self.calls.append(d)
        return self.inner.choose(d, probs, value, rng)


def fake(actions):
    return SimpleNamespace(actions=actions, obs={}, metrics={})


def test_route_card_reward_goes_to_drafter():
    spy = Spy(drafters.SkipDrafter())
    idx, info = route(fake(CARD), FixedPolicy([0.7, 0.2, 0.1]), spy, random.Random(0))
    assert len(spy.calls) == 1
    assert idx == 2 and info["champion_idx"] == 0 and info["chosen"] == 2


def test_route_other_surfaces_go_to_champion():
    spy = Spy(drafters.SkipDrafter())
    idx, info = route(fake(PATH), FixedPolicy([0.3, 0.7]), spy, random.Random(0))
    assert spy.calls == [] and info is None and idx == 1


def test_forced_card_reward_goes_to_champion():
    spy = Spy(drafters.RandomDrafter())
    idx, info = route(fake(CARD[:2]), FixedPolicy([0.2, 0.8]), spy, random.Random(0))
    assert spy.calls == [] and idx == 1
    assert info["forced"] and info["chooser"] == "champion" and info["chosen"] == 1


def test_real_forced_screen_is_logged_and_not_drafted():
    spy = Spy(drafters.SkipDrafter())
    row, rewards = play_run(135_000_051, CFG, spy)
    forced = [r for r in rewards if r["forced"]]
    assert forced and forced[0]["floor"] == 0 and forced[0]["bundles"]
    assert all(r["chooser"] == "champion" and r["chosen"] == r["champion_idx"] for r in forced)
    assert row["n_forced_card_rewards"] == len(forced) and row["outcome"] != "error"
    assert len(spy.calls) == row["n_card_rewards"]


def test_skip_drafter_has_no_fallback():
    with pytest.raises(RuntimeError):
        drafters.SkipDrafter().choose(fake(CARD[:2]), [0.5, 0.5], 0.0, random.Random(0))


def test_real_run_routes_every_card_reward_and_nothing_else(monkeypatch):
    seen = []
    real = harness.route

    def spy_route(d, pol, dr, rng):
        seen.append(harness.is_card_reward(d.actions))
        return real(d, pol, dr, rng)

    monkeypatch.setattr(harness, "route", spy_route)
    spy = Spy(drafters.RandomDrafter())
    row, rewards = play_run(SEEDS[1], CFG, spy)
    assert sum(seen) > 0 and len(seen) > sum(seen)
    assert len(spy.calls) == row["n_card_rewards"] == sum(not r["forced"] for r in rewards)
    assert len(rewards) == sum(seen) == row["n_card_rewards"] + row["n_forced_card_rewards"]
    assert all(harness.is_card_reward(d.actions) and drafters.skip_index(d.actions) is not None for d in spy.calls)
    assert all(r["chosen"] < len(r["actions"]) for r in rewards)


@pytest.mark.parametrize("name", ["champion", "random", "skip"])
def test_deterministic(name):
    cfg = RunConfig(**{**CFG.__dict__, "drafter": name})
    a, ra = play_run(SEEDS[2], cfg)
    b, rb = play_run(SEEDS[2], cfg)
    a.pop("wall_s"), b.pop("wall_s")
    assert a == b and ra == rb


def test_skip_drafter_always_skips():
    row, rewards = play_run(SEEDS[0], RunConfig(**{**CFG.__dict__, "drafter": "skip"}))
    assert rewards and all(r["actions"][r["chosen"]]["idx"] is None for r in rewards if not r["forced"])


def pure_champion(seed, cfg):
    from ppo.env import Decision, PpoRunEnv

    pol = harness.champion_policy(cfg.character)
    env = PpoRunEnv(seed=seed, ascension=cfg.ascension, character=cfg.character, sims=cfg.sims, boss_sims=cfg.boss_sims, act1=cfg.act1)
    out = env.reset()
    while isinstance(out, Decision):
        probs, _ = pol.distribution(out.obs, out.actions, out.metrics)
        out = env.step(drafters.greedy(probs))
    return out, env.rm.act1


@pytest.mark.parametrize("seed", SEEDS)
def test_champion_drafter_matches_pure_champion(seed):
    row, _ = play_run(seed, CFG)
    term, act1 = pure_champion(seed, CFG)
    assert (row["won"], row["outcome"], row["steps"], row["n_decisions"], row["act1"]) == (term.won, term.outcome, term.steps, term.decisions, act1)
    assert {k: row[k] for k in ("total_floor", "act_index", "hp", "max_hp", "deck_size")} == {k: term.metrics[k] for k in ("total_floor", "act_index", "hp", "max_hp", "deck_size")}

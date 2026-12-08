import random

import pytest

from drafter import bc, data, forks
from drafter.harness import RunConfig, champion_policy, play_run, route, run_batch

TINY = bc.TrainConfig(dim=32, n_layers=1, n_heads=2)
HARNESS = {"character": "Ironclad", "ascension": 10, "sims": 20, "boss_sims": 40, "act1": "roll"}
SEED = 135_000_051


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    path = tmp_path_factory.mktemp("init") / "init.pt"
    bc.save_policy(bc.make_net(TINY), path, TINY, {})
    return RunConfig(arm="test", drafter="student-sample", checkpoint=str(path), **HARNESS)


@pytest.fixture(scope="module")
def main_run(cfg):
    return play_run(SEED, cfg)


def first_drafted(crs):
    return next(c for c in crs if data.drafted(c))


def test_replay_reaches_the_logged_state(cfg, main_run):
    c = first_drafted(main_run[1])
    env, d, _, _ = forks.replay_to(SEED, cfg, c["decision_index"])
    assert d.obs.get("card_reward_option_ids") == c["offered"]


def test_forks_are_deterministic_and_k_changes_the_future(cfg, main_run):
    c = first_drafted(main_run[1])
    fc = forks.ForkConfig(k=3)
    a = forks.fork_option(SEED, c["decision_index"], 0, cfg, fc, c["offered"])
    b = forks.fork_option(SEED, c["decision_index"], 0, cfg, fc, c["offered"])
    strip = lambda rows: [{k: v for k, v in r.items() if k != "wall_s"} for r in rows]
    assert strip(a) == strip(b)
    assert len({(r["steps"], r["total_floor"], str(r["next_offer"])) for r in a}) > 1
    assert len({r["reseed"] for r in a}) == 3


def test_forking_leaves_the_main_run_unchanged(cfg, main_run):
    from ppo.env import Decision

    row, crs = main_run
    c = first_drafted(crs)
    env, d, drafter, rng = forks.replay_to(SEED, cfg, c["decision_index"])
    for k in range(2):
        forks.playout(env, d, 0, forks.fork_seed(SEED, c["decision_index"], k), cfg, drafter, random.Random(k))
    pol = champion_policy(cfg.character)
    out = d
    while isinstance(out, Decision):
        i, _ = route(out, pol, drafter, rng)
        out = env.step(i)
    assert (out.won, out.metrics["total_floor"], out.steps) == (row["won"], row["total_floor"], row["steps"])


def test_run_forks_end_to_end_and_resume(cfg, tmp_path):
    batch = RunConfig(**{**cfg.__dict__, "seed_start": SEED, "n_seeds": 1, "procs": 2})
    out = tmp_path / "f"
    run_batch(batch, out, log=lambda m: None)
    fc = forks.ForkConfig(k=2, close_p=1.01)
    assert forks.run_forks(batch, fc, out, log=lambda m: None) == 0
    states = data.read_jsonl(out / "fork_states.jsonl")
    rows = data.read_jsonl(out / "forks.jsonl")
    assert states and all(s["close"] for s in states)
    assert len(rows) == 2 * sum(len(s["actions"]) for s in states)
    lines = []
    forks.run_forks(batch, fc, out, log=lines.append)
    assert "0 option tasks" in lines[0]
    with pytest.raises(ValueError):
        forks.run_forks(batch, forks.ForkConfig(k=3, close_p=1.01), out, log=lambda m: None)

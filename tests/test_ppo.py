import json

import pytest
import torch

from drafter import bc, data, ppo
from drafter.harness import RunConfig, play_run

TINY = bc.TrainConfig(dim=32, n_layers=1, n_heads=2)
HARNESS = {"character": "Ironclad", "ascension": 10, "sims": 20, "boss_sims": 40, "act1": "roll"}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = tmp_path_factory.mktemp("init") / "init.pt"
    bc.save_policy(bc.make_net(TINY), path, TINY, {})
    return path


def test_gae_matches_hand_calculation():
    v, R, lam = [0.3, 0.5, 0.4], 1.0, 0.9
    d2 = R - 0.4
    d1 = 0.4 - 0.5
    d0 = 0.5 - 0.3
    a2 = d2
    a1 = d1 + lam * a2
    a0 = d0 + lam * a1
    assert ppo.gae(v, R, 1.0, lam) == pytest.approx([a0, a1, a2])
    assert ppo.gae(v, R, 1.0, 1.0) == pytest.approx([R - x for x in v])


def test_sampling_student_logs_reproducible_logprobs(ckpt):
    cfg = RunConfig(arm="test", drafter="student-sample", checkpoint=str(ckpt), **HARNESS)
    row, rewards = play_run(135_000_051, cfg)
    again = play_run(135_000_051, cfg)[1]
    assert [r["chosen"] for r in rewards] == [r["chosen"] for r in again]
    drafted = [r for r in rewards if not r["forced"]]
    assert drafted and all("student_probs" in r and 0 <= r["chosen"] < len(r["actions"]) for r in drafted)
    assert all("student_probs" not in r for r in rewards if r["forced"])
    rows = json.loads(json.dumps([r for r in rewards if data.drafted(r)]))
    trans = ppo.transitions(rows, {data.run_key(row): json.loads(json.dumps(row))}, ppo.PPOSettings())
    assert len(trans) == len(rows)
    assert ppo.logprob_gap(ppo.load_net(ckpt, "cpu"), trans) < 1e-5
    assert trans[-1].ret == pytest.approx(data.run_return(row))


def test_train_loop_updates_and_resumes(ckpt, tmp_path):
    cfg = {"arm": "ppo-test", "init": str(ckpt), "iterations": 1, "runs_per_iter": 2, "seed_start": 990_000_000, "seed_stride": 1000,
           "harness": HARNESS, "device": "cpu", "ppo": {"minibatch": 16}}
    lines = []
    ppo.train_loop(cfg, tmp_path, 2, lines.append)
    first = (tmp_path / "iter_001" / "update.json").stat().st_mtime
    cfg["iterations"] = 2
    final = ppo.train_loop(cfg, tmp_path, 2, lines.append)
    assert final == tmp_path / "iter_002" / "policy.pt"
    assert (tmp_path / "iter_001" / "update.json").stat().st_mtime == first
    m = [json.loads(l) for l in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in m] == [1, 2]
    assert all(r["transitions"] > 0 and r["logprob_gap"] < 1e-5 for r in m)
    a = torch.load(ckpt, weights_only=True)["state_dict"]
    b = torch.load(final, weights_only=True)["state_dict"]
    assert any(not torch.equal(a[k], b[k]) for k in a)
    from drafter.drafters import SamplingStudentDrafter, StudentDrafter

    StudentDrafter(str(final))
    SamplingStudentDrafter(str(final))


def fake_runs(returns: dict[int, list[float]]) -> dict:
    out = {}
    for seed, rs in returns.items():
        for m, r in enumerate(rs):
            out[(seed, m)] = {"seed": seed, "member": m, "won": False, "total_floor": r * 2 * 46}
    return out


def test_group_advantages_match_hand_calculation():
    import numpy as np

    runs = fake_runs({1: [0.2, 0.4, 0.9], 2: [0.5, 0.5, 0.5], 3: [0.3]})
    r = np.array([0.2, 0.4, 0.9])
    adv, info = ppo.group_advantages(runs, ppo.PPOSettings(advantage="rloo"))
    assert [adv[(1, m)] for m in range(3)] == pytest.approx([0.2 - 0.65, 0.4 - 0.55, 0.9 - 0.3])
    assert [adv[(2, m)] for m in range(3)] == pytest.approx([0, 0, 0])
    assert (3, 0) not in adv and info == {"groups": 3, "groups_dropped": 1}
    adv, _ = ppo.group_advantages(runs, ppo.PPOSettings(advantage="drgrpo"))
    assert [adv[(1, m)] for m in range(3)] == pytest.approx(list(r - r.mean()))
    adv, _ = ppo.group_advantages(runs, ppo.PPOSettings(advantage="grpo"))
    assert [adv[(1, m)] for m in range(3)] == pytest.approx(list((r - r.mean()) / (r.std() + 1e-6)))
    adv, info = ppo.group_advantages(runs, ppo.PPOSettings(advantage="grpo", dynamic_sampling=True))
    assert (2, 0) not in adv and info["groups_dropped"] == 2


def test_grouped_train_loop_with_rloo(ckpt, tmp_path):
    cfg = {"arm": "rloo-test", "init": str(ckpt), "iterations": 1, "runs_per_iter": 4, "group_size": 2, "seed_start": 991_000_000,
           "seed_stride": 1000, "harness": HARNESS, "device": "cpu", "ppo": {"minibatch": 16, "advantage": "rloo", "value_coef": 0.0}}
    ppo.train_loop(cfg, tmp_path, 2, lambda m: None)
    m = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert m["runs"] == 4 and m["groups"] == 2 and m["logprob_gap"] < 1e-5
    rows, runs = data.load_run_dir(tmp_path / "iter_001" / "rollout")
    adv, _ = ppo.group_advantages(runs, ppo.PPOSettings(advantage="rloo"))
    for seed in {k[0] for k in runs}:
        assert adv[(seed, 0)] == pytest.approx(-adv[(seed, 1)])
        assert adv[(seed, 0)] == pytest.approx(data.run_return(runs[(seed, 0)]) - data.run_return(runs[(seed, 1)]))
    drafted = [r for r in rows if "student_probs" in r]
    trans = ppo.transitions(drafted, runs, ppo.PPOSettings(advantage="rloo"))
    assert len(trans) == len(drafted)
    assert sorted(round(t.advantage, 9) for t in trans) == sorted(round(adv[data.run_key(r)], 9) for r in drafted)

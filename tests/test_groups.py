import json
from dataclasses import asdict

import pytest

from drafter import bc, data
from drafter.harness import RunConfig, play_run, run_batch, same_config

TINY = bc.TrainConfig(dim=32, n_layers=1, n_heads=2)
HARNESS = {"character": "Ironclad", "ascension": 10, "sims": 20, "boss_sims": 40, "act1": "roll"}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = tmp_path_factory.mktemp("init") / "init.pt"
    bc.save_policy(bc.make_net(TINY), path, TINY, {})
    return path


def test_members_share_the_seed_until_picks_differ(ckpt):
    cfg = RunConfig(arm="test", drafter="student-sample", checkpoint=str(ckpt), **HARNESS)
    runs = [play_run(135_000_051, cfg, member=m) for m in range(3)]
    picks = [[r["chosen"] for r in crs] for _, crs in runs]
    assert len({tuple(p) for p in picks}) > 1
    first = [crs[0]["offered"] for _, crs in runs]
    assert first[0] == first[1] == first[2]
    assert all(row["member"] == m and all(c["member"] == m for c in crs) for m, (row, crs) in enumerate(runs))
    assert [r["chosen"] for r in play_run(135_000_051, cfg)[1]] == picks[0]


def test_run_batch_groups_and_resume(ckpt, tmp_path):
    cfg = RunConfig(arm="test", drafter="student-sample", checkpoint=str(ckpt), seed_start=135_000_051, n_seeds=2, procs=2, group_size=2, **HARNESS)
    run_batch(cfg, tmp_path / "g", log=lambda m: None)
    rows, runs = data.load_run_dir(tmp_path / "g")
    assert sorted(runs) == [(135_000_051, 0), (135_000_051, 1), (135_000_052, 0), (135_000_052, 1)]
    assert {data.run_key(r) for r in rows} <= set(runs)
    lines = []
    run_batch(cfg, tmp_path / "g", resume=True, log=lines.append)
    assert any("0/4 runs to play" in l for l in lines)


def test_old_configs_without_group_size_still_resume():
    new = asdict(RunConfig(arm="a", drafter="champion")) | {"seeds": [1]}
    old = {k: v for k, v in new.items() if k != "group_size"}
    assert same_config(old, new)
    assert not same_config(old, new | {"group_size": 2})
    assert same_config(old | {"procs": 3}, new)

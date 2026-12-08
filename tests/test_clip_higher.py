import copy
import dataclasses
import math

import numpy as np
import pytest
import torch

from drafter import bc, clip_higher, data, ppo
from drafter.harness import RunConfig, play_run

TINY = bc.TrainConfig(dim=32, n_layers=1, n_heads=2)
HARNESS = {"character": "Ironclad", "ascension": 10, "sims": 20, "boss_sims": 40, "act1": "roll"}


class FixedNorm:
    mean, std = 0.0, 1.0

    def update(self, x):
        pass


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    path = tmp_path_factory.mktemp("init") / "init.pt"
    bc.save_policy(bc.make_net(TINY), path, TINY, {})
    cfg = RunConfig(arm="test", drafter="student-sample", checkpoint=str(path), **HARNESS)
    row, rewards = play_run(135_000_051, cfg)
    rows = [r for r in rewards if data.drafted(r)]
    trans = ppo.transitions(rows, {data.run_key(row): row}, ppo.PPOSettings())
    return path, trans


def run(path, trans, s, fn, norm=None, **kw):
    from ppo.trainer import RunningMoments, make_optimizer

    torch.manual_seed(0)
    net = ppo.load_net(path, "cpu")
    pcfg = s.spire()
    opt = make_optimizer(net, pcfg)
    stats = fn(net, opt, trans, pcfg, norm or RunningMoments(decay=s.adv_decay), s.entropy_coef, np.random.default_rng(3), **kw)
    return net.state_dict(), stats


def test_matches_spire_update_when_symmetric(setup):
    from ppo.trainer import ppo_update

    path, trans = setup
    s = ppo.PPOSettings(minibatch=4, policy_lr=1e-3)
    a, sa = run(path, trans, s, ppo_update)
    b, sb = run(path, trans, s, clip_higher.ppo_update, clip_low=s.clip, clip_high=s.clip)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert all(sa[k] == pytest.approx(sb[k], abs=1e-12) for k in sa)
    assert sb["clipfrac"] == pytest.approx(sb["clipfrac_low"] + sb["clipfrac_high"])


def test_high_clip_lets_positive_advantage_ratio_grow(setup):
    path, trans = setup
    net = ppo.load_net(path, "cpu")
    with torch.no_grad():
        from ppo.model import collate

        logits, _, _ = net(collate([t.feat for t in trans], torch.device("cpu")))
        lp = torch.log_softmax(logits, -1).gather(1, torch.tensor([[t.action_idx] for t in trans])).squeeze(1)
    pushed = [dataclasses.replace(t, old_logprob=float(l) - math.log(1.25), advantage=1.0) for t, l in zip(trans, lp)]
    s = ppo.PPOSettings(minibatch=len(trans), epochs=1, entropy_coef=0.0, value_coef=0.0, weight_decay=0.0, policy_lr=1e-3)
    init = copy.deepcopy(net.state_dict())
    sym, st_sym = run(path, pushed, s, clip_higher.ppo_update, norm=FixedNorm(), clip_low=0.2, clip_high=0.2)
    hi, st_hi = run(path, pushed, s, clip_higher.ppo_update, norm=FixedNorm(), clip_low=0.2, clip_high=0.28)
    assert all(torch.equal(init[k], sym[k]) for k in init)
    assert any(not torch.equal(init[k], hi[k]) for k in init)
    assert st_sym["clipfrac_high_active"] == pytest.approx(1.0) and st_hi["clipfrac_high_active"] == pytest.approx(0.0)


def test_train_loop_with_clip_high(setup, tmp_path):
    path, _ = setup
    cfg = {"arm": "ch-test", "init": str(path), "iterations": 1, "runs_per_iter": 4, "group_size": 2, "seed_start": 992_000_000,
           "seed_stride": 1000, "harness": HARNESS, "device": "cpu",
           "ppo": {"minibatch": 16, "advantage": "drgrpo", "value_coef": 0.0, "clip_high": 0.28}}
    ppo.train_loop(cfg, tmp_path, 2, lambda m: None)
    import json

    m = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert m["runs"] == 4 and "update_clipfrac_high" in m and m["logprob_gap"] < 1e-5

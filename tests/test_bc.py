import json

import pytest
import torch
import torch.nn.functional as F

from drafter import bc, data, drafters
from drafter.harness import RunConfig, play_run

CFG = RunConfig(arm="test", drafter="champion", sims=20, boss_sims=40)
TINY = bc.TrainConfig(dim=32, n_layers=1, n_heads=2, epochs=2, minibatch=16)


@pytest.fixture(scope="module")
def logged():
    rows, runs = [], {}
    for seed in (135_000_000, 135_000_051):
        row, rewards = play_run(seed, CFG)
        runs[data.run_key(row)] = json.loads(json.dumps(row))
        rows += json.loads(json.dumps(rewards))
    return rows, runs


def test_logged_obs_reproduce_champion_probs(logged):
    rows, _ = logged
    assert data.check_featurization(rows) == 0.0


def test_dataset_drops_forced_screens_and_sets_targets(logged):
    rows, runs = logged
    kept = [r for r in rows if data.drafted(r)]
    assert len(kept) < len(rows)
    samples = data.featurize(kept, runs)
    assert all(abs(sum(s.target) - 1) < 1e-9 and s.feat.n_actions == len(s.target) for s in samples)
    assert all(s.ret == data.run_return(runs[(s.seed, 0)]) for s in samples)


def test_soft_ce_equals_hard_ce_on_one_hot(logged):
    rows, runs = logged
    samples = data.featurize([r for r in rows if data.drafted(r)][:8], runs)
    for s in samples:
        s.target = [1.0 if i == s.champion_idx else 0.0 for i in range(len(s.target))]
    net = bc.make_net(TINY)
    pi, _, _, logp = bc.losses(net, samples)
    from ppo.model import collate

    logits, _, _ = net(collate([s.feat for s in samples]))
    hard = F.cross_entropy(logits, torch.tensor([s.champion_idx for s in samples]), reduction="none")
    assert torch.allclose(pi, hard, atol=1e-5)


def test_train_resume_and_student_drafter(logged, tmp_path):
    rows, runs = logged
    samples = data.featurize([r for r in rows if data.drafted(r)], runs)
    best = bc.train(samples, samples[:5], tmp_path / "m", TINY, log=lambda m: None)
    assert json.loads((tmp_path / "m" / "done.json").read_text())["best_epoch"] in (0, 1)
    assert len((tmp_path / "m" / "metrics.jsonl").read_text().splitlines()) == 2
    more = bc.TrainConfig(**{**TINY.__dict__, "epochs": 3})
    (tmp_path / "m" / "done.json").unlink()
    lines = []
    bc.train(samples, samples[:5], tmp_path / "m", more, log=lines.append)
    assert any("resumed" in l and "epoch 2" in l for l in lines)

    student = drafters.StudentDrafter(str(best))
    assert student.policy.features == frozenset({"card_mods", "reward_upgrade"})
    row, rewards = play_run(135_000_051, RunConfig(arm="test", drafter="student", sims=20, boss_sims=40, checkpoint=str(best)))
    assert row["outcome"] != "error" and row["n_card_rewards"] > 0
    for r in rewards:
        assert r["chooser"] == ("champion" if r["forced"] else "student")
        assert 0 <= r["chosen"] < len(r["actions"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_losses_match_cpu_and_checkpoint_is_cpu(logged, tmp_path):
    rows, runs = logged
    samples = data.featurize([r for r in rows if data.drafted(r)], runs)
    net = bc.make_net(TINY)
    cpu = bc.losses(net, samples)
    gpu = bc.losses(net.to("cuda"), samples)
    for a, b in zip(cpu, gpu):
        assert torch.allclose(a, b.cpu(), atol=1e-4)
    best = bc.train(samples, samples[:5], tmp_path / "m", TINY, log=lambda m: None, device="cuda")
    sd = torch.load(best, map_location="cpu", weights_only=True)["state_dict"]
    assert {v.device.type for v in sd.values()} == {"cpu"}
    drafters.StudentDrafter(str(best))

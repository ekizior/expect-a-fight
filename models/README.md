# Models

Six drafting policies, each a PyTorch checkpoint of spire-mentor's run-policy network: a 3-layer
transformer (width 192, 4 heads) over about 94 tokens describing the run, with a policy head that scores
each offered card (and skip) and a value head. Features: `card_mods,reward_upgrade`, the same as the
champion's. Each file holds the weights and the architecture settings only, with no optimizer state.

| File | Training | Win rate (95% CI) | Δ vs champion (pp) |
|---|---|---|---|
| `bc.pt` | Behavioral cloning on the champion's 19,865 picks from 1,000 runs (DAgger iteration 0) | 25.2% (23.4–27.2) | +0.2 ± 1.9 |
| `dagger.pt` | DAgger iteration 4: 98,106 champion-labeled picks; 85.8% held-out agreement | 24.5% (22.7–26.4) | −0.5 ± 1.9 |
| `ppo.pt` | PPO with critic and GAE, 40 iterations × 512 runs from `dagger.pt` (`configs/rl/ppo_1.json`) | 24.8% (22.9–26.7) | −0.2 ± 2.0 |
| `grpo.pt` | GRPO, 64 seeds × 8 runs per iteration (`configs/rl/grpo_1.json`) | 24.6% (22.8–26.6) | −0.3 ± 2.0 |
| `drgrpo.pt` | Dr. GRPO with Dynamic Sampling (`configs/rl/drgrpo_1.json`) | 24.5% (22.7–26.4) | −0.5 ± 2.0 |
| `clip_higher.pt` | Dr. GRPO with Clip-Higher, ε = 0.2 / 0.28 (`configs/rl/clip_higher_1.json`) | 26.1% (24.2–28.0) | +1.1 ± 2.0 |

Evaluated greedily on the 2,000-seed panel (`configs/eval/student.json`), Ironclad, Ascension 10,
1,000 MCTS simulations per combat decision (4,000 in boss fights), spire-mentor `368d4e9`. The champion
wins 25.0% on the same seeds. No difference from the champion is significant: McNemar *p* ≥ 0.33. The RL
checkpoints are the first of each method's three training runs. Retrain the other two from
`configs/rl/` (the per-seed results of all 12 runs are in [`results/runs/`](../results/README.md)).

The drafter only decides card rewards that allow a skip. Every other decision comes from spire-mentor's
champion, so these checkpoints are not standalone agents.

```bash
uv run python scripts/evaluate.py configs/eval/student.json --arm dagger --name eval --checkpoint models/dagger.pt
```

`dagger.pt` is the initialization for every RL config, and the policy whose picks the fork study
(`configs/forks/`) measures.

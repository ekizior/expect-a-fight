# Results

Every number in the paper comes from the records here.

## `runs/`: per-seed records

The same layout that `scripts/` writes to `runs/`, so every analysis script takes either one with
`--results`.

| Directory | Contents |
|---|---|
| `runs/<arm>/eval/runs.jsonl` | One line per seed on the 2,000-seed evaluation panel (seeds 300,000,000–300,001,999): won, floor and act reached, HP, deck size, run time. Arms: `champion`, `random`, `skip`, `bc`, `dagger`, and the 12 RL runs `ppo`, `ppo-s2`, `ppo-s3`, `grpo`, `grpo-s2`, `grpo-s3`, `drgrpo`, `rloo`, `drgrpo-s3`, `drgrpo-ch`, `drgrpo-ch-s2`, `drgrpo-ch-s3` |
| `runs/{champion,rloo}/fresh/runs.jsonl` | The fresh-seed check of the best single RL run (seeds 310,000,000–310,001,999) |
| `runs/fork-values/main/` | The fork study: the DAgger student's 50 runs (`runs.jsonl`, `card_rewards.jsonl` with the policy's probabilities at each pick), the 585 forked states (`fork_states.jsonl`) and every playout (`forks.jsonl`, 8 per option) |

The arm names match the configs: `configs/rl/ppo_2.json` trains arm `ppo-s2`, and so on. `rloo` is Dr.
GRPO's second training run (see the main README).

```bash
uv run python analysis/summarize.py --results results/runs                  # -> runs/analysis/eval_panel.csv
uv run python analysis/replicates.py --results results/runs                 # run-level tests and the training-seed spread
uv run python analysis/eval_report.py --results results/runs --arms champion,bc,dagger,random,skip
uv run python analysis/eval_report.py --results results/runs --name fresh --arms champion,rloo
uv run python analysis/fork_values.py results/runs/fork-values/main --metric return
```

The first two reproduce `data/eval/` exactly. `fork_values.py` reproduces `data/fork_values/` up to
floating-point rounding in the last digit.

## `data/`: the data behind the figures

| Directory | Contents | Written by |
|---|---|---|
| `data/eval/` | `eval_panel.csv` (every arm and method: win rate, Wilson interval, mean floor, paired Δ and McNemar *p*, and *t*-intervals over runs); `replicates_runs.csv`, `replicates_methods.csv` (Δ vs champion and vs DAgger per run and per method) | `summarize.py`, `replicates.py` |
| `data/dagger/` | Per-iteration validation loss, KL and agreement, per-epoch curves, and the win rate of each iteration's rollouts | `summarize.py --dagger-run` |
| `data/rl/` | `<arm>_iterations.csv`: per-iteration win rate, return, agreement with the champion, KL, clip fraction, entropy, critic explained variance. `<arm>_exploration.csv`: how many sampled picks per run differ from the policy's top choice, at close and confident picks | `learning_curves.py`, `exploration.py` |
| `data/seed_groups/` | The same-seed group study: share of the return's variance explained by the seed (`fork_variance.csv`) and how long two runs on one seed keep seeing the same card offers (`fork_alignment.csv`) | `seed_groups.py` |
| `data/fork_values/` | Per-state ANOVA (`fork_states_stats.jsonl`) and summaries with bootstrap intervals and the VinePPO cost model (`fork_summary_*.json`), on the return and the win metric | `fork_values.py` |

The training-run logs behind `data/dagger/`, `data/rl/` and `data/seed_groups/` log the full run state
at every pick and are too large to include. Retraining with `configs/` regenerates them.

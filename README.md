# Expect a Fight

![Who makes each decision in a run, and the training pipeline](docs/figures/system.png)

**Learning to draft in Slay the Spire 2.** A card-drafting policy for *Slay the Spire 2* at Ascension 10,
trained with imitation learning, PPO and critic-free policy gradients from language-model RL, and
measured against the strongest open-source agent's own picks on the
[spire-mentor](https://github.com/tfriedel/spire-mentor) simulator.

Erik Kizior (Stanford University, AA228/CS238: Decision Making under Uncertainty)

📄 [Paper](docs/paper.pdf) · 🧠 [Models](models/README.md) · 📊 [Results](results/README.md)

| Drafter | Win rate at Ascension 10 |
|---|---|
| spire-mentor's PPO champion (its own picks) | 25.0% (23.2–26.9%) |
| Imitation of the champion (behavioral cloning) | 25.2% (23.4–27.2%) |
| Best RL method (Dr. GRPO, mean of 3 runs) | 25.8% (22.0–29.7%) |
| Random picks | 1.8% |

Ironclad, 2,000 paired seeds that no training run used. Only the card picks differ between rows; the
champion makes every other decision and Monte Carlo tree search plays every fight.

**The result is negative, and that is the finding:** imitation matches the champion, and no RL method
detectably improves on it. Playing out every option at the picks the policy is unsure about shows why:
there, the options' win probabilities differ by a standard deviation of at most about 2.4 points, too
little to learn from.

## How it works

In Slay the Spire 2, the player adds one of a few offered cards to the deck after most fights, or skips.
Every pick changes every later fight in which that card is drawn, and whether it was right shows up only
when the run ends, often dozens of floors later. The only clear feedback is whether the run is won.

This project isolates that one decision. In each run, a learned drafter makes every card pick that can be
skipped (about 19 per run), spire-mentor's PPO champion makes everything else (the path through the map,
shops, rest sites, events and relics), and MCTS plays the fights. Drafting becomes an episodic MDP with a
single reward at the end, `0.5 · floors/46 + 0.5 · win`. That is the same structure as fine-tuning a
language model on a reward for the finished answer, which motivates borrowing its methods.

1. **Imitation.** Behavioral cloning on the champion's 19,865 picks from 1,000 runs, then four DAgger
   iterations: the student plays, the champion labels every card screen the student reaches, and a new
   student is trained on all data so far (98,106 picks). The final student agrees with the champion on
   85.8% of held-out picks and is the starting point for every RL method.
2. **Reinforcement learning.** PPO with a learned critic and GAE, and four critic-free variants:
   **GRPO**, **Dr. GRPO** and **RLOO**, plus DAPO's **Dynamic Sampling** and **Clip-Higher**. Here a
   "group" is 8 runs on the same game seed, so they share its map, fights and card offers, and differ
   only through the policy's sampled picks. The seed explains 47% of the return's variance, so the group
   mean is a baseline that doesn't have to be learned. PPO's critic explains only about 25%.
3. **Fork study.** The simulator is deterministic given the seed and the actions, so a run can be forked
   at any card screen. At 541 picks where the policy is unsure (top option below 95%), every option is
   played out 8 times with paired reseeds, about 19,000 playouts in all. A two-way ANOVA then estimates
   how much the options' true values differ.

Each RL method was trained three times with different seeds, and methods are compared with the
training run as the unit: deep-RL results vary so much with the training seed that a single run per
method can mislead.

## Results

| Drafter | Runs | Win rate (95% CI) | Mean floor | Δ win vs champion (pp) | *p* |
|---|---|---|---|---|---|
| Champion | 2,000 | 25.0 (23.2–26.9) | 39.8 | – | – |
| BC student | 2,000 | 25.2 (23.4–27.2) | 39.2 | +0.2 ± 1.9 | 0.84 |
| DAgger student | 2,000 | 24.5 (22.7–26.4) | 39.6 | −0.5 ± 1.9 | 0.64 |
| PPO | 3 × 2,000 | 25.4 (23.7–27.0) | 39.4 | +0.4 ± 1.6 | 0.43† |
| GRPO | 3 × 2,000 | 24.6 (23.0–26.3) | 39.3 | −0.4 ± 1.7 | 0.45† |
| Dr. GRPO | 3 × 2,000 | 25.8 (22.0–29.7) | 39.3 | +0.8 ± 3.9 | 0.45† |
| Dr. GRPO + Clip-Higher | 3 × 2,000 | 25.2 (23.0–27.4) | 39.3 | +0.2 ± 2.2 | 0.69† |
| Random | 2,000 | 1.8 (1.3–2.5) | 27.8 | −23.2 ± 1.9 | <10⁻¹⁰⁰ |
| Always skip | 2,000 | 0.1 (0.0–0.4) | 18.4 | −24.9 ± 1.9 | <10⁻¹⁰⁰ |

Single-run rows use Wilson intervals and a paired McNemar test against the champion. Three-run rows
(†) give the mean over training runs with *t*-intervals and a *t*-test over runs.

- **Drafting matters a lot:** with everything else unchanged, random picks cut the win rate from 25% to
  1.8%.
- **Imitation matches the champion:** BC and DAgger are within 2.4 pp of it with 95% confidence.
- **No RL method beats the champion or the others.** Method means range from −0.4 to +0.8 pp, every
  interval includes 0, and a permutation test across the four methods gives *p* = 0.58. The training seed
  alone moves the win rate by about 0.7 pp (standard deviation), as much as the gaps between methods.
- **The best single run didn't hold up.** One RLOO run scored +2.55 pp, but on 2,000 fresh seeds it
  shrank to +1.30 pp (*p* = 0.23).
- **Clip-Higher keeps the policy's entropy from collapsing**, as designed, but the win rate doesn't
  change.

<p>
  <img src="docs/figures/replicates.png" alt="Win-rate change against the champion for each of the 12 RL training runs and each method's mean" width="49%">
  <img src="docs/figures/fork_pvalues.png" alt="Per-state p-values for a difference between options at 541 close calls" width="49%">
</p>

Left: each RL training run (blue) and each method's mean (black) against the champion. Right: at the 541
forked close calls, the *p*-values for "the options differ" are spread evenly. Real differences would pile
them up near 0. 4.4% of states pass at *p* < 0.05, where 5% would by chance alone.

**Why RL can't improve on imitation.** A 1 pp gain in win rate raises the mean return by only 0.005,
while one training iteration's 512 runs estimate it with a standard error of about 0.012. The fork study
bounds how much the uncertain picks matter at all. Card picks are also coupled to the rest of the run:
the champion learned all its decisions jointly, so its picks fit its own play, and a drafter trained with
everything else fixed can only find picks that this play can use. With the rest of the run fixed, better
card picks alone did not raise the win rate.

Planned VinePPO (Monte Carlo advantages from forks) was not trained. A cost model from the fork study
showed its advantages would carry about 1/70 as much information per CPU-second as PPO's, which failed a
go/no-go rule set before the study ([paper](docs/paper.pdf), Appendix C).

## Setup

You need [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs/)): the
first `uv sync` compiles spire-mentor's Rust engine into a Python extension. Python 3.13 or newer.

```bash
git clone --recurse-submodules https://github.com/ekizior/expect-a-fight.git
cd expect-a-fight
uv sync                      # builds the engine; takes a few minutes the first time
uv run pytest tests -q
```

The engine is spire-mentor's game-free tier: no game files are needed or included.

## Play

`scripts/evaluate.py` plays complete runs with a given drafter and logs every run and every card pick to
`runs/<arm>/<name>/`. A quick check at a tiny search budget (a few seconds):

```bash
uv run python scripts/evaluate.py configs/smoke/evaluate.json --name smoke
```

The evaluation panel at full strength (1,000 MCTS simulations per combat decision, 4,000 in boss fights):

```bash
uv run python scripts/evaluate.py configs/eval/champion.json --name eval
uv run python scripts/evaluate.py configs/eval/student.json --arm dagger --name eval --checkpoint models/dagger.pt
uv run python analysis/eval_report.py --arms champion,dagger
```

A full-strength run takes about a minute per CPU, so the 2,000-seed panel takes about 1.5 hours on 32
CPUs (`--procs`, or `procs` in the config). The drafters are `champion`, `random`, `skip`, `student`
(greedy on a checkpoint) and `student-sample` (sampling, used in training). The published checkpoints are
in [`models/`](models/README.md).

## Reproduce the paper's results

The per-seed outcome of every evaluation run is in [`results/runs/`](results/README.md), so the tables and
tests can be recomputed without playing any games:

```bash
uv run python analysis/summarize.py --results results/runs       # results table: Wilson intervals, McNemar, t over runs
uv run python analysis/replicates.py --results results/runs      # per-run and per-method comparisons, permutation tests
uv run python analysis/eval_report.py --results results/runs --name fresh --arms champion,rloo   # the fresh-seed check
uv run python analysis/fork_values.py results/runs/fork-values/main --metric return    # fork study and VinePPO cost model
```

`replicates.py` runs exact permutation tests and takes a few minutes.

Replaying the games should give the same outcomes: the engine and search are deterministic given the
seed, spire-mentor's commit and the drafter. In a 10-seed check, an x86 cluster and an arm64 laptop
played identical runs.

## Train from scratch

Each step writes its outputs and a `config.json` with full provenance (commits, checkpoint hashes) to
`runs/`. Every step checkpoints and resumes. The times below are on 64 CPUs unless noted. All
experiments together took about 10,000 CPU-hours.

```bash
# 1. Imitation data: the champion's own picks on 1,000 seeds
uv run python scripts/evaluate.py configs/bc_data.json --name bc-data

# 2. Behavioral cloning (iteration 0) and four DAgger iterations of 1,000 student runs each (about a day)
uv run python scripts/dagger.py configs/dagger.json --name main
cp runs/dagger/main/iter_4/model/best.pt models/dagger.pt     # or use the published one

# 3. RL from the DAgger student: 40 iterations of 512 runs (8-12 hours per training run)
uv run python scripts/train_rl.py configs/rl/ppo_1.json --name main
uv run python scripts/evaluate.py configs/eval/student.json --arm ppo --name eval \
    --checkpoint runs/ppo/main/iter_040/policy.pt

# 4. Fork study at the DAgger student's close calls (about 5.5 hours)
uv run python scripts/forks.py configs/forks/fork_values.json --name main
uv run python analysis/fork_values.py runs/fork-values/main --metric win
```

`configs/rl/` has all 12 training runs: `ppo_{1,2,3}`, `grpo_{1,2,3}`, `drgrpo_{1,3}`, `rloo` and
`clip_higher_{1,2,3}`. Each method's three runs differ in their game and minibatch seeds. `rloo` is Dr.
GRPO's second run: with the running advantage normalization, RLOO's advantage is a constant multiple of
Dr. GRPO's, so the two make the same update (paper, Section 4). `configs/forks/seed_groups.json` is the
same-seed group study behind the critic-free design. `configs/smoke/` has tiny versions of each step for
a laptop.

## Repository layout

```
drafter/                the Python package
  harness.py            routes skippable card rewards to the drafter and every other decision to the
                        champion; batched, resumable runs with provenance
  drafters.py           champion, random, skip and student drafters
  data.py, bc.py        imitation data from run logs; BC/DAgger training (soft targets and a value head)
  ppo.py                PPO and the critic-free advantages (GRPO, Dr. GRPO, RLOO), Dynamic Sampling,
                        same-seed groups, the RL training loop
  clip_higher.py        PPO update with asymmetric clipping (DAPO's Clip-Higher)
  forks.py              forking a run at a card screen and paired playouts of every option
scripts/                evaluate.py, dagger.py, train_rl.py, forks.py
configs/                one JSON file per run: eval/, rl/, forks/, smoke/, bc_data.json, dagger.json
analysis/               summarize.py (results table), replicates.py (run-level comparisons),
                        eval_report.py (paired report), fork_values.py (ANOVA, VinePPO cost model),
                        seed_groups.py, exploration.py, learning_curves.py
models/                 the published checkpoints, with a model card
results/                per-seed evaluation records and the data behind every figure
docs/                   the paper and figures
tests/                  unit tests (pytest)
spire-mentor/           the simulator, champion and MCTS (git submodule, not modified)
```

## What comes from spire-mentor

[spire-mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel provides the deterministic,
seeded game engine, the MCTS combat player, the Python interface that steps through a run, the champion
(`ppo_fullrun_ironclad_cont300_it1150`), the run-policy network architecture and the PPO update code.
This project adds the drafting-only setup, imitation, the critic-free methods and Clip-Higher, the
same-seed groups, the paired, replicated evaluation and the fork study. Everything runs on spire-mentor
commit `368d4e9`, pinned by the submodule.

## Citation

```bibtex
@misc{kizior2026expectafight,
  title  = {Expect a Fight: Learning to Draft in {Slay the Spire 2} with Imitation, {PPO} and Critic-Free Policy Gradients},
  author = {Kizior, Erik},
  year   = {2026},
  note   = {Stanford AA228/CS238 project}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License and acknowledgements

Expect a Fight's code is released under the [MIT License](LICENSE). It builds on
[spire-mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel, also MIT-licensed and
included as a git submodule (not modified). `drafter/clip_higher.py` adapts spire-mentor's PPO update
under its MIT license; see [`NOTICE`](NOTICE). *Slay the Spire 2* is by Mega Crit; this project is not
affiliated with it. Built for Stanford's AA228/CS238: Decision Making under Uncertainty. I used Claude
Code while developing the code. I chose the scope and every experiment, ran the experiments and checked
the results.

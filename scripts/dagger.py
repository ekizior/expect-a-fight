import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import torch

import drafter
from drafter import data
from drafter.bc import TrainConfig, train
from drafter.harness import REPO, RunConfig, provenance, run_batch


def log(m: str) -> None:
    print(m, flush=True)


def split(samples: list[data.Sample], val_mod: int) -> tuple[list, list]:
    return [s for s in samples if not data.is_val(s.seed, val_mod)], [s for s in samples if data.is_val(s.seed, val_mod)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--name", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--iterations", type=int)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.iterations is not None:
        cfg["iterations"] = args.iterations
    out = REPO / "runs" / cfg["arm"] / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())["config"]
        if {k: v for k, v in old.items() if k != "iterations"} != {k: v for k, v in cfg.items() if k != "iterations"}:
            raise SystemExit(f"config differs from the one in {cfg_path}")
    rcfg = RunConfig(arm=f"{cfg['arm']}-rollout", drafter="student", **cfg["harness"], procs=args.procs)
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({"config": cfg, **provenance(rcfg)}, indent=2) + "\n")
    tcfg = TrainConfig(**cfg["train"])
    torch.set_num_threads(args.procs)

    rows, runs = data.load_run_dir(REPO / cfg["bc_data"])
    log(f"[data] {cfg['bc_data']}: {len(rows)} drafted card rewards from {len(runs)} runs")
    check = random.Random(0).sample(rows, min(cfg["check_rows"], len(rows)))
    worst = data.check_featurization(check, rcfg.character)
    log(f"[check] champion distribution recomputed on {len(check)} logged rows: max abs diff {worst:.3g}")
    if worst > 1e-6:
        raise SystemExit("featurization check failed: logged observations do not reproduce the champion's distribution")
    samples = data.featurize(rows, runs)
    del rows, check

    ckpt = train(*split(samples, cfg["val_mod"]), out / "iter_0" / "model", tcfg, log)
    for it in range(1, cfg["iterations"] + 1):
        start = cfg["rollout_seed_start"] + (it - 1) * cfg["rollout_seed_stride"]
        rdir = out / f"iter_{it}" / "rollout"
        rc = RunConfig(**{**asdict(rcfg), "checkpoint": str(ckpt), "seed_start": start, "n_seeds": cfg["rollout_seeds"], "seeds": []})
        log(f"[iter {it}] rollout: student {ckpt.relative_to(out)} on seeds {start}..{start + cfg['rollout_seeds'] - 1}")
        run_batch(rc, rdir, resume=True, log=log)
        r_rows, r_runs = data.load_run_dir(rdir)
        new = data.featurize(r_rows, r_runs)
        agree = sum(r["chosen"] == r["champion_idx"] for r in r_rows) / max(1, len(r_rows))
        del r_rows
        won = sum(r["won"] for r in r_runs.values())
        log(f"[iter {it}] rollout: {len(r_runs)} runs, won {won} ({won / max(1, len(r_runs)):.1%}), {len(new)} new labelled decisions, student agrees with champion on {agree:.1%}")
        samples += new
        ckpt = train(*split(samples, cfg["val_mod"]), out / f"iter_{it}" / "model", tcfg, log)
    log(f"[done] final student: {ckpt}")


if __name__ == "__main__":
    main()

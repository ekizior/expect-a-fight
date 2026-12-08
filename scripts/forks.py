import argparse
import json
from pathlib import Path

import drafter
from drafter.forks import ForkConfig, run_forks
from drafter.harness import REPO, RunConfig, run_batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-seeds", type=int)
    ap.add_argument("--procs", type=int)
    ap.add_argument("--checkpoint")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    raw = json.loads(Path(args.config).read_text())
    run = raw["run"] | {k: v for k, v in (("n_seeds", args.n_seeds), ("procs", args.procs), ("checkpoint", args.checkpoint)) if v is not None}
    cfg, fc = RunConfig(**run), ForkConfig(**raw["fork"])
    out = REPO / "runs" / cfg.arm / args.name
    log = lambda m: print(m, flush=True)
    rows = run_batch(cfg, out, resume=args.resume, log=log)
    bad = [r for r in rows if r["outcome"] in ("error", "timeout")]
    if bad:
        raise SystemExit(f"{len(bad)} main runs failed; fix and resume before forking")
    errors = run_forks(cfg, fc, out, log=log)
    print(f"done: forks errors {errors} -> {out}")


if __name__ == "__main__":
    main()

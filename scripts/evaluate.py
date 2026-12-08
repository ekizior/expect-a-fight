import argparse
import json
from pathlib import Path

import drafter
from drafter.harness import REPO, RunConfig, run_batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-seeds", type=int)
    ap.add_argument("--procs", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--checkpoint")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    raw = json.loads(Path(args.config).read_text())
    if args.n_seeds is not None:
        raw["n_seeds"] = args.n_seeds
    for k in ("procs", "arm", "checkpoint"):
        if getattr(args, k) is not None:
            raw[k] = getattr(args, k)
    cfg = RunConfig(**raw)
    out = REPO / "runs" / cfg.arm / args.name
    rows = run_batch(cfg, out, resume=args.resume, log=lambda m: print(m, flush=True))
    ok = [r for r in rows if r["outcome"] not in ("error", "timeout")]
    if ok:
        print(
            f"done: {len(ok)} runs, won {sum(r['won'] for r in ok)}, "
            f"mean floor {sum(r['total_floor'] for r in ok) / len(ok):.2f}, "
            f"mean wall {sum(r['wall_s'] for r in ok) / len(ok):.1f}s, "
            f"errors {len(rows) - len(ok)} -> {out}"
        )


if __name__ == "__main__":
    main()

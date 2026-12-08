import argparse
import json
import os
from pathlib import Path

import torch

import drafter
from drafter.harness import REPO, RunConfig, provenance
from drafter.ppo import train_loop


def log(m: str) -> None:
    print(m, flush=True)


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
    if cfg["device"].startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"config asks for {cfg['device']} but torch.cuda.is_available() is False")
    torch.set_num_threads(cfg.get("threads", 4))
    out = REPO / "runs" / cfg["arm"] / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())["config"]
        if {k: v for k, v in old.items() if k != "iterations"} != {k: v for k, v in cfg.items() if k != "iterations"}:
            raise SystemExit(f"config differs from the one in {cfg_path}")
    else:
        rc = RunConfig(arm=cfg["arm"], drafter="student-sample", checkpoint=str(REPO / cfg["init"]), **cfg["harness"])
        cfg_path.write_text(json.dumps({"config": cfg, **provenance(rc)}, indent=2) + "\n")
    log(f"[setup] {cfg.get('experiment', '')} {args.config} -> {out.relative_to(REPO)}, procs {args.procs}, device {cfg['device']}")
    train_loop(cfg, out, args.procs, log)


if __name__ == "__main__":
    main()

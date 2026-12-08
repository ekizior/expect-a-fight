import argparse
import json
import math
from pathlib import Path

import drafter
from drafter.harness import REPO
from ppo.forced_pick import _mcnemar

Z = 1.959964


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else math.nan
    return m, Z * sd / math.sqrt(n)


def load(results: Path, arm: str, name: str) -> tuple[Path, dict[int, dict], list[dict]]:
    d = results / arm / name
    if not (d / "runs.jsonl").exists():
        raise SystemExit(f"missing {d}/runs.jsonl")
    runs = {}
    for line in (d / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        runs[r["seed"]] = r
    crs = []
    if (d / "card_rewards.jsonl").exists():
        with open(d / "card_rewards.jsonl") as f:
            for l in f:
                if l.strip():
                    c = json.loads(l)
                    crs.append({k: c.get(k) for k in ("chosen", "champion_idx", "forced")})
    return d, runs, crs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="eval")
    ap.add_argument("--arms", default="champion,bc,dagger,random,skip")
    ap.add_argument("--base", default="champion")
    ap.add_argument("--results", default=str(REPO / "runs"))
    args = ap.parse_args()
    arms = args.arms.split(",")
    data = {a: load(Path(args.results), a, args.name) for a in arms}

    shas = {a: json.loads((d / "config.json").read_text())["spire_mentor"]["sha"][:8] for a, (d, _, _) in data.items() if (d / "config.json").exists()}
    print(f"runs: {', '.join(f'{a}={d.name}' for a, (d, _, _) in data.items())}")
    print(f"spire-mentor: {shas}" + ("" if len(set(shas.values())) == 1 else "  <-- DIFFERENT COMMITS"))
    print()
    print(f"{'arm':9s} {'n':>5s} {'err':>4s} {'win rate [95% CI]':>24s} {'mean floor ± CI':>16s} {'act3':>6s} {'2nd boss':>8s} {'agree':>6s} {'forced':>6s} {'s/run':>6s}")
    for a, (_, runs, crs) in data.items():
        ok = [r for r in runs.values() if r["outcome"] not in ("error", "timeout")]
        n, k = len(ok), sum(r["won"] for r in ok)
        lo, hi = wilson(k, n)
        fm, fh = mean_ci([r["total_floor"] for r in ok])
        act3 = sum(r["act_index"] >= 3 for r in ok) / n
        sb = sum(bool(r["reached_second_boss"]) for r in ok) / n
        drafted = [c for c in crs if not c.get("forced")]
        agree = sum(c["chosen"] == c["champion_idx"] for c in drafted) / len(drafted) if drafted else float("nan")
        n_forced = len(crs) - len(drafted)
        wall = sum(r["wall_s"] for r in ok) / n
        print(f"{a:9s} {n:5d} {len(runs) - n:4d} {k / n:7.1%} [{lo:5.1%}, {hi:5.1%}]   {fm:6.2f} ± {fh:4.2f}  {act3:6.1%} {sb:8.1%} {agree:6.1%} {n_forced:6d} {wall:6.1f}")

    errs = [(a, r["seed"], r.get("error") or r["outcome"]) for a, (_, runs, _) in data.items() for r in runs.values() if r["outcome"] in ("error", "timeout")]
    for a, s, e in errs[:20]:
        print(f"  {a} seed {s}: {e[:160]}")

    if args.base in data:
        base = data[args.base][1]
        print(f"\npaired vs {args.base} (seeds both arms completed):")
        print(f"{'arm':9s} {'n':>5s} {'Δ win pp':>9s} {'only base':>9s} {'only arm':>8s} {'McNemar p':>10s} {'Δ win 95% CI (pp)':>18s} {'Δ floor ± CI':>14s}")
        for a, (_, runs, _) in data.items():
            if a == args.base:
                continue
            shared = sorted(s for s in set(base) & set(runs) if all(x[s]["outcome"] not in ("error", "timeout") for x in (base, runs)))
            b = sum(base[s]["won"] and not runs[s]["won"] for s in shared)
            c = sum(runs[s]["won"] and not base[s]["won"] for s in shared)
            dm, dh = mean_ci([runs[s]["total_floor"] - base[s]["total_floor"] for s in shared])
            wm, wh = mean_ci([float(runs[s]["won"]) - float(base[s]["won"]) for s in shared])
            ci = f"[{100 * (wm - wh):+.2f}, {100 * (wm + wh):+.2f}]"
            print(f"{a:9s} {len(shared):5d} {100 * (c - b) / len(shared):+9.2f} {b:9d} {c:8d} {_mcnemar(b, c):10.4g} {ci:>18s} {dm:+7.2f} ± {dh:4.2f}")

if __name__ == "__main__":
    main()

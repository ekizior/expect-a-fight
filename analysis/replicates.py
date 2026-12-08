import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import drafter
from drafter.harness import REPO
from eval_report import mean_ci
from ppo.forced_pick import _mcnemar

T2 = 4.302653
DEFAULT_METHODS = "PPO=ppo,ppo-s2,ppo-s3;GRPO=grpo,grpo-s2,grpo-s3;Dr. GRPO=drgrpo,rloo,drgrpo-s3;Dr. GRPO + Clip-Higher=drgrpo-ch,drgrpo-ch-s2,drgrpo-ch-s3"


def load_runs(results: Path, arm: str, name: str) -> dict[int, dict]:
    path = results / arm / name / "runs.jsonl"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    runs = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["outcome"] not in ("error", "timeout"):
                runs[r["seed"]] = r
    return runs


def paired(base: dict[int, dict], arm: dict[int, dict]) -> dict:
    shared = sorted(set(base) & set(arm))
    d = [float(arm[s]["won"]) - float(base[s]["won"]) for s in shared]
    b = sum(x < 0 for x in d)
    c = sum(x > 0 for x in d)
    m, h = mean_ci(d)
    var = sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)
    return {"n": len(shared), "delta": m, "half": h, "var": var, "p": _mcnemar(b, c)}


def sd(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def perm_diff(a: list[float], b: list[float]) -> float:
    pool, k = a + b, len(a)
    obs = abs(sum(a) / k - sum(b) / len(b))
    hits = total = 0
    for idx in itertools.combinations(range(len(pool)), k):
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        hits += abs(sum(x) / k - sum(y) / len(y)) >= obs - 1e-12
    return hits / total


def f_stat(groups: list[list[float]]) -> float:
    allx = [x for g in groups for x in g]
    gm = sum(allx) / len(allx)
    ssb = sum(len(g) * (sum(g) / len(g) - gm) ** 2 for g in groups)
    ssw = sum((x - sum(g) / len(g)) ** 2 for g in groups for x in g)
    dfb, dfw = len(groups) - 1, len(allx) - len(groups)
    return (ssb / dfb) / (ssw / dfw) if ssw > 0 else math.inf


def perm_anova(groups: list[list[float]]) -> tuple[float, float]:
    sizes = [len(g) for g in groups]
    pool = [x for g in groups for x in g]
    obs = f_stat(groups)
    hits = total = 0
    seen = set()
    for perm in itertools.permutations(range(len(pool))):
        parts, i = [], 0
        for s in sizes:
            parts.append(tuple(sorted(perm[i:i + s])))
            i += s
        key = tuple(parts)
        if key in seen:
            continue
        seen.add(key)
        total += 1
        hits += f_stat([[pool[j] for j in p] for p in parts]) >= obs - 1e-12
    return obs, hits / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="eval")
    ap.add_argument("--methods", default=DEFAULT_METHODS)
    ap.add_argument("--bases", default="champion,dagger")
    ap.add_argument("--results", default=str(REPO / "runs"))
    ap.add_argument("--out")
    args = ap.parse_args()
    results = Path(args.results)
    methods = {m.split("=")[0]: m.split("=")[1].split(",") for m in args.methods.split(";")}
    bases = args.bases.split(",")
    arms = [a for v in methods.values() for a in v]
    data = {a: load_runs(results, a, args.name) for a in bases + arms}

    print(f"{'base':9s} {'n':>5s} {'win rate':>9s}")
    for b in bases:
        r = data[b]
        print(f"{b:9s} {len(r):5d} {sum(x['won'] for x in r.values()) / len(r):9.2%}")

    rows = []
    print(f"\nper run (paired on shared seeds; Δ in pp, 95% CI, McNemar p)")
    print(f"{'method':9s} {'arm':10s} {'n':>5s} {'win':>7s} " + " ".join(f"{'Δ vs ' + b:>28s}" for b in bases))
    for m, runs in methods.items():
        for a in runs:
            r = data[a]
            win = sum(x["won"] for x in r.values()) / len(r)
            row = {"method": m, "arm": a, "n": len(r), "win": win}
            cells = []
            for b in bases:
                p = paired(data[b], r)
                row[f"delta_{b}"], row[f"half_{b}"], row[f"p_{b}"] = p["delta"], p["half"], p["p"]
                cells.append(f"{100 * p['delta']:+6.2f} [{100 * (p['delta'] - p['half']):+6.2f}, {100 * (p['delta'] + p['half']):+6.2f}] p={p['p']:.3f}")
            rows.append(row)
            print(f"{m:9s} {a:10s} {len(r):5d} {win:7.2%} " + " ".join(f"{c:>28s}" for c in cells))

    print(f"\nper method (training run as the unit; CI = mean ± t(2 df) · sd / √3)")
    mrows = []
    for b in bases:
        print(f"Δ win vs {b} (pp): {'method':9s} {'mean':>7s} {'95% CI':>18s} {'min':>7s} {'max':>7s} {'sd':>6s}")
        for m in methods:
            xs = [100 * r[f"delta_{b}"] for r in rows if r["method"] == m]
            mu, s = sum(xs) / len(xs), sd(xs)
            h = T2 * s / math.sqrt(len(xs)) if len(xs) == 3 else math.nan
            mrows.append({"method": m, "base": b, "mean": mu, "lo": mu - h, "hi": mu + h, "min": min(xs), "max": max(xs), "sd": s})
            print(f"{'':19s}{m:9s} {mu:+7.2f} [{mu - h:+7.2f}, {mu + h:+7.2f}] {min(xs):+7.2f} {max(xs):+7.2f} {s:6.2f}")

    within, evals = [], []
    for m, runs in methods.items():
        w = [data_win(data[a]) for a in runs]
        mu = sum(w) / len(w)
        within += [(x - mu) ** 2 for x in w]
        for a, c in itertools.combinations(runs, 2):
            evals.append(paired(data[a], data[c])["var"])
    dfw = len(within) - len(methods)
    var_w = sum(within) / dfw
    var_e = sum(evals) / len(evals) / 2
    sd_train = math.sqrt(max(0.0, var_w - var_e))
    print(f"\ntraining-seed spread: pooled within-method sd of win rate {100 * math.sqrt(var_w):.2f} pp ({dfw} df); "
          f"evaluation-noise part {100 * math.sqrt(var_e):.2f} pp; training-seed sd ≈ {100 * sd_train:.2f} pp")
    print("within-method pairs (same panel, paired Δ pp, McNemar p):")
    for m, runs in methods.items():
        for a, c in itertools.combinations(runs, 2):
            p = paired(data[a], data[c])
            print(f"  {m:9s} {c:10s} − {a:10s} {100 * p['delta']:+6.2f} [{100 * (p['delta'] - p['half']):+6.2f}, {100 * (p['delta'] + p['half']):+6.2f}] p={p['p']:.3f}")

    print(f"\nbetween methods (exact permutation over training runs; Δ vs {bases[0]})")
    groups = {m: [100 * r[f"delta_{bases[0]}"] for r in rows if r["method"] == m] for m in methods}
    for a, c in itertools.combinations(methods, 2):
        diff = sum(groups[c]) / len(groups[c]) - sum(groups[a]) / len(groups[a])
        print(f"  {c} − {a}: {diff:+.2f} pp, permutation p = {perm_diff(groups[a], groups[c]):.3f}")
    fobs, fp = perm_anova(list(groups.values()))
    print(f"  all methods: F = {fobs:.2f}, permutation p = {fp:.3f}")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "replicates_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(out / "replicates_methods.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mrows[0]))
            w.writeheader()
            w.writerows(mrows)
        print(f"\nwrote {out}/replicates_runs.csv, replicates_methods.csv")


def data_win(r: dict[int, dict]) -> float:
    return sum(x["won"] for x in r.values()) / len(r)


if __name__ == "__main__":
    main()

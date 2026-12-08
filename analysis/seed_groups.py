import argparse
import json
import math
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from summarize import write

BAD = ("error", "timeout")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def ret(r: dict) -> float:
    return 0.5 * r["total_floor"] / 46 + 0.5 * float(r["won"])


def var(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def ratios(groups: list[list[float]]) -> dict:
    allx = [x for g in groups for x in g]
    m = sum(allx) / len(allx)
    tot = sum((x - m) ** 2 for x in allx) / (len(allx) - 1)
    loo = [x - (sum(g) - x) / (len(g) - 1) for g in groups for x in g]
    grp = [x - sum(g) / len(g) for g in groups for x in g]
    within = sum(var(g) for g in groups) / len(groups)
    if tot == 0:
        return {"total_var": 0.0, "within_var": within, "within_over_total": math.nan, "rloo_resid_over_total": math.nan, "group_mean_resid_over_total": math.nan}
    return {"total_var": tot, "within_var": within, "within_over_total": within / tot,
            "rloo_resid_over_total": sum(v * v for v in loo) / len(loo) / tot,
            "group_mean_resid_over_total": sum(v * v for v in grp) / len(grp) / tot}


def bootstrap(groups: list[list[float]], key: str, n: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    vals = sorted(v for v in (ratios([groups[rng.randrange(len(groups))] for _ in groups])[key] for _ in range(n)) if not math.isnan(v))
    if not vals:
        return math.nan, math.nan
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=str(root / "runs" / "analysis"))
    ap.add_argument("--horizon", type=int, default=8)
    args = ap.parse_args()
    d = Path(args.run_dir)
    runs = {(r["seed"], r.get("member", 0)): r for r in jsonl(d / "runs.jsonl") if r["outcome"] not in BAD}
    by_seed = defaultdict(dict)
    for (s, m), r in runs.items():
        by_seed[s][m] = r
    g = max(len(v) for v in by_seed.values())
    full = {s: v for s, v in by_seed.items() if len(v) == g}
    print(f"{len(runs)} runs, {len(by_seed)} seeds, group size {g}, {len(full)} complete groups")

    rows = []
    for name, f in (("return", ret), ("win", lambda r: float(r["won"])), ("floor", lambda r: float(r["total_floor"]))):
        groups = [[f(v[m]) for m in sorted(v)] for v in full.values()]
        r = ratios(groups)
        row = {"metric": name, "groups": len(groups), "group_size": g, "mean": sum(map(sum, groups)) / (len(groups) * g), **r}
        for k in ("within_over_total", "rloo_resid_over_total"):
            row[f"{k}_lo"], row[f"{k}_hi"] = bootstrap(groups, k)
        rows.append(row)
        print(f"{name:7s} total var {r['total_var']:.4g}  within/total {r['within_over_total']:.3f} [{row['within_over_total_lo']:.3f}, {row['within_over_total_hi']:.3f}]"
              f"  RLOO residual/total {r['rloo_resid_over_total']:.3f} [{row['rloo_resid_over_total_lo']:.3f}, {row['rloo_resid_over_total_hi']:.3f}]")
    write(Path(args.out) / "fork_variance.csv", rows)

    crs = defaultdict(list)
    for c in jsonl(d / "card_rewards.jsonl"):
        if (c["seed"], c.get("member", 0)) in runs:
            crs[(c["seed"], c.get("member", 0))].append(c)
    for v in crs.values():
        v.sort(key=lambda c: c["reward_index"])
    same = defaultdict(lambda: [0, 0])
    same_floor = defaultdict(lambda: [0, 0])
    never, firsts, pairs, pre_mismatch = 0, [], 0, 0
    for s, v in full.items():
        for a, b in combinations(sorted(v), 2):
            x, y = crs[(s, a)], crs[(s, b)]
            pairs += 1
            k = next((i for i in range(min(len(x), len(y))) if x[i]["chosen"] != y[i]["chosen"]), None)
            if k is None:
                never += 1
                continue
            firsts.append(k)
            pre_mismatch += sum(x[i]["offered"] != y[i]["offered"] for i in range(k + 1))
            for j in range(1, args.horizon + 1):
                if k + j < len(x) and k + j < len(y):
                    same[j][0] += x[k + j]["offered"] == y[k + j]["offered"]
                    same[j][1] += 1
                    same_floor[j][0] += x[k + j]["floor"] == y[k + j]["floor"]
                    same_floor[j][1] += 1
    firsts.sort()
    print(f"pairs {pairs}: never diverge {never} ({never / pairs:.1%}); first different pick at reward index median {firsts[len(firsts) // 2] if firsts else 'n/a'}; "
          f"offers differing at or before the first different pick: {pre_mismatch} (expect 0)")
    align = [{"rewards_after_divergence": j, "pairs": same[j][1], "same_offer_pct": 100 * same[j][0] / same[j][1],
              "same_floor_pct": 100 * same_floor[j][0] / same_floor[j][1]} for j in sorted(same) if same[j][1]]
    for a in align:
        print(f"  +{a['rewards_after_divergence']}: identical offer {a['same_offer_pct']:.1f}%, same floor {a['same_floor_pct']:.1f}% ({a['pairs']} pairs)")
    if align:
        write(Path(args.out) / "fork_alignment.csv", align)
    summary = {"pairs": pairs, "never_diverge": never, "first_divergence_index": {"median": firsts[len(firsts) // 2] if firsts else None,
               "p25": firsts[len(firsts) // 4] if firsts else None, "p75": firsts[3 * len(firsts) // 4] if firsts else None},
               "offers_differing_before_divergence": pre_mismatch}
    (Path(args.out) / "fork_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

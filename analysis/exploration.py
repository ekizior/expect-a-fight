import argparse
import json
import math
import statistics
from pathlib import Path

from summarize import write

RULED_OUT = 0.05


def iteration_stats(path: Path) -> dict:
    n = off = off_conf = top95 = top99 = dis = ruled_out = 0
    ent = 0.0
    off_p, champ_p = [], []
    runs = set()
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("forced"):
                continue
            p = r["student_probs"]
            g = max(range(len(p)), key=p.__getitem__)
            n += 1
            runs.add((r["seed"], r.get("member", 0)))
            ent -= sum(x * math.log(x) for x in p if x > 0)
            top95 += p[g] > 0.95
            top99 += p[g] > 0.99
            if r["chosen"] != g:
                off += 1
                off_conf += p[g] > 0.95
                off_p.append(p[r["chosen"]])
            c = r["champion_idx"]
            if c != g:
                dis += 1
                champ_p.append(p[c])
                ruled_out += p[c] < RULED_OUT
    return {"picks": n, "runs": len(runs), "entropy": ent / n,
            "top_gt95_pct": 100 * top95 / n, "top_gt99_pct": 100 * top99 / n,
            "off_greedy_pct": 100 * off / n, "off_greedy_per_run": off / len(runs),
            "off_greedy_p_median": statistics.median(off_p) if off_p else math.nan,
            "off_greedy_at_top_gt95_pct": 100 * off_conf / max(1, off),
            "disagree_champion_pct": 100 * dis / n,
            "champion_p_median_when_disagree": statistics.median(champ_p) if champ_p else math.nan,
            "champion_ruled_out_pct": 100 * ruled_out / max(1, dis)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for d in map(Path, args.run_dirs):
        arm = d.parent.name
        rows = []
        for it in sorted(d.glob("iter_*")):
            f = it / "rollout" / "card_rewards.jsonl"
            if f.exists():
                rows.append({"iter": int(it.name.split("_")[1]), **iteration_stats(f)})
        write(Path(args.out) / f"{arm}_exploration.csv", rows)
        a, b = rows[0], rows[-1]
        print(f"{arm}: iter {a['iter']} -> {b['iter']}: " + ", ".join(
            f"{k} {a[k]:.3g} -> {b[k]:.3g}" for k in ("entropy", "off_greedy_per_run", "top_gt99_pct", "champion_ruled_out_pct")))


if __name__ == "__main__":
    main()

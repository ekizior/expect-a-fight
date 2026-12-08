import argparse
import csv
import json
from pathlib import Path

from summarize import wilson, write


def rolling(xs: list[float], k: int) -> list[float]:
    return [sum(xs[max(0, i - k + 1) : i + 1]) / len(xs[max(0, i - k + 1) : i + 1]) for i in range(len(xs))]


CLIP_SPLIT = ["clipfrac_low", "clipfrac_high", "clipfrac_low_active", "clipfrac_high_active"]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(root / "runs"))
    ap.add_argument("--out", default=str(root / "runs" / "analysis"))
    ap.add_argument("--arm", default="ppo")
    ap.add_argument("--run", default="main")
    ap.add_argument("--window", type=int, default=5)
    args = ap.parse_args()
    path = Path(args.results) / args.arm / args.run / "metrics.jsonl"
    m = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    wins = [100 * r["win_rate"] for r in m]
    rets = [r["mean_return"] for r in m]
    rows = []
    for r, w_ma, r_ma in zip(m, rolling(wins, args.window), rolling(rets, args.window)):
        lo, hi = wilson(round(r["win_rate"] * r["runs"]), r["runs"])
        rows.append({"iter": r["iter"], "runs": r["runs"], "win_pct": 100 * r["win_rate"], "win_lo": 100 * lo, "win_hi": 100 * hi,
                     "win_pct_ma": w_ma, "mean_return": r["mean_return"], "mean_return_ma": r_ma, "mean_floor": r["mean_floor"],
                     "agree_sampled_pct": 100 * r["agree_champion"], "agree_greedy_pct": 100 * r["student_greedy_agree_champion"],
                     "kl": r["update_kl"], "clipfrac": r["update_clipfrac"], "explained_variance": r["update_explained_variance"],
                     "entropy": r["update_ent"], "logprob_gap": r["logprob_gap"],
                     "rollout_minutes": r["rollout_seconds"] / 60, "update_minutes": r["update_seconds"] / 60,
                     **{k: r[f"update_{k}"] for k in CLIP_SPLIT if f"update_{k}" in r}})
    write(Path(args.out) / f"{args.arm}_iterations.csv", rows)


if __name__ == "__main__":
    main()

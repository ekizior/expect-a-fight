import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Z = 1.959964
BAD = ("error", "timeout")


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, Z * sd / math.sqrt(n)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0**n)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def runs(path: Path) -> dict[int, dict]:
    return {r["seed"]: r for r in jsonl(path / "runs.jsonl") if r["outcome"] not in BAD}


def outcome_row(rs: dict[int, dict]) -> dict:
    ok = list(rs.values())
    n, k = len(ok), sum(r["won"] for r in ok)
    lo, hi = wilson(k, n)
    fm, fh = mean_ci([r["total_floor"] for r in ok])
    return {"n": n, "won": k, "win_pct": 100 * k / n, "win_lo": 100 * lo, "win_hi": 100 * hi, "floor": fm, "floor_ci": fh,
            "second_boss_pct": 100 * sum(bool(r["reached_second_boss"]) for r in ok) / n}


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"wrote {path} ({len(rows)} rows)")


def dagger(res: Path, run: str, out: Path) -> None:
    d = res / "dagger" / run
    cfg = json.loads((d / "config.json").read_text())["config"]
    its, epochs, rolls = [], [], []
    for it in range(cfg["iterations"] + 1):
        m = d / f"iter_{it}" / "model"
        if (m / "done.json").exists():
            done, tc = json.loads((m / "done.json").read_text()), json.loads((m / "train_config.json").read_text())
            met = jsonl(m / "metrics.jsonl")
            its.append({"iter": it, "n_train": tc["n_train"], "n_val": tc["n_val"], "best_epoch": done["best_epoch"],
                        "val_ce": done["val"]["ce"], "val_kl": done["val"]["kl"], "val_agree_pct": 100 * done["val"]["agree"],
                        "val_v_mse": done["val"]["v_mse"], "train_hours": sum(r["seconds"] for r in met) / 3600})
            epochs += [{"iter": it, "epoch": r["epoch"], "train_agree_pct": 100 * r["train_agree"], "val_agree_pct": 100 * r["val_agree"],
                        "val_kl": r["val_kl"], "seconds": r["seconds"]} for r in met]
        r = d / f"iter_{it}" / "rollout"
        if (r / "runs.jsonl").exists():
            rs = runs(r)
            if len(jsonl(r / "runs.jsonl")) < cfg["rollout_seeds"]:
                print(f"skip {r}: rollout unfinished")
                continue
            row = {"iter": it, "policy_iter": it - 1, **outcome_row(rs)}
            if (r / "card_rewards.jsonl").exists():
                cr = [c for c in jsonl(r / "card_rewards.jsonl") if c["seed"] in rs and not c.get("forced")]
                row["agree_pct"] = 100 * sum(c["chosen"] == c["champion_idx"] for c in cr) / len(cr)
            rolls.append(row)
    write(out / "dagger_iterations.csv", its)
    write(out / "dagger_epochs.csv", epochs)
    if rolls:
        write(out / "dagger_rollouts.csv", rolls)


T2 = 4.302653
REPLICATES = "ppo3=ppo,ppo-s2,ppo-s3;grpo3=grpo,grpo-s2,grpo-s3;drgrpo3=drgrpo,rloo,drgrpo-s3;drgrpoch3=drgrpo-ch,drgrpo-ch-s2,drgrpo-ch-s3"


def t_ci(xs: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) / math.sqrt(n)
    t = m / se if se > 0 else math.inf
    return m, T2 * se, 1 - abs(t) / math.sqrt(2 + t * t)


def eval_panel(res: Path, name: str, arms: list[str], base: str, out: Path, replicates: dict[str, list[str]]) -> None:
    data = {}
    singles = list(dict.fromkeys([a for a in arms if a not in replicates] + [m for a in arms for m in replicates.get(a, [])]))
    for a in singles:
        if (res / a / name / "runs.jsonl").exists():
            data[a] = runs(res / a / name)
        else:
            print(f"skip arm {a}: no {res / a / name}/runs.jsonl")
    rows = {}
    for a, rs in data.items():
        row = {"arm": a, "runs": 1, **outcome_row(rs)}
        if a != base and base in data:
            b0 = data[base]
            sh = sorted(s for s in set(b0) & set(rs))
            only_b = sum(b0[s]["won"] and not rs[s]["won"] for s in sh)
            only_a = sum(rs[s]["won"] and not b0[s]["won"] for s in sh)
            wm, wh = mean_ci([float(rs[s]["won"]) - float(b0[s]["won"]) for s in sh])
            fm, fh = mean_ci([rs[s]["total_floor"] - b0[s]["total_floor"] for s in sh])
            row |= {"paired_n": len(sh), "dwin_pp": 100 * wm, "dwin_ci_pp": 100 * wh, "only_base": only_b, "only_arm": only_a,
                    "mcnemar_p": mcnemar(only_b, only_a), "dfloor": fm, "dfloor_ci": fh}
        rows[a] = row
    for m in arms:
        members = replicates.get(m)
        if not members or not all(a in rows and "dwin_pp" in rows[a] for a in members):
            continue
        rs = [rows[a] for a in members]
        wm, wh, _ = t_ci([r["win_pct"] for r in rs])
        dm, dh, tp = t_ci([r["dwin_pp"] for r in rs])
        rows[m] = {"arm": m, "runs": len(rs), "n": rs[0]["n"], "win_pct": wm, "win_lo": wm - wh, "win_hi": wm + wh,
                   "floor": sum(r["floor"] for r in rs) / len(rs), "dwin_pp": dm, "dwin_ci_pp": dh, "t_p": tp, "members": "+".join(members)}
    allrows = list(rows.values())
    keys = list(dict.fromkeys(k for r in allrows for k in r))
    write(out / f"{name}_panel.csv", [{k: r.get(k, "") for k in keys} for r in allrows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "analysis"))
    ap.add_argument("--dagger-run")
    ap.add_argument("--panel", default="eval")
    ap.add_argument("--arms", default="champion,bc,dagger,ppo3,grpo3,drgrpo3,drgrpoch3,random,skip")
    ap.add_argument("--replicates", default=REPLICATES)
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    if args.dagger_run:
        dagger(res, args.dagger_run, out)
    reps = {m.split("=")[0]: m.split("=")[1].split(",") for m in args.replicates.split(";") if m}
    eval_panel(res, args.panel, args.arms.split(","), "champion", out, reps)


if __name__ == "__main__":
    main()

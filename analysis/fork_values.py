import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import drafter
from drafter import data


def load(run_dir: Path, metric: str) -> tuple[list[dict], dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    states = data.read_jsonl(run_dir / "fork_states.jsonl")
    vals: dict[tuple, dict[tuple[int, int], float]] = defaultdict(dict)
    walls: dict[tuple, list[float]] = defaultdict(list)
    for r in data.read_jsonl(run_dir / "forks.jsonl"):
        if r.get("outcome") == "error":
            continue
        key = (r["seed"], r["decision_index"])
        vals[key][(r["option"], r["k"])] = float(r["won"]) if metric == "win" else r["return"]
        walls[key].append(r["wall_s"])
    Q, W, kept = {}, {}, []
    for s in states:
        key = (s["seed"], s["decision_index"])
        A = len(s["actions"])
        ks = sorted({k for _, k in vals.get(key, {})})
        if not ks or any((a, k) not in vals[key] for a in range(A) for k in ks):
            continue
        Q[key] = np.array([[vals[key][(a, k)] for k in ks] for a in range(A)])
        W[key] = np.array(walls[key])
        kept.append(s)
    return kept, Q, W


def state_stats(s: dict, R: np.ndarray) -> dict:
    A, K = R.shape
    pi = np.array(s["student_probs"])
    pi = pi / pi.sum()
    q = R.mean(1)
    u = R - q[:, None] - R.mean(0)[None, :] + R.mean()
    ms_opt = K * ((q - q.mean()) ** 2).sum() / (A - 1)
    ms_err = (u**2).sum() / ((A - 1) * (K - 1))
    within = R.var(1, ddof=1).mean()
    pair = np.mean([(R[a] - R[b]).var(ddof=1) for a in range(A) for b in range(a + 1, A)])
    v = pi @ q
    noise = ms_err / K * (1 - 2 * pi + (pi**2).sum())
    tau_pi = float(pi @ ((q - v) ** 2 - noise))
    ev, od = R[:, 0::2].mean(1), R[:, 1::2].mean(1)
    greedy = int(np.argmax(pi))
    regret = {}
    for name, ref in (("taken", s["chosen"]), ("champion", s["champion_idx"]), ("student_greedy", greedy)):
        regret[name] = 0.5 * ((od[np.argmax(ev)] - od[ref]) + (ev[np.argmax(od)] - ev[ref]))
    return {"A": A, "K": K, "tau2": (ms_opt - ms_err) / K, "ms_err": ms_err, "within": within, "pair": pair, "tau2_pi": tau_pi,
            "F": ms_opt / ms_err if ms_err > 0 else (0.0 if ms_opt == 0 else math.inf), "regret": regret, "pi": pi, "q": q, "top_p": float(pi.max()),
            "best_is_champion": int(np.argmax(q)) == s["champion_idx"], "best_is_taken": int(np.argmax(q)) == s["chosen"]}


def f_sf(F: float, d1: int, d2: int) -> float:
    if not math.isfinite(F):
        return 0.0
    x = d2 / (d2 + d1 * F)
    return betainc_reg(d2 / 2, d1 / 2, x)


def betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1 - betainc_reg(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        num = 1.0 if i == 0 else (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)) if i % 2 == 0 else -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1)))
        d = 1 + num * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + num / c if abs(c) > 1e-30 else 1e-30
        f *= c * d
        if abs(c * d - 1) < 1e-12:
            break
    return math.exp(lbeta) * (f - 1) / a


def boot(seeds: list[int], by_seed: dict[int, list[float]], n: int = 1000, rng=np.random.default_rng(0)) -> tuple[float, float, float]:
    vals = [x for s in seeds for x in by_seed[s]]
    if not vals:
        return math.nan, math.nan, math.nan
    reps = []
    for _ in range(n):
        pick = rng.choice(len(seeds), len(seeds))
        xs = [x for i in pick for x in by_seed[seeds[i]]]
        reps.append(np.mean(xs) if xs else np.nan)
    return float(np.mean(vals)), float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--metric", default="return", choices=["return", "win"])
    ap.add_argument("--ppo-adv-sd", type=float, default=0.198)
    ap.add_argument("--out")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    states, Q, W = load(run_dir, args.metric)
    runs = data.read_jsonl(run_dir / "runs.jsonl")
    rewards = [r for r in data.read_jsonl(run_dir / "card_rewards.jsonl") if data.drafted(r) and "student_probs" in r]
    unit = "pp" if args.metric == "win" else "return"
    scale = 100.0 if args.metric == "win" else 1.0
    rows = []
    for s in states:
        st = state_stats(s, Q[(s["seed"], s["decision_index"])])
        rows.append({"seed": s["seed"], "decision_index": s["decision_index"], "floor": s["floor"], "close": s["close"],
                     "playout_s": float(W[(s["seed"], s["decision_index"])].mean()),
                     "p_F": f_sf(st["F"], st["A"] - 1, (st["A"] - 1) * (st["K"] - 1))} | {k: v for k, v in st.items() if k not in ("pi", "q")}
                    | {"q": st["q"].tolist(), "pi": st["pi"].tolist()})
    seeds = sorted({r["seed"] for r in rows})
    print(f"{run_dir}: {len(runs)} main runs, {len(rewards)} drafted picks, {len(rows)} forked states with complete playouts, metric = {args.metric}")
    frac_close = np.mean([max(r["student_probs"]) < 0.95 for r in rewards]) if rewards else math.nan
    print(f"close calls (top p < 0.95): {frac_close:.1%} of drafted picks; mean playout {np.mean([r['playout_s'] for r in rows]):.1f} s; "
          f"mean main run {np.mean([r.get('wall_s', 0) for r in runs]):.1f} s")
    summary = {}
    for label, sel in (("close", [r for r in rows if r["close"]]), ("control", [r for r in rows if not r["close"]])):
        if not sel:
            continue
        by = lambda key: {s: [r[key] if not isinstance(key, tuple) else r[key[0]][key[1]] for r in sel if r["seed"] == s] for s in seeds}
        out = {}
        print(f"\n{label}: {len(sel)} states, mean options {np.mean([r['A'] for r in sel]):.2f}, K = {sel[0]['K']}")
        for name, key in (("τ² options (true variance across options)", "tau2"), ("τ²_π (advantage variance under π)", "tau2_pi"),
                          ("noise σ²_err (after removing shared future)", "ms_err"), ("within-option σ²", "within"),
                          ("paired-difference variance", "pair")):
            m, lo, hi = boot(seeds, by(key))
            out[key] = (m, lo, hi)
            print(f"  {name:46s} {m:.5f} [{lo:.5f}, {hi:.5f}]")
        rho = 1 - out["pair"][0] / (2 * out["within"][0]) if out["within"][0] > 0 else math.nan
        out["rho"] = rho
        print(f"  pairing ρ = 1 − pair/(2·within) = {rho:.3f}")
        print(f"  states with a significant option effect (F test, p < 0.05): {np.mean([r['p_F'] < 0.05 for r in sel]):.1%} (5% expected under no effect)")
        for ref in ("taken", "champion", "student_greedy"):
            m, lo, hi = boot(seeds, by(("regret", ref)))
            out[f"regret_{ref}"] = (m, lo, hi)
            print(f"  gain of fork-chosen pick over {ref:15s} {scale * m:+.3f} [{scale * lo:+.3f}, {scale * hi:+.3f}] {unit} (split-half)")
        print(f"  fork-best option = champion's pick {np.mean([r['best_is_champion'] for r in sel]):.1%}, = taken pick {np.mean([r['best_is_taken'] for r in sel]):.1%}")
        out["playout_s"] = float(np.mean([r["playout_s"] for r in sel]))
        out["A"] = float(np.mean([r["A"] for r in sel]))
        summary[label] = out

    if "close" in summary and args.metric == "return":
        c = summary["close"]
        picks_per_run = len(rewards) / max(1, len(runs))
        run_s = float(np.mean([r.get("wall_s", 0) for r in runs]))
        detected = c["tau2_pi"][0] > 0
        tau_close = c["tau2_pi"][0] if detected else 1e-9
        tau_ctrl = (max(summary["control"]["tau2_pi"][0], 0.0) if "control" in summary else 0.0) if detected else tau_close
        ppo_noise = args.ppo_adv_sd**2
        ppo_info = picks_per_run * (frac_close * tau_close + (1 - frac_close) * tau_ctrl) / ppo_noise / run_s
        print(f"\nVinePPO projection (return units; PPO per-pick advantage sd {args.ppo_adv_sd}, {picks_per_run:.1f} drafted picks per run, run {run_s:.0f} s):")
        if detected:
            print(f"  PPO: information per CPU-second ≈ {ppo_info:.2e} (signal τ²_π close {tau_close:.2e}, control {tau_ctrl:.2e})")
        else:
            print("  τ²_π ≤ 0 (no option effect detected): ratios below are the small-signal limit, equal signal at close and control picks")
        proj = {"signal_detected": detected, "ppo_info_per_s": ppo_info if detected else None}
        for K in (2, 4, 8):
            noise = c["ms_err"][0] * 2 / K + tau_close / K
            cost = 2 * K * c["playout_s"]
            info = frac_close * picks_per_run * tau_close / noise / (run_s + frac_close * picks_per_run * cost)
            proj[f"vine_K{K}_info_per_s"] = info if detected else None
            proj[f"vine_K{K}_ratio"] = info / ppo_info
            print(f"  VinePPO K={K}: per-pick noise ≈ {noise:.2e}, fork cost per close pick ≈ {cost:.0f} s, "
                  + (f"information per CPU-second ≈ {info:.2e} " if detected else "") + f"({info / ppo_info:.4f}× PPO)")
        summary["projection"] = proj

    if args.out:
        o = Path(args.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "fork_states_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (o / f"fork_summary_{args.metric}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nwrote {o}")


if __name__ == "__main__":
    main()

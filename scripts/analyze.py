#!/usr/bin/env python
"""Aggregate finished runs into tables and plots for the report.

  python scripts/analyze.py --runs runs/core runs/medium --out results/study3_split_hints/main

* mean and 95% bootstrap CI over seeds for every test metric, per (condition, budget)
* paired comparison on identical held-out test episodes (same hidden words and starters)
  for B - A and C - A, pooled over seeds
* plots: metric vs budget per condition, and validation learning curves
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from marl_wordgame.metrics import bootstrap_ci  # noqa: E402

METRICS = ["success", "free_ride_rel", "free_ride_abs", "min_q_share", "min_qscore_share", "shares_per_ep",
           "useful_share_frac", "dup_ask_rate", "cost_per_success", "log2C_guess", "timeout", "questions_per_ep"]


def load_runs(dirs):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("*/results.json")):
            r = json.loads(f.read_text())
            c = r["config"]
            row = {"run": f.parent.name, "dir": str(f.parent), "reward": c["reward"]["name"],
                   "budget": c["env"]["budget_q"], "seed": c["train"]["seed"], "algo": c["train"]["algo"],
                   "features": c["train"]["feature_mode"], "share": c["env"]["allow_share"],
                   "kappa_q": c["env"]["kappa_q"], "kappa_t": c["env"]["kappa_t"]}
            row.update({k: r["test"].get(k, np.nan) for k in METRICS})
            row.update({f"greedy_{k}": r["test_greedy"].get(k, np.nan) for k in ("success", "free_ride_rel")})
            rows.append(row)
    return pd.DataFrame(rows)


def _episode_metrics(path):
    e = np.load(path)
    q = e["n_ask"]
    tot = q.sum(1)
    return {"success": e["success"],
            "free_ride": ((e["success"] > 0.5) & (tot >= 3) & (q.min(1) < 0.2 * tot)).astype(float),
            "shares": e["n_share"].sum(1)}


def _diff_rows(pairs, label, base):
    rows = []
    for metric in ("success", "free_ride", "shares"):
        d = [_episode_metrics(pb)[metric] - _episode_metrics(pa)[metric] for pa, pb in pairs]
        m, lo, hi = bootstrap_ci(np.concatenate(d))
        rows.append({**base, "comparison": label, "metric": metric, "mean": m, "ci_lo": lo, "ci_hi": hi,
                     "seeds": len(pairs)})
    return rows


def paired(df, a="A", b="B"):
    """b - a on identical test episodes (same hidden words and starters), pooled over seeds."""
    out = []
    keys = ["budget", "algo", "features", "share", "kappa_q", "kappa_t"]
    for key, g in df.groupby(keys):
        ga, gb = g[g.reward == a], g[g.reward == b]
        pairs = [(Path(ga[ga.seed == s].dir.iloc[0]) / "test_episodes.npz",
                  Path(gb[gb.seed == s].dir.iloc[0]) / "test_episodes.npz")
                 for s in sorted(set(ga.seed) & set(gb.seed))]
        if pairs:
            out += _diff_rows(pairs, f"{b}-{a}", dict(zip(keys, key)))
    return pd.DataFrame(out)


def paired_algo(df):
    """MAPPO - IPPO for the same reward and budget."""
    out = []
    for (r, b), g in df[df.features == df.features.iloc[0]].groupby(["reward", "budget"]):
        gm, gi = g[g.algo == "mappo"], g[g.algo == "ippo"]
        pairs = [(Path(gi[gi.seed == s].dir.iloc[0]) / "test_episodes.npz",
                  Path(gm[gm.seed == s].dir.iloc[0]) / "test_episodes.npz")
                 for s in sorted(set(gm.seed) & set(gi.seed))]
        if pairs:
            out += _diff_rows(pairs, f"MAPPO-IPPO ({r})", {"budget": b, "algo": "both"})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/study3_split_hints/main")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(a.runs)
    if df.empty:
        print("no finished runs found")
        return
    df.to_csv(out / "runs.csv", index=False)
    group = ["reward", "budget", "algo", "features", "share", "kappa_q", "kappa_t"]
    summ = []
    for key, g in df.groupby(group):
        row = dict(zip(group, key))
        row["n_seeds"] = len(g)
        for m in METRICS:
            mean, lo, hi = bootstrap_ci(g[m].values)
            row[m] = mean
            row[f"{m}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    pr = pd.concat([paired(df, a, b) for a, b in [("A", "B"), ("A", "C"), ("D", "B"), ("A", "D"), ("A", "E"), ("B", "E"),
                                                   ("A", "B_qonly"), ("A", "B_subonly"), ("B", "B_share"),
                                                   ("A", "A_sharedcost"), ("A", "C@0.25"), ("A", "C@0.75"), ("B", "B_bits")]]
                   + [paired_algo(df)], ignore_index=True)
    pr.to_csv(out / "paired.csv", index=False)
    cols = ["reward", "budget", "algo", "n_seeds", "success", "success_ci", "free_ride_rel", "min_q_share", "shares_per_ep",
            "cost_per_success"]
    def table(d):
        try:
            return d.round(3).to_markdown(index=False)
        except ImportError:  # 'tabulate' not installed
            return d.round(3).to_string(index=False)
    md = ["## Test-set summary (mean over seeds, 95% bootstrap CI)\n", table(summ[cols])]
    if not pr.empty:
        md += ["\n## Paired differences on identical test episodes\n", table(pr)]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = summ[(summ.algo == "mappo") & (summ.features == summ.features.iloc[0]) & summ.share]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, m in zip(axes, ["success", "min_q_share", "shares_per_ep", "cost_per_success"]):
        for r, g in base.groupby("reward"):
            g = g.sort_values("budget")
            ax.plot(g.budget, g[m], marker="o", label=r)
        ax.set_xlabel("question budget B_q")
        ax.set_title(m)
    axes[0].legend(title="reward")
    fig.tight_layout()
    fig.savefig(out / "metrics_vs_budget.png", dpi=150)
    # learning curves: one panel per budget and metric, mean over seeds with a min-max band
    curves = [("train_success", "team success"), ("train_min_q_share", "less-active player's question share"),
              ("train_free_ride_rel", "free-riding rate"), ("train_shares_per_ep", "shares per episode"),
              ("train_cost_per_success", "cost per success"), ("entropy_0", "policy entropy (player 0)")]
    main = df[(df.algo == "mappo") & df.share]
    budgets = sorted(main.budget.unique())
    fig, axes = plt.subplots(len(budgets), len(curves), figsize=(3.3 * len(curves), 2.8 * len(budgets)), squeeze=False)
    for bi, b in enumerate(budgets):
        for (reward, g) in main[main.budget == b].groupby("reward"):
            logs = [pd.read_csv(Path(d) / "train_log.csv") for d in g.dir]
            n = min(len(l) for l in logs)
            x = logs[0].episodes.values[:n] / 1e6
            for ci, (col, title) in enumerate(curves):
                if col not in logs[0]:
                    continue
                Y = np.stack([l[col].values[:n] for l in logs])
                Y = pd.DataFrame(Y.T).rolling(10, min_periods=1).mean().values.T   # smooth
                ax = axes[bi, ci]
                ax.plot(x, Y.mean(0), label=reward)
                ax.fill_between(x, Y.min(0), Y.max(0), alpha=0.2)
                ax.set_title(f"{title}\nB_q = {b}", fontsize=8)
                ax.set_xlabel("training episodes (M)", fontsize=7)
    axes[0, 0].legend(title="reward", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    print(f"saved tables and plots in {out}")


if __name__ == "__main__":
    main()

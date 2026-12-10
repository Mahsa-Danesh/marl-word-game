#!/usr/bin/env python
"""Study 4 (less help) figures: summaries, hidden numbers, LLM vs ID features, unseen items,
curriculum. Panels whose runs do not exist are skipped.

  python scripts/study4_figures.py          # reads results/study4_less_help -> analysis/study4_less_help/*.png|pdf
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.study3_figures import INK2, save as _save  # noqa: E402  (shared style)

OUT = ROOT / "analysis" / "study4_less_help"
RES = ROOT / "results" / "study4_less_help"
# fixed colour per condition (validated categorical palette, same order everywhere)
C = {"pairs": "#257de0", "summaries": "#f47230", "both": "#00b894", "llm": "#257de0", "id": "#f47230",
     "warm": "#00b894", "cold": "#f2a600"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("saved", OUT / name)


def load(grid):
    rows = []
    for f in sorted((RES / grid).glob("*/results.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        row = {"dir": f.parent, "budget": c["env"]["budget_q"], "seed": c["train"]["seed"],
               "share": c["env"].get("share_mode", "pairs"), "hidden": c["env"].get("hide_split", False),
               "feat": c["train"]["feature_mode"], "reward": c["reward"]["name"],
               "warm": bool(c["train"].get("init_from"))}
        for k, v in r["test"].items():
            row[k] = v
        if "test_unseen_questions" in r:
            row["unseen_success"] = r["test_unseen_questions"]["success"]
        rows.append(row)
    return pd.DataFrame(rows)


def bars(ax, groups, series, values, errors, colors, ylabel):
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, s in enumerate(series):
        v = np.array([values.get((g, s), np.nan) for g in groups]) * 100
        e = np.array([errors.get((g, s), 0) for g in groups]) * 100
        ax.bar(x + (i - (len(series) - 1) / 2) * w, v, w * 0.92, yerr=e, color=colors[s], label=s,
               error_kw={"ecolor": INK2, "capsize": 2, "lw": 1})
        for xi, vi in zip(x + (i - (len(series) - 1) / 2) * w, v):
            if np.isfinite(vi):
                ax.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def fig_summaries(d):
    """Pairs vs summaries vs both: success and free-riding, numbers visible / hidden."""
    if d.empty:
        return
    shares = ["pairs", "summaries", "both"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (hid, feat), title in [(axes[0], (False, "llm"), "Success, numbers visible"),
                                   (axes[1], (True, "llm"), "Success, numbers hidden (LLM features)")]:
        g = d[(d.hidden == hid) & (d.feat == feat)].groupby(["budget", "share"]).success
        groups = [f"$B_q$={b}" for b in sorted(d.budget.unique())]
        vals = {(f"$B_q$={b}", s): v for (b, s), v in g.mean().items()}
        errs = {(f"$B_q$={b}", s): v for (b, s), v in g.std().items()}
        bars(ax, groups, shares, vals, errs, C, "team success (%)")
        ax.set_title(title)
    g = d[(~d.hidden) & (d.budget == d.budget.max())].groupby("share").free_ride_rel
    bars(axes[2], ["numbers visible"], shares, {("numbers visible", s): v for s, v in g.mean().items()},
         {("numbers visible", s): v for s, v in g.std().items()}, C, "free-ridden winning episodes (%)")
    axes[2].set_title(f"Free-riding at $B_q$={d.budget.max()}")
    axes[0].legend(title="what players share", fontsize=8)
    fig.tight_layout()
    save(fig, "p1_pairs_vs_summaries")


def fig_llm_vs_id(frames):
    """Does language knowledge help? LLM vs ID features, seen vs unseen items."""
    panels = [(df, t) for df, t in frames if not df.empty]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.4), squeeze=False)
    for ax, (df, title) in zip(axes[0], panels):
        rows = {}
        for (b, feat), g in df.groupby(["budget", "feat"]):
            rows[(f"$B_q$={b} seen", feat)] = (g.success.mean(), g.success.std())
            if "unseen_success" in g and g.unseen_success.notna().any():
                rows[(f"$B_q$={b} unseen", feat)] = (g.unseen_success.mean(), g.unseen_success.std())
        groups = sorted({k[0] for k in rows}, key=lambda s: (int(re.search(r"=(\d+)", s).group(1)), "unseen" in s))
        bars(ax, groups, ["llm", "id"], {k: v[0] for k, v in rows.items()}, {k: v[1] for k, v in rows.items()},
             C, "team success (%)")
        ax.set_title(title)
    axes[0][0].legend(title="question features", fontsize=8)
    fig.tight_layout()
    save(fig, "p2_llm_vs_id")


def fig_curves(d, name, title, col="train_success", split_by="feat"):
    if d.empty:
        return
    fig, axes = plt.subplots(1, d.budget.nunique(), figsize=(5 * d.budget.nunique(), 3.2), squeeze=False)
    for ax, (b, gb) in zip(axes[0], d.groupby("budget")):
        for key, g in gb.groupby(split_by):
            logs = [pd.read_csv(p / "train_log.csv") for p in g.dir]
            n = min(len(l) for l in logs)
            x = logs[0].episodes.values[:n] / 1e6
            Y = np.stack([pd.Series(l[col].values[:n]).rolling(10, min_periods=1).mean() for l in logs]) * 100
            k = str(key) if split_by != "warm" else ("warm" if key else "cold")
            lab = {"warm": "warm start from $B_q$=14", "cold": "from scratch"}.get(k, k)
            ax.plot(x, Y.mean(0), color=C.get(k, "#6a4ce2"), label=lab)
            ax.fill_between(x, Y.min(0), Y.max(0), color=C.get(k, "#6a4ce2"), alpha=0.15, lw=0)
        ax.set_title(f"{title}, $B_q$={b}")
        ax.set_xlabel("training episodes (millions)")
        ax.set_ylabel("team success (%), training")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, name)


def fig_top_summaries(d, top=15):
    if d.empty:
        return
    cnt = Counter()
    for p in d.dir:
        for line in (p / "transcripts.txt").read_text().splitlines():
            m = re.search(r'SUMMARY "(.+)"', line)
            if m:
                cnt[m.group(1)] += 1
    if not cnt:
        return
    labels, counts = zip(*cnt.most_common(top))
    fig, ax = plt.subplots(figsize=(6, 3.8))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, counts, color="#5b6b7f", height=0.65)
    ax.set_yticks(y, labels)
    ax.set_xlabel("times shared in test transcripts")
    ax.set_title("Most frequently shared summaries")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "p4_top_summaries")


def main():
    summ = load("summary")
    fig_summaries(summ)
    fig_llm_vs_id([(load("bank2").query("reward == 'A'") if not load("bank2").empty else pd.DataFrame(),
                    "Numbers visible (bank v2)"),
                   (summ[summ.hidden & (summ.share == "both")] if not summ.empty else pd.DataFrame(),
                    "Numbers hidden, all items seen (pairs + summaries)"),
                   (load("unseen14"), "Numbers hidden, unseen items, $B_q$=14"),
                   (pd.concat([load("unseen7"), pd.DataFrame()]), "Numbers hidden, unseen items, $B_q$=7")])
    fig_curves(summ[summ.hidden & (summ.share == "both")] if not summ.empty else summ, "p3_hidden_learning",
               "Learning with numbers hidden")
    u7 = pd.concat([load("unseen7"), load("unseen7_nocurr")])
    if not u7.empty:
        fig_curves(u7[u7.feat == "llm"], "p5_curriculum", "Curriculum (LLM features)", split_by="warm")
    fig_top_summaries(summ)


if __name__ == "__main__":
    main()

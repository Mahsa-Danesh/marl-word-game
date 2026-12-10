#!/usr/bin/env python
"""Figures and summary tables for the main grid (no oracle split hints), compared with Study 3 (with hints).

Reads <RES>/{v2_main,v2_abl,v2_cost,v2_robust}/*/results.json and <RES>/reference_players.json and, for the
hint comparison, the Study 3 runs in results/study3_split_hints/{core,medium,controls,credit}. Writes <OUT>/.

  python scripts/main_grid_figures.py        # Study 2 (learned question IDs): the defaults below
  V2_RES=results/study1_main V2_OUT=analysis/study1_main V2_IDRES=results/study2_question_ids \
      python scripts/main_grid_figures.py    # Study 1 (frozen-LLM features), with the ID comparison
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.study3_figures import BAR, COLOR, INK2, MARKER  # noqa: E402  (shared, colour-blind-safe style)

import os  # noqa: E402

RES = Path(os.environ.get("V2_RES", ROOT / "results" / "study2_question_ids"))
OUT = Path(os.environ.get("V2_OUT", ROOT / "analysis" / "study2_question_ids"))
REWARDS = ["A", "B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"]
NAME = {"A": "A shared", "B": "B individual", "C": "C hybrid", "D": "D dense shared", "E": "E difference",
        "B_qonly": "B$_\\mathrm{ask}$ question credit, shared win", "B_subonly": "B$_\\mathrm{win}$ win to guesser only",
        "B_share": "B$_{+\\mathrm{share}}$ share credit"}
REFC = {"random": "#9a9a9a", "solo_greedy": "#4a6274", "rule_team": "#ec4647", "oracle_bound": "#191919"}
KEYS = ["success", "free_ride_rel", "min_q_share", "shares_per_ep", "questions_per_ep", "cost_per_success",
        "dup_ask_rate", "timeout", "words_left_at_guess", "rushed_guess_rate"]


def load(grid, root=RES):
    rows = []
    for f in sorted((root / grid).glob("*/results.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        row = {"dir": f.parent, "grid": grid, "run": f.parent.name.split("_b")[0], "reward": c["reward"]["name"], "budget": c["env"]["budget_q"],
               "seed": c["train"]["seed"], "algo": c["train"]["algo"], "feat": c["train"]["feature_mode"],
               "share": c["env"]["allow_share"], "kq": c["env"]["kappa_q"], "kt": c["env"]["kappa_t"],
               "hints": not c["env"].get("no_hints", False)}
        row.update({k: r["test"].get(k, np.nan) for k in KEYS})
        for split, key in (("train", "train_words"), ("val", "val"), ("test", "test")):
            if key in r:
                row[f"success_{split}"] = r[key]["success"]
        rows.append(row)
    return pd.DataFrame(rows)


def mdtab(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:          # 'tabulate' missing: plain text table
        return "```\n" + df.to_string(index=index) + "\n```"


def ms(g, k, scale=1.0, p=1):
    x = g[k] * scale
    return f"{x.mean():.{p}f} $\\pm$ {x.std():.{p}f}" if len(x) else "--"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", OUT / name)


def fig_success_with_references(m, ref):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, words in zip(axes, ("train", "test")):
        for r in ["A", "B", "C", "B_qonly"]:
            g = m[(m.reward == r)].groupby("budget")[f"success_{words}"]
            ax.errorbar(g.mean().index, g.mean() * 100, yerr=g.std() * 100, color=COLOR[r], marker=MARKER[r],
                        capsize=2.5, label=NAME[r] + " (learned)", mec="white", mew=1)
        if ref is not None:
            for pol in ["random", "solo_greedy", "rule_team", "oracle_bound"]:
                g = ref[(ref.policy == pol) & (ref.words == words)].sort_values("budget")
                ax.plot(g.budget, g.success * 100, color=REFC[pol], ls=":", marker="x", label=f"{pol} (reference)")
        ax.set_xticks(sorted(m.budget.unique()))
        ax.set_xlabel("question budget per player $B_q$")
        ax.set_ylabel("team success (%)")
        ax.set_title(f"Learned players vs reference players ({words} words)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), fontsize=8)
    fig.tight_layout()
    save(fig, "f1_success_vs_references")


def fig_free_riding(m):
    d = m[m.budget == m.budget.max()]
    order = [r for r in ["A", "D", "C", "B", "E", "B_qonly", "B_subonly", "B_share"] if r in set(d.reward)]
    g = d.groupby("reward").free_ride_rel
    fig, ax = plt.subplots(figsize=(6, 3.4))
    y = np.arange(len(order))[::-1]
    ax.barh(y, g.mean()[order] * 100, xerr=g.std()[order] * 100, color=BAR, height=0.6,
            error_kw={"ecolor": INK2, "capsize": 2.5, "lw": 1})
    for yi, r in zip(y, order):
        ax.text(g.mean()[r] * 100 + g.std()[r] * 100 + 1, yi, f"{g.mean()[r]*100:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y, [NAME[r] for r in order])
    ax.set_xlabel("free-ridden winning episodes (%)")
    ax.set_title(f"Free-riding at $B_q = {d.budget.max()}$ (no hints)")
    ax.grid(axis="y", visible=False)
    save(fig, "f2_free_riding")


def fig_mappo_ippo(main):
    fig, axes = plt.subplots(1, main.budget.nunique(), figsize=(14, 3.6), sharey=True)
    for ax, (b, gb) in zip(np.atleast_1d(axes), main.groupby("budget")):
        x = np.arange(len(REWARDS))
        for i, (algo, col) in enumerate([("mappo", "#257de0"), ("ippo", "#f47230")]):
            g = gb[gb.algo == algo].groupby("reward").success
            ax.bar(x + (i - 0.5) * 0.38, g.mean().reindex(REWARDS) * 100, 0.36, yerr=g.std().reindex(REWARDS) * 100,
                   color=col, label=algo.upper(), error_kw={"ecolor": INK2, "capsize": 2, "lw": 1})
        ax.set_xticks(x, [r.replace("B_qonly", "B_q").replace("B_subonly", "B_s").replace("B_share", "B+sh")
                          for r in REWARDS], fontsize=8)
        ax.set_title(f"$B_q = {b}$")
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("team success (%), test words")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    save(fig, "f3_mappo_vs_ippo")


def fig_hints(m, old):
    if old.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for r in ["A", "B", "C"]:
        for df, ls, lab in [(old, "-", "with hints (phase 1)"), (m, "--", "no hints (v2)")]:
            g = df[df.reward == r].groupby("budget").success
            axes[0].errorbar(g.mean().index, g.mean() * 100, yerr=g.std() * 100, color=COLOR[r], ls=ls,
                             marker=MARKER[r], capsize=2.5, label=f"{NAME[r]}, {lab}", mec="white", mew=1)
    axes[0].set_xlabel("question budget per player $B_q$")
    axes[0].set_ylabel("team success (%)")
    axes[0].set_title("What the oracle split hints were worth")
    rows = []
    for r in ["A", "B", "C", "B_qonly"]:
        for df, lab in [(old, "with hints"), (m, "no hints")]:
            g = df[(df.reward == r) & (df.budget == 14)].free_ride_rel
            if len(g):
                rows.append((f"{r}\n{lab}", g.mean() * 100, g.std() * 100))
    axes[1].bar([x[0] for x in rows], [x[1] for x in rows], yerr=[x[2] for x in rows], color=BAR,
                error_kw={"ecolor": INK2, "capsize": 2})
    axes[1].set_ylabel("free-riding at $B_q=14$ (%)")
    axes[1].tick_params(axis="x", labelsize=7)
    axes[1].grid(axis="x", visible=False)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "f4_hints_vs_no_hints")


def fig_cost(cost, m):
    if cost.empty:
        return
    ref = m[(m.budget == 14) & m.reward.isin(["A", "B", "B_qonly"])]
    d = pd.concat([cost, ref])
    lv = sorted(d.kq.unique())
    kt = d.groupby("kq").kt.first()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, k, lab in [(axes[0], "free_ride_rel", "free-ridden winning episodes (%)"), (axes[1], "success", "team success (%)")]:
        for r in ["A", "B", "B_qonly"]:
            g = d[d.reward == r].groupby("kq")
            mean, sd = g[k].mean() * 100, g[k].std() * 100
            if k == "free_ride_rel":
                ok = g.success.mean() >= 0.5
                mean, sd = mean.where(ok), sd.where(ok)
            ax.errorbar(np.arange(len(lv)), mean.reindex(lv), yerr=sd.reindex(lv), color=COLOR[r], marker=MARKER[r],
                        capsize=2.5, label=NAME[r], mec="white", mew=1)
        ax.set_xticks(np.arange(len(lv)), [f"{q:g} / {kt[q]:g}" for q in lv])
        ax.set_xlabel("private cost per question / per token")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "f5_cost_sweep")


def tables(m, main, abl, ref, old, robust, cost, feat_note, idm_ext=None):
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Phase-1 v2 (no oracle split hints) — summary\n", feat_note, ""]
    rows = []
    for b in sorted(m.budget.unique()):
        for r in REWARDS:
            g = m[(m.reward == r) & (m.budget == b)]
            if len(g):
                rows.append({"reward": r, "budget": b, "seeds": len(g), "success_train": ms(g, "success_train", 100),
                             "success_val": ms(g, "success_val", 100), "success_test": ms(g, "success_test", 100),
                             "free_ride_%": ms(g, "free_ride_rel", 100), "min_share": ms(g, "min_q_share", 1, 2),
                             "shares/ep": ms(g, "shares_per_ep"), "cost/success": ms(g, "cost_per_success", 1, 2),
                             "words_left_at_guess": ms(g, "words_left_at_guess", 1, 2),
                             "rushed_guess_%": ms(g, "rushed_guess_rate", 100), "timeout_%": ms(g, "timeout", 100)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "main_mappo.csv", index=False)
    md += ["## MAPPO, all rewards (mean ± std over seeds; success on training / validation / test words)\n",
           mdtab(t, False).replace("$\\pm$", "±"), ""]
    ip = main.groupby(["algo", "reward", "budget"]).success.agg(["mean", "std"]).unstack("algo").round(3)
    ip.to_csv(OUT / "mappo_vs_ippo.csv")
    md += ["## MAPPO vs IPPO (test success)\n", mdtab(ip), ""]
    idm = main[main.algo == "mappo"]
    if idm_ext is not None and not idm_ext.empty and (m.feat == "llm").all():
        f = pd.concat([m, idm_ext]).groupby(["reward", "budget", "feat"]).success.agg(["mean", "std"]).unstack("feat").round(3)
        f.to_csv(OUT / "llm_vs_id.csv")
        md += ["## Frozen-LLM vs ID question features (MAPPO, test success; all questions seen in training)\n",
               mdtab(f), ""]
    if not abl.empty:
        base = idm[idm.reward.isin(["A", "B"]) & idm.budget.isin(abl.budget.unique())].assign(
            run=lambda d: "reference (" + d.reward + ")")
        a = pd.concat([base, abl]).groupby(["run", "budget"]).agg(
            success=("success", "mean"), success_sd=("success", "std"), free_ride=("free_ride_rel", "mean"),
            shares=("shares_per_ep", "mean"), seeds=("seed", "count")).round(3)
        a.to_csv(OUT / "ablations.csv")
        md += ["## Ablations (MAPPO; 'reference' = the same reward in the main grid)\n", mdtab(a), ""]
    if not robust.empty:
        rb = robust.groupby(["reward", "budget"]).agg(success=("success", "mean"), free_ride=("free_ride_rel", "mean")).round(3)
        md += ["## Robustness: no spelling questions\n", mdtab(rb), ""]
    if not cost.empty:
        c = cost.groupby(["reward", "kq", "kt"]).agg(success=("success", "mean"), free_ride=("free_ride_rel", "mean"),
                                                    min_share=("min_q_share", "mean"), seeds=("seed", "count")).round(3)
        c.to_csv(OUT / "cost_sweep.csv")
        md += ["## Cost sweep, budget 14 (the default costs 0.05 / 0.002 are in the main grid)\n",
               mdtab(c), ""]
    if ref is not None:
        rt = ref[ref.words == "test"].drop(columns=["words"]).round(3)
        rt.to_csv(OUT / "reference_players_test.csv", index=False)
        md += ["## Reference players (test words; rewards collected under each setting)\n", mdtab(rt, False), ""]
    if not old.empty:
        h = pd.concat([old.assign(setting="with hints (phase 1)"), m.assign(setting="no hints (v2)")])
        h = h[h.reward.isin(["A", "B", "C", "B_qonly"])].groupby(["reward", "budget", "setting"]).agg(
            success=("success", "mean"), free_ride=("free_ride_rel", "mean"), seeds=("seed", "count")).round(3)
        h.to_csv(OUT / "hints_comparison.csv")
        md += ["## With vs without the oracle split hints\n", mdtab(h), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    print("saved", OUT / "summary.md")


def main():
    main_ = load("v2_main")
    if main_.empty:
        print("no v2_main results yet")
        return
    m = main_[main_.algo == "mappo"]
    note = "Question features in the main grid: " + ", ".join(f"{k}: {v} runs" for k, v in main_.feat.value_counts().items())
    idres = os.environ.get("V2_IDRES")
    idm = load("v2_main", Path(idres)) if idres else pd.DataFrame()
    idm = idm[idm.algo == "mappo"] if not idm.empty else idm
    abl, cost, robust = load("v2_abl"), load("v2_cost"), load("v2_robust")
    refp = RES / "reference_players.json"
    ref = pd.DataFrame(json.loads(refp.read_text())) if refp.exists() else None
    old = pd.concat([load(g, ROOT / "results" / "study3_split_hints") for g in ("core", "medium", "controls", "credit")], ignore_index=True)
    old = old[(old.algo == "mappo") & old.share & (old.feat == "llm") & (old.kq == 0.05)] if not old.empty else old
    fig_success_with_references(m, ref)
    fig_free_riding(m)
    fig_mappo_ippo(main_)
    fig_hints(m, old)
    fig_cost(cost, main_[main_.algo == "mappo"])
    tables(m, main_, abl, ref, old, robust, cost, note, idm)


if __name__ == "__main__":
    main()

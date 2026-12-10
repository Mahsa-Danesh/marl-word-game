#!/usr/bin/env python
"""Study 3 (with the oracle split hints): figures (PDF + PNG preview) and LaTeX tables.

  python scripts/study3_figures.py     # reads results/study3_split_hints/{core,medium,controls,credit,ablations,costsweep}
  -> analysis/study3_split_hints/*.pdf|png|tex

Colours follow one fixed assignment per condition across ALL figures (never re-coloured):
A blue, B orange, C aqua, B_qonly yellow; single-series bar charts use one neutral ink.
Identity is never colour-only: every line has its own marker and a direct label.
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

RES = ROOT / "results" / "study3_split_hints"
FIG = ROOT / "analysis" / "study3_split_hints"
TAB = ROOT / "analysis" / "study3_split_hints"

# one colour per reward condition, used by every figure of the report (also scripts/plot_training.py)
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#8e44ad", "B_qonly": "#00b894", "D": "#f2a600",
         "E": "#c0392b", "B_subonly": "#7f8c8d", "B_share": "#6d4c41"}
MARKER = {"A": "o", "B": "s", "C": "^", "B_qonly": "D", "D": "v", "E": "P", "B_subonly": "X", "B_share": "*"}
NAME = {"A": "A: shared", "B": "B: individual", "C": "C: hybrid", "B_qonly": "B$_{ask}$: question credit,\nshared outcome",
        "D": "D: dense shared (control)", "E": "E: difference reward", "B_subonly": "B$_{win}$: outcome to guesser only",
        "B_share": "B$_{+share}$: share credit"}
NAME1 = {k: v.replace("\n", " ") for k, v in NAME.items()}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BAR = "#5b6b7f"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.bbox": "tight", "savefig.dpi": 200, "font.family": "DejaVu Sans",
})


def load_runs() -> pd.DataFrame:
    rows = []
    for grid in ("core", "medium", "controls", "credit", "ablations", "costsweep"):
        for f in sorted((RES / grid).glob("*/results.json")):
            r = json.loads(f.read_text())
            c = r["config"]
            t = r["test"]
            rows.append({"dir": f.parent, "grid": grid, "reward": c["reward"]["name"], "budget": c["env"]["budget_q"],
                         "seed": c["train"]["seed"], "algo": c["train"]["algo"], "share": c["env"]["allow_share"],
                         "feat": c["train"]["feature_mode"], "kq": c["env"]["kappa_q"], "kt": c["env"]["kappa_t"], **t})
    return pd.DataFrame(rows)


def agg(df, metric):
    g = df.groupby(["reward", "budget"])[metric]
    return g.mean().unstack(), g.std().unstack()


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("saved", FIG / name)


def lines_vs_budget(ax, df, metric, conds, ylabel, pct=True, label_side=False):
    m, s = agg(df, metric)
    k = 100 if pct else 1
    for r in conds:
        if r not in m.index:
            continue
        x = m.columns[m.loc[r].notna()]
        y, e = m.loc[r, x] * k, s.loc[r, x].fillna(0) * k
        ax.errorbar(x, y, yerr=e, color=COLOR[r], marker=MARKER[r], ms=7 if r == "B_qonly" else 6, capsize=2.5,
                    lw=2, ls="none" if r == "B_qonly" else "-", label=NAME1[r], mec="white", mew=1)
        if label_side:
            ax.annotate(NAME1[r].split(":")[0], (x[-1], y.iloc[-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
    ax.set_xticks(sorted(df.budget.unique()))
    ax.set_xlabel("question budget per player $B_q$")
    ax.set_ylabel(ylabel)


def fig_success_vs_budget(df):
    d = df[df.algo == "mappo"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    lines_vs_budget(axes[0], d, "success", ["A", "C", "B", "B_qonly"], "team success (%)")
    axes[0].set_title("Team success on held-out words")
    lines_vs_budget(axes[1], d, "shares_per_ep", ["A", "C", "B", "B_qonly"], "shares per episode", pct=False)
    axes[1].set_title("Communication")
    lines_vs_budget(axes[2], d, "cost_per_success", ["A", "C", "B", "B_qonly"], "private cost per success", pct=False)
    axes[2].set_title("Efficiency (lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig1_success_sharing_cost_vs_budget")


def lazy_shares(run_dir):
    e = np.load(run_dir / "test_episodes.npz")
    q = e["n_ask"]
    tot = q.sum(1)
    ok = (e["success"] > 0.5) & (tot >= 3)
    return (q.min(1) / np.maximum(tot, 1))[ok]


def fig_free_riding(df):
    d = df[(df.algo == "mappo") & (df.budget == 14)]
    order = ["A", "D", "C", "B", "E", "B_qonly", "B_subonly", "B_share"]
    order = [r for r in order if r in set(d.reward)]
    g = d.groupby("reward")["free_ride_rel"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.1]})
    y = np.arange(len(order))[::-1]
    a1.barh(y, g.mean()[order] * 100, xerr=g.std()[order] * 100, color=BAR, height=0.62,
            error_kw={"ecolor": INK2, "capsize": 2.5, "lw": 1})
    for yi, r in zip(y, order):
        v = g.mean()[r] * 100
        a1.text(v + g.std()[r] * 100 + 1, yi, f"{v:.0f}%", va="center", fontsize=8.5)
    a1.set_yticks(y, [NAME1[r] for r in order])
    a1.set_xlabel("free-ridden winning episodes (%)")
    a1.set_title("Free-riding at $B_q = 14$ (one player can win alone)")
    a1.grid(axis="y", visible=False)
    bins = np.linspace(0, 0.5, 11)
    for r in ["A", "B_qonly"]:
        s = np.concatenate([lazy_shares(p) for p in d[d.reward == r].dir])
        a2.hist(s, bins=bins, weights=np.full(len(s), 100 / len(s)), histtype="step", lw=2, color=COLOR[r],
                label=NAME1[r])
        a2.hist(s, bins=bins, weights=np.full(len(s), 100 / len(s)), alpha=0.12, color=COLOR[r])
    a2.axvline(0.2, color=INK2, lw=1, ls=":")
    a2.text(0.205, a2.get_ylim()[1] * 0.55, "free-riding\nthreshold (0.2)", fontsize=8, color=INK2, va="top")
    a2.set_xlabel("less-active player's share of the team's questions")
    a2.set_ylabel("winning episodes (%)")
    a2.set_title("How the work is split ($B_q = 14$, 5 seeds × 2000 test games)")
    a2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_free_riding")


def fig_credit_decomposition(df):
    d = df[(df.algo == "mappo") & (df.budget == 7)]
    order = ["A", "D", "B_qonly", "C", "B_share", "B_subonly", "E", "B"]
    order = [r for r in order if r in set(d.reward)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, metric, k, lab in [(axes[0], "success", 100, "team success (%)"),
                               (axes[1], "shares_per_ep", 1, "shares per episode")]:
        g = d.groupby("reward")[metric]
        ax.barh(y, g.mean()[order] * k, xerr=g.std()[order] * k, color=BAR, height=0.62,
                error_kw={"ecolor": INK2, "capsize": 2.5, "lw": 1})
        ref = g.mean()["A"] * k
        ax.axvline(ref, color=COLOR["A"], lw=1.2, ls="--")
        for yi, r in zip(y, order):
            v = g.mean()[r] * k
            ax.text(v + g.std()[r] * k + (1 if k == 100 else 0.08), yi, f"{v:.1f}" if k == 1 else f"{v:.0f}%",
                    va="center", fontsize=8.5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [NAME1[r] for r in order])
    axes[0].set_title("Which part of the individual reward hurts? ($B_q = 7$)")
    axes[1].set_title("Sharing ($B_q = 7$); dashed line = A")
    fig.tight_layout()
    save(fig, "fig3_credit_decomposition")


def fig_learning(df):
    d = df[df.algo == "mappo"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for ax, b, col, k, lab in [(axes[0], 7, "train_success", 100, "team success (%), training"),
                               (axes[1], 14, "train_free_ride_rel", 100, "free-ridden episodes (%), training")]:
        for r in ["A", "C", "B", "B_qonly"]:
            dirs = d[(d.reward == r) & (d.budget == b)].dir
            if not len(dirs):
                continue
            logs = [pd.read_csv(p / "train_log.csv") for p in dirs]
            n = min(len(l) for l in logs)
            x = logs[0].episodes.values[:n] / 1e6
            Y = np.stack([pd.Series(l[col].values[:n]).rolling(10, min_periods=1).mean() for l in logs]) * k
            ax.plot(x, Y.mean(0), color=COLOR[r], ls="--" if r == "B_qonly" else "-", label=NAME1[r])
            ax.fill_between(x, Y.min(0), Y.max(0), color=COLOR[r], alpha=0.15, lw=0)
        ax.set_xlabel("training episodes (millions)")
        ax.set_ylabel(lab)
    axes[0].set_title("Learning at $B_q = 7$ (both players needed)")
    axes[1].set_title("Emergence of free-riding at $B_q = 14$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig4_learning_curves")


def tables(df, full=None):
    TAB.mkdir(parents=True, exist_ok=True)
    d = df[df.algo == "mappo"]
    cols = [("success", "Success (\\%)", 100, 1), ("free_ride_rel", "Free-ride (\\%)", 100, 1),
            ("min_q_share", "Min.\\ share", 1, 2), ("shares_per_ep", "Shares/ep", 1, 1),
            ("dup_ask_rate", "Dup.\\ (\\%)", 100, 1), ("cost_per_success", "Cost/succ.", 1, 2)]
    order = ["A", "B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"]
    lines = ["\\begin{tabular}{llr" + "r" * len(cols) + "}", "\\toprule",
             "Reward & $B_q$ & Seeds & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for b in sorted(d.budget.unique()):
        for r in order:
            g = d[(d.reward == r) & (d.budget == b)]
            if g.empty:
                continue
            cells = [f"{g[c].mean() * k:.{p}f} $\\pm$ {g[c].std() * k:.{p}f}" for c, _, k, p in cols]
            lines.append(f"{NAME1[r].split(':')[0]} & {b} & {len(g)} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (TAB / "main_results.tex").write_text("\n".join(lines))
    # MAPPO vs IPPO
    full = df if full is None else full
    full = full[full.share & (full.feat == "llm") & (full.kq == 0.05) & (full.kt == 0.002)
                & ~full.grid.isin(["ablations", "costsweep"])]
    m = full[(full.budget == 14) & full.reward.isin(["A", "B"])]
    rows = ["\\begin{tabular}{llrrr}", "\\toprule", "Reward & Algorithm & Success (\\%) & Free-ride (\\%) & Shares/ep \\\\",
            "\\midrule"]
    for r in ["A", "B"]:
        for a in ["mappo", "ippo"]:
            g = m[(m.reward == r) & (m.algo == a)]
            rows.append(f"{r} & {a.upper()} & {g.success.mean()*100:.1f} $\\pm$ {g.success.std()*100:.1f} & "
                        f"{g.free_ride_rel.mean()*100:.1f} $\\pm$ {g.free_ride_rel.std()*100:.1f} & "
                        f"{g.shares_per_ep.mean():.1f} $\\pm$ {g.shares_per_ep.std():.1f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "mappo_vs_ippo.tex").write_text("\n".join(rows))
    print("saved", TAB)


def main_only(df):
    """Main setting: MAPPO, communication on, LLM features, default costs."""
    return df[df.share & (df.feat == "llm") & (df.kq == 0.05) & (df.kt == 0.002) & (df.algo == "mappo")
              & ~df.grid.isin(["ablations", "costsweep"])]


def fig_cost_sweep(df):
    ref = main_only(df)
    d = pd.concat([df[df.grid == "costsweep"], ref[(ref.budget == 14) & (ref.seed <= 2)]])
    d = d[d.reward.isin(["A", "B", "B_qonly"])]
    levels = sorted(d.kq.unique())
    kt_of = d.groupby("kq").kt.first()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, metric, lab in [(axes[0], "free_ride_rel", "free-ridden winning episodes (%)"),
                            (axes[1], "success", "team success (%)")]:
        for r in ["A", "B", "B_qonly"]:
            g = d[d.reward == r].groupby("kq")
            m, sd = g[metric].mean() * 100, g[metric].std() * 100
            if metric == "free_ride_rel":          # undefined when the team (almost) never wins
                ok = g["success"].mean() >= 0.5
                m, sd = m.where(ok), sd.where(ok)
            x = np.arange(len(levels))
            ax.errorbar(x, m.reindex(levels), yerr=sd.reindex(levels), color=COLOR[r], marker=MARKER[r], ms=6,
                        capsize=2.5, label=NAME1[r], mec="white", mew=1)
        ax.set_xticks(np.arange(len(levels)), [f"{k:g} / {kt_of[k]:g}" for k in levels])
        ax.set_xlabel("private cost per question / per token")
        ax.set_ylabel(lab)
    axes[0].text(0.98, 0.5, "missing points: team never wins\n(free-riding undefined)", transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=8, color=INK2)
    axes[0].set_title("Free-riding grows with the cost of effort ($B_q = 14$)")
    axes[1].set_title("Under high costs the shared reward stops learning")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig5_cost_sweep")


def ablation_table(df):
    ref = main_only(df)
    ref = ref[(ref.seed <= 2) & ref.reward.isin(["A", "B", "C"])]
    ab = df[df.grid == "ablations"]
    rows = [("A", "shared reward (reference)", ref, "A"), ("B", "individual reward (reference)", ref, "B"),
            ("C", "hybrid $\\alpha=0.5$ (reference)", ref, "C"),
            ("A, shared costs", "costs split equally between players", ab, "A_sharedcost"),
            ("C, $\\alpha=0.25$", "alpha sweep", ab, "C@0.25"), ("C, $\\alpha=0.75$", "alpha sweep", ab, "C@0.75"),
            ("B, bits credit", "$\\tfrac12\\log_2$ instead of relative reduction", ab, "B_bits")]
    out = ["\\begin{tabular}{llrrrr}", "\\toprule",
           "Condition & Change & \\multicolumn{2}{c}{Success (\\%)} & \\multicolumn{2}{c}{Free-ride at 14 (\\%)} \\\\",
           " & & $B_q=7$ & $B_q=14$ & mean & std \\\\", "\\midrule"]

    def cell(g, b, m, k=100):
        x = g[g.budget == b][m]
        return f"{x.mean() * k:.1f} $\\pm$ {x.std() * k:.1f}" if len(x) else "--"
    for name, change, src, r in rows:
        g = src[(src.reward == r) & src.share & (src.feat == "llm")]
        fr = g[g.budget == 14].free_ride_rel * 100
        out.append(f"{name} & {change} & {cell(g, 7, 'success')} & {cell(g, 14, 'success')} & {fr.mean():.1f} & {fr.std():.1f} \\\\")
    out.append("\\midrule")
    for r in ["A", "B"]:
        for label, sel in [("no communication", ab[(ab.reward == r) & ~ab.share]),
                           ("ID instead of LLM features", ab[(ab.reward == r) & (ab.feat == "id")])]:
            fr = sel[sel.budget == 14].free_ride_rel * 100
            out.append(f"{r}, {label} & & {cell(sel, 7, 'success')} & {cell(sel, 14, 'success')} & {fr.mean():.1f} & {fr.std():.1f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "ablations.tex").write_text("\n".join(out))


def main():
    df = load_runs()
    print(f"{len(df)} runs loaded")
    full = df
    df = main_only(df)
    fig_cost_sweep(full)
    TAB.mkdir(parents=True, exist_ok=True)
    ablation_table(full)
    fig_success_vs_budget(df)
    fig_free_riding(df)
    fig_credit_decomposition(df)
    fig_learning(df)
    tables(df, full)


if __name__ == "__main__":
    main()

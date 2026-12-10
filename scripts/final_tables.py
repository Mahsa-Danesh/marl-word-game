#!/usr/bin/env python
"""Builds the final result tables (LaTeX) and the cross-study figures from the result files, so every
number can be traced back to a file:

  analysis/study1_main/*.csv          Study 1 (no hints, frozen-LLM features), written by scripts/main_grid_figures.py
  analysis/study2_question_ids/main_mappo.csv   Study 2: the same grid with learned question IDs
  results/study1_main/*/              per-run results (paired bootstrap, cost sweep, robustness)
  results/study3_split_hints/         Study 3 runs (with the oracle split hints)

  python scripts/final_tables.py      -> analysis/final/tables/*.tex, analysis/final/figures/*
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R, RID, OUT = ROOT / "analysis/study1_main", ROOT / "analysis/study2_question_ids", ROOT / "analysis/final/tables"
OUT.mkdir(parents=True, exist_ok=True)
NAME = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "B_qonly": "B$_\\text{ask}$", "B_subonly": "B$_\\text{win}$", "B_share": "B$_{+\\text{share}}$"}
ORDER = list(NAME)


def pm(s):  # "36.3 $\pm$ 0.6" -> (36.3, 0.6)
    p = re.split(r"\s*\$\\pm\$\s*", str(s))
    return float(p[0]), float(p[1]) if len(p) > 1 else 0.0


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)
    print("wrote", OUT / f"{name}.tex")


main = pd.read_csv(R / "main_mappo.csv")
mid = pd.read_csv(RID / "main_mappo.csv")
ippo = pd.read_csv(R / "mappo_vs_ippo.csv", header=[0, 1], index_col=[0, 1])

# --- main success table: LLM test success (mean ± std), ID and IPPO next to it ---------------------------------
rows = []
for r in ORDER:
    cells = []
    for b in (7, 10, 14):
        x = main[(main.reward == r) & (main.budget == b)].iloc[0]
        s, sd = pm(x.success_test)
        sid = pm(mid[(mid.reward == r) & (mid.budget == b)].iloc[0].success_test)[0]
        sip = 100 * ippo.loc[(r, b), ("mean", "ippo")]
        cells.append(f"{s:.1f} $\\pm$ {sd:.1f} & {sip:.1f} & {sid:.1f}")
    rows.append(f"{NAME[r]} & " + " & ".join(cells) + r" \\")
write("main_success", r"""\begin{tabular}{l rrr rrr rrr}
\toprule
& \multicolumn{3}{c}{$B_q=7$} & \multicolumn{3}{c}{$B_q=10$} & \multicolumn{3}{c}{$B_q=14$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Reward & MAPPO & IPPO & IDs & MAPPO & IPPO & IDs & MAPPO & IPPO & IDs \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- behaviour table ---------------------------------------------------------------------------------------------
rows = []
for r in ORDER:
    c = []
    for b in (7, 10, 14):
        x = main[(main.reward == r) & (main.budget == b)].iloc[0]
        c.append(f"{pm(x['shares/ep'])[0]:.1f} & {pm(x['rushed_guess_%'])[0]:.0f} & {pm(x['cost/success'])[0]:.2f}")
    rows.append(f"{NAME[r]} & " + " & ".join(c) + r" \\")
write("behaviour", r"""\begin{tabular}{l rrr rrr rrr}
\toprule
& \multicolumn{3}{c}{$B_q=7$} & \multicolumn{3}{c}{$B_q=10$} & \multicolumn{3}{c}{$B_q=14$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Reward & shares & rushed \% & cost/win & shares & rushed \% & cost/win & shares & rushed \% & cost/win \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- generalisation: largest train-test gap ---------------------------------------------------------------------
gaps = [abs(pm(x.success_train)[0] - pm(x.success_test)[0]) for _, x in main.iterrows()]
gv = [abs(pm(x.success_val)[0] - pm(x.success_test)[0]) for _, x in main.iterrows()]
(OUT / "gaps.txt").write_text(f"max |train-test| = {max(gaps):.1f} points, mean {sum(gaps)/len(gaps):.1f}; "
                              f"max |val-test| = {max(gv):.1f}\n")
print((OUT / "gaps.txt").read_text())

# --- reference players -------------------------------------------------------------------------------------------
ref = pd.read_csv(R / "reference_players_test.csv")
lab = {"random": "Random", "solo_greedy": "Solo-greedy", "rule_team": "Rule-based team", "oracle_bound": "Oracle bound"}
rows = []
for p in lab:
    c = []
    for b in (7, 10, 14):
        x = ref[(ref.policy == p) & (ref.budget == b)].iloc[0]
        if p == "oracle_bound":
            c.append(f"{100*x.success:.0f} & -- & --")
        else:
            c.append(f"{100*x.success:.1f} & {x.shares_per_ep:.1f} & {100*x.rushed_guess_rate:.0f}")
    rows.append(f"{lab[p]} & " + " & ".join(c) + r" \\")
write("reference", r"""\begin{tabular}{l rrr rrr rrr}
\toprule
& \multicolumn{3}{c}{$B_q=7$} & \multicolumn{3}{c}{$B_q=10$} & \multicolumn{3}{c}{$B_q=14$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Player & success & shares & rushed \% & success & shares & rushed \% & success & shares & rushed \% \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- versions: Phase 1 (hints) / final with ID features / final with LLM features ------------------------------
h = pd.read_csv(R / "hints_comparison.csv")
rows = []
for r in ("A", "B", "C", "B_qonly"):
    c = []
    for b in (7, 10, 14):
        p1 = h[(h.reward == r) & (h.budget == b) & (h.setting.str.startswith("with"))]
        p1s = f"{100*p1.iloc[0].success:.1f}" if len(p1) else "--"
        sid = pm(mid[(mid.reward == r) & (mid.budget == b)].iloc[0].success_test)[0]
        sl = pm(main[(main.reward == r) & (main.budget == b)].iloc[0].success_test)[0]
        c.append(f"{sl:.1f} & {sid:.1f} & {p1s}")
    p1f = h[(h.reward == r) & (h.budget == 14) & (h.setting.str.startswith("with"))].iloc[0].free_ride
    fid = pm(mid[(mid.reward == r) & (mid.budget == 14)].iloc[0]["free_ride_%"])[0]
    fl = pm(main[(main.reward == r) & (main.budget == 14)].iloc[0]["free_ride_%"])[0]
    rows.append(f"{NAME[r]} & " + " & ".join(c) + f" & {fl:.1f} & {fid:.1f} & {100*p1f:.0f}" + r" \\")
write("versions", r"""\begin{tabular}{l rrr rrr rrr rrr}
\toprule
& \multicolumn{3}{c}{success, $B_q=7$} & \multicolumn{3}{c}{success, $B_q=10$} & \multicolumn{3}{c}{success, $B_q=14$}
& \multicolumn{3}{c}{free-riding, $B_q=14$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
Reward & S1 & S2 & S3 & S1 & S2 & S3 & S1 & S2 & S3 & S1 & S2 & S3 \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- ablations ---------------------------------------------------------------------------------------------------
ab = pd.read_csv(R / "ablations.csv")
print(ab.head(3).to_string())
A = {(x.run, x.budget): x for _, x in ab.iterrows()}


def abl(run, b):
    x = A[(run, b)]
    return x.success, x.success_sd, x.shares


def mainrow(r, b):
    x = main[(main.reward == r) & (main.budget == b)].iloc[0]
    s, sd = pm(x.success_test)
    return s / 100, sd / 100, pm(x["shares/ep"])[0]


spec = [("A (shared team reward)", lambda b: abl("reference (A)", b)),
        ("\\quad no communication", lambda b: abl("noshare_A", b)),
        ("\\quad shared costs", lambda b: abl("sharedcost_A", b)),
        ("\\quad ID features", lambda b: abl("idfeat_A", b)),
        ("$\\alpha=0.25$", lambda b: abl("alpha0.25", b)),
        ("$\\alpha=0.5$ (C)", lambda b: mainrow("C", b)),
        ("$\\alpha=0.75$", lambda b: abl("alpha0.75", b)),
        ("B (individual reward, $\\alpha=1$)", lambda b: abl("reference (B)", b)),
        ("\\quad no communication", lambda b: abl("noshare_B", b)),
        ("\\quad credit in bits", lambda b: abl("bits_B", b)),
        ("\\quad ID features", lambda b: abl("idfeat_B", b))]
rows = []
for lab_, f in spec:
    c = []
    for b in (7, 14):
        s, sd, sh = f(b)
        c.append(f"{100*s:.1f} $\\pm$ {100*sd:.1f} & {sh:.1f}")
    rows.append(f"{lab_} & " + " & ".join(c) + r" \\")
write("ablations", r"""\begin{tabular}{l rr rr}
\toprule
& \multicolumn{2}{c}{$B_q=7$} & \multicolumn{2}{c}{$B_q=14$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Condition & success (\%) & shares & success (\%) & shares \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- cost sweep ----------------------------------------------------------------------------------------------------
cs = pd.read_csv(R / "cost_sweep.csv")
rows = []
def cs_cell(r, kq):  # straight from the runs (includes the later C and D sweep)
    import json as _j, glob as _g
    t = [_j.load(open(f))["test"] for f in _g.glob(str(ROOT / f"results/study1_main/v2_cost/{r}_b14_kq{kq}_kt*_s*/results.json"))]
    if not t:
        return "-- & --"
    return f"{100*np.mean([x['success'] for x in t]):.1f} & {100*np.mean([x['free_ride_rel'] for x in t]):.0f}"


import numpy as np  # noqa: E402
for r in ("A", "D", "C", "B", "B_qonly"):
    c = [cs_cell(r, kq) for kq in (0.0, 0.2, 0.5, 1.0)]
    # default costs from the main grid
    d = main[(main.reward == r) & (main.budget == 14)].iloc[0]
    dflt = f"{pm(d.success_test)[0]:.1f} & {pm(d['free_ride_%'])[0]:.0f}"
    rows.append(f"{NAME[r]} & {c[0]} & {dflt} & " + " & ".join(c[1:]) + r" \\")
write("cost_sweep", r"""\begin{tabular}{l rr rr rr rr rr}
\toprule
$\kappa_q$ / $\kappa_t$ & \multicolumn{2}{c}{0 / 0} & \multicolumn{2}{c}{0.05 / 0.002 (default)} & \multicolumn{2}{c}{0.2 / 0.005}
& \multicolumn{2}{c}{0.5 / 0.01} & \multicolumn{2}{c}{1 / 0.02} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Reward & win \% & FR \% & win \% & FR \% & win \% & FR \% & win \% & FR \% & win \% & FR \% \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- robustness: no spelling questions ------------------------------------------------------------------------------
import json, glob
rows = []
for r in ("A", "B", "B_qonly"):
    c = []
    for b in (7, 14):
        v = [json.load(open(p))["test"]["success"] for p in glob.glob(str(ROOT / f"results/study1_main/v2_robust/{r}_b{b}_s*/results.json"))]
        full = pm(main[(main.reward == r) & (main.budget == b)].iloc[0].success_test)[0]
        c.append(f"{full:.1f} & {100*sum(v)/len(v):.1f}")
    rows.append(f"{NAME[r]} & " + " & ".join(c) + r" \\")
write("robust", r"""\begin{tabular}{l rr rr}
\toprule
& \multicolumn{2}{c}{success, $B_q=7$ (\%)} & \multicolumn{2}{c}{success, $B_q=14$ (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Reward & full bank & no spelling & full bank & no spelling \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- paired differences vs A on identical test games (95% bootstrap over episodes, seeds pooled) -------------------
import numpy as np
rng = np.random.default_rng(0)


def succ(run):
    fs = sorted(glob.glob(str(ROOT / f"results/study1_main/v2_main/{run}_s*/test_episodes.npz")))
    return np.concatenate([np.load(f)["success"] for f in fs]).astype(float)


rows, lines = [], []
for r in ("B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"):
    c = []
    for b in (7, 10, 14):
        d = succ(f"mappo_{r}_b{b}") - succ(f"mappo_A_b{b}")
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        c.append(f"{100*d.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]".replace("-", "$-$"))
    rows.append(f"{NAME[r]} $-$ A & " + " & ".join(c) + r" \\")
write("paired", r"""\begin{tabular}{l rrr}
\toprule
Difference in success (points) & $B_q=7$ & $B_q=10$ & $B_q=14$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# --- figure: Study 1 (main) vs Study 3 (+ oracle split hints) ----------------------------------------------------
import os, sys
os.environ["V2_RES"] = str(ROOT / "results/study1_main")
sys.path.insert(0, str(ROOT / "scripts"))
import main_grid_figures as V  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "analysis/final/figures"
FIG.mkdir(parents=True, exist_ok=True)
m1 = V.load("v2_main")
m1 = m1[m1.algo == "mappo"]
s3 = pd.concat([V.load(g, ROOT / "results/study3_split_hints") for g in ("core", "medium", "controls", "credit")], ignore_index=True)
s3 = s3[(s3.algo == "mappo") & s3.share & (s3.feat == "llm") & (s3.kq == 0.05)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for r in ["A", "B", "C"]:
    for df, ls, lab in [(m1, "-", "Study 1 (main)"), (s3, "--", "Study 3 (+ split hints)")]:
        g = df[df.reward == r].groupby("budget").success
        axes[0].errorbar(g.mean().index, g.mean() * 100, yerr=g.std() * 100, color=V.COLOR[r], ls=ls,
                         marker=V.MARKER[r], capsize=2.5, label=f"{V.NAME[r]}, {lab}", mec="white", mew=1)
axes[0].set_xlabel("question budget per player $B_q$")
axes[0].set_ylabel("team success, test words (%)")
axes[0].set_xticks([7, 10, 14])
axes[0].legend(fontsize=7, ncol=2)
rows = []
for r in ["A", "B", "C", "B_qonly"]:
    for df, lab in [(m1, "Study 1"), (s3, "Study 3")]:
        g = df[(df.reward == r) & (df.budget == 14)].free_ride_rel
        if len(g):
            rows.append((f"{ {'B_qonly': 'B$_{ask}$'}.get(r, r) }\n{lab}", g.mean() * 100, g.std() * 100))
axes[1].bar([x[0] for x in rows], [x[1] for x in rows], yerr=[x[2] for x in rows], color=V.BAR,
            error_kw={"ecolor": V.INK2, "capsize": 2})
axes[1].set_ylabel("free-riding at $B_q=14$ (% of games)")
axes[1].tick_params(axis="x", labelsize=7)
axes[1].grid(axis="x", visible=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"study1_vs_study3.{ext}", dpi=160, bbox_inches="tight")
print("wrote", FIG / "study1_vs_study3.pdf")


# --- free-riding: when does it appear? (table + figure) -----------------------------------------------------------
# Study 1 = no hints (main grid at the default cost, cost sweep at B_q=14); Study 3 = with split hints (Phase 1 runs).
c1 = V.load("v2_cost")
c3 = V.load("costsweep", ROOT / "results/study3_split_hints")
c3 = c3[c3.algo == "mappo"] if not c3.empty else c3


def fr_cell(df, r, b, kq):
    g = df[(df.reward == r) & (df.budget == b) & (np.isclose(df.kq, kq))]
    if g.empty:
        return "--"
    if g.success.mean() < 0.01:
        return r"$\times$"
    return f"{100 * g.free_ride_rel.mean():.1f}"


FR_R = ["A", "B", "C", "B_qonly", "D"]
rows = []
for study, main, cost in [("1", m1, c1), ("3", s3, c3)]:
    for b in (7, 10):
        rows.append((study, "0.05", b, [fr_cell(main, r, b, 0.05) for r in FR_R]))
    for kq in (0.0, 0.05, 0.2, 0.5, 1.0):
        src = main if kq == 0.05 else cost
        rows.append((study, f"{kq:g}" + (" (default)" if kq == 0.05 else ""), 14, [fr_cell(src, r, 14, kq) for r in FR_R]))
body = []
for i, (study, kq, b, cells) in enumerate(rows):
    if i in (0, 7):
        if i:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{7}}{{l}}{{\emph{{Study~{study}: {'main game (no hints)' if study == '1' else 'with the split hints'}}}}} \\")
    body.append(f"{b} & {kq} & " + " & ".join(cells) + r" \\")
write("freeriding", r"""\begin{tabular}{ll rrrrr}
\toprule
$B_q$ & $\kappa_q$ & """ + " & ".join(NAME[r] for r in FR_R) + r""" \\
\midrule
""" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

# figure: free-riding and the less active player's share vs question cost, budget 14
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
KQ = [0.0, 0.05, 0.2, 0.5, 1.0]
from matplotlib.lines import Line2D  # noqa: E402
for r in ["A", "B", "C", "B_qonly", "D"]:
    for main, cost, ls, lab in [(m1, c1, "-", "Study 1 (main)"), (s3, c3, "--", "Study 3 (+ split hints)")]:
        fr, ms = [], []
        for kq in KQ:
            src = main if kq == 0.05 else cost
            g = src[(src.reward == r) & (src.budget == 14) & np.isclose(src.kq, kq)]
            ok = (not g.empty) and g.success.mean() >= 0.01
            fr.append(100 * g.free_ride_rel.mean() if ok else np.nan)
            ms.append(100 * g.min_q_share.mean() if ok else np.nan)
        x = np.arange(len(KQ))
        kw = dict(color=V.COLOR[r], ls=ls, marker=V.MARKER[r], mec="white", mew=1)
        axes[0].plot(x, fr, **kw)
        axes[1].plot(x, ms, **kw)
for ax in axes:
    ax.set_xticks(np.arange(len(KQ)), [f"{k:g}" for k in KQ])
    ax.set_xlabel(r"private cost per question $\kappa_q$ (budget $B_q=14$; default 0.05)")
axes[0].set_ylabel("free-riding (% of games)")
axes[1].set_ylabel("less active player's share\nof the team's questions (%)")
axes[1].axhline(20, color=V.INK2, lw=0.8, ls=":")
axes[1].text(0.02, 21, "free-riding threshold (20%)", fontsize=7, color=V.INK2)
hs = [Line2D([], [], color=V.COLOR[r], ls="-", marker=V.MARKER[r], mec="white", label=V.NAME[r].split(":")[0])
      for r in ["A", "B", "C", "B_qonly", "D"]]
hs += [Line2D([], [], color=V.INK2, ls="-", label="Study 1 (main)"),
       Line2D([], [], color=V.INK2, ls="--", label="Study 3 (+ split hints)")]
axes[0].legend(handles=hs, fontsize=7, ncol=2)
fig.text(0.5, -0.04, "missing points: the team collapsed (stopped asking, 0% success) or the setting was not run", ha="center", fontsize=7.5,
         color=V.INK2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"freeriding.{ext}", dpi=160, bbox_inches="tight")
print("wrote", FIG / "freeriding.pdf")


# --- figure: learned teams and reference players on the test words (bars: success, free-riding, shares) ------------
REF_ORDER = [("random", "random"), ("solo_greedy", "lone player"), ("rule_team", "rule team"),
             ("oracle_bound", "oracle bound")]
REF_COL = {"random": "#bdbdbd", "solo_greedy": "#4a6274", "rule_team": "#ec4647", "oracle_bound": "#191919"}
LEARN = ["A", "B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"]
LAB = {"B_qonly": "B$_{ask}$", "B_subonly": "B$_{win}$", "B_share": "B$_{+share}$"}
refs = [r for r in json.loads((ROOT / "results/study1_main/reference_players.json").read_text()) if r["words"] == "test"]
METRICS = [("success", 100, "test success (%)"), ("free_ride_rel", 100, "free-riding (% of games)"),
           ("shares_per_ep", 1, "shares per game")]
fig, axes = plt.subplots(3, 3, figsize=(12, 9.6), sharey="row")
for row, (met, sc, ylab) in enumerate(METRICS):
    for col, b in enumerate((7, 10, 14)):
        ax = axes[row, col]
        names, vals, errs, cols, hatch = [], [], [], [], []
        for key, lab in REF_ORDER:
            if met == "free_ride_rel" and key == "solo_greedy":
                continue  # a lone player free-rides by construction (always 100% of its wins)
            r = next(x for x in refs if x["policy"] == key and x["budget"] == b)
            names.append(lab); cols.append(REF_COL[key]); hatch.append("//")
            v = r.get(met)
            vals.append(np.nan if v is None else v * sc); errs.append(0)
        for rw in LEARN:
            g = m1[(m1.reward == rw) & (m1.budget == b)][met] * sc
            names.append(LAB.get(rw, rw)); cols.append(V.COLOR[rw]); hatch.append("")
            vals.append(g.mean()); errs.append(g.std())
        x = np.arange(len(names))
        bars = ax.bar(x, np.nan_to_num(vals), yerr=errs, color=cols, width=0.75,
                      error_kw={"ecolor": V.INK2, "capsize": 1.5, "lw": 0.8})
        for bar, h in zip(bars, hatch):
            if h:
                bar.set_hatch(h); bar.set_edgecolor("white"); bar.set_linewidth(0)
        for xi, v in zip(x, vals):
            if np.isnan(v):
                ax.text(xi, 0.5, "n/a", ha="center", va="bottom", fontsize=6.5, color=V.INK2, rotation=90)
        nref = sum(h != "" for h in hatch)
        ax.axvline(nref - 0.5, color=V.INK2, lw=0.6, ls=":")
        if met == "free_ride_rel":  # small values: print them so near-zero bars can be read
            for xi, v, e in zip(x, vals, errs):
                if not np.isnan(v):
                    t = "0" if v == 0 else (f"{v:.2f}" if v < 0.1 else f"{v:.1f}")
                    ax.text(xi, v + e + 0.02, t, ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x, names, rotation=60, ha="right", fontsize=7.5)
        ax.grid(axis="x", visible=False)
        if row == 0:
            ax.set_title(f"budget $B_q={b}$ questions per player")
        if col == 0:
            ax.set_ylabel(ylab)
fig.text(0.5, 1.0, "left of the dotted line: reference players (hatched); right: learned teams (MAPPO, mean ± std over 3 seeds)",
         ha="center", fontsize=8.5, color=V.INK2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"f3_bars_test.{ext}", dpi=160, bbox_inches="tight")
print("wrote", FIG / "f3_bars_test.pdf")

# --- Study 2 figure: frozen-LLM embedding vs learned IDs, test success (mean +- std over seeds) ---------------
import numpy as np  # noqa: E402
emb = pd.read_csv(R / "main_mappo.csv")
idf = pd.read_csv(RID / "main_mappo.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
x = np.arange(len(ORDER))
for ax, b in zip(axes, (7, 10, 14)):
    e = [pm(emb[(emb.reward == r) & (emb.budget == b)].iloc[0].success_test) for r in ORDER]
    i = [pm(idf[(idf.reward == r) & (idf.budget == b)].iloc[0].success_test) for r in ORDER]
    cols = [V.COLOR[r] for r in ORDER]
    ax.bar(x - 0.2, [v[0] for v in e], 0.4, yerr=[v[1] for v in e], color=cols, edgecolor="white",
           error_kw={"ecolor": V.INK2, "capsize": 2})
    ax.bar(x + 0.2, [v[0] for v in i], 0.4, yerr=[v[1] for v in i], color="white", edgecolor=cols, hatch="///",
           linewidth=1, error_kw={"ecolor": V.INK2, "capsize": 2})
    for k in range(len(ORDER)):
        d = e[k][0] - i[k][0]
        ax.text(x[k], max(e[k][0], i[k][0]) + 4, f"{d:+.1f}", ha="center", fontsize=6.5,
                color=V.INK2 if abs(d) < 1 else "black")
    ax.set_xticks(x, [{"B_qonly": "B$_{ask}$", "B_subonly": "B$_{win}$", "B_share": "B$_{+share}$"}.get(r, r) for r in ORDER], fontsize=8)
    ax.set_title(f"$B_q={b}$", fontsize=10)
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("team success, test words (%)")
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(color="#888888", label="frozen-LLM embedding (Study 1)"),
                    Patch(facecolor="white", edgecolor="#888888", hatch="///", label="learned ID (Study 2)")],
           fontsize=8, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"study2_lang.{ext}", dpi=160, bbox_inches="tight")
print("wrote", FIG / "study2_lang.pdf")

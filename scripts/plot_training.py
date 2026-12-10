#!/usr/bin/env python
"""Training curves of a grid: success (train games, smoothed; mean and range over seeds), validation success
(dots), the rule team (dashed), one panel per budget. Second row: rushed-guess rate.

  python scripts/plot_training.py results/study1_main analysis/study1_main/f0_training_curves
"""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.study3_figures import COLOR  # noqa: E402  (same colour per reward in every figure)

res, out = Path(sys.argv[1]), sys.argv[2]
algo = sys.argv[3] if len(sys.argv) > 3 else "mappo"
REW = [("A", "A: shared team reward", COLOR["A"]), ("B", "B: own questions + own guess", COLOR["B"]),
       ("C", "C: hybrid (α = 0.5)", COLOR["C"]),
       ("B_qonly", "B$_\\mathrm{ask}$: own questions, shared win", COLOR["B_qonly"]), ("D", "D: dense shared (control)", COLOR["D"])]
BUD = [7, 10, 14]
ref = {}
_c = json.loads(next((res / "v2_main").glob(f"{algo}_*/results.json")).read_text())["config"]
FEAT = {"llm": "frozen-LLM features", "id": "ID features"}[next(v for sec in _c.values() for k, v in sec.items() if k == "feature_mode")]
rp = res / "reference_players.json"
if rp.exists():
    for x in json.loads(rp.read_text()):
        if x["policy"] == "rule_team" and x.get("words", "test") == "test":
            ref[x["budget"]] = x["success"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
for j, b in enumerate(BUD):
    for rew, lab, c in REW:
        runs = sorted(glob.glob(str(res / "v2_main" / f"{algo}_{rew}_b{b}_s*" / "train_log.csv")))
        ds = [pd.read_csv(p) for p in runs]
        n = min(len(d) for d in ds)
        x = ds[0].episodes.values[:n] / 1000
        for i, col in enumerate(["success", "rushed_guess_rate"]):
            y = 100 * np.stack([d["train_" + col].rolling(10, min_periods=1).mean().values[:n] for d in ds])
            a = ax[i, j]
            a.fill_between(x, y.min(0), y.max(0), color=c, alpha=0.15, lw=0)
            a.plot(x, y.mean(0), color=c, lw=2, label=lab if (i == 0 and j == 0) else None)
            if i == 0:
                vv = pd.concat([d[["episodes", "val_success"]].dropna() for d in ds]).groupby("episodes").mean()
                a.plot(vv.index / 1000, 100 * vv.val_success, "o", ms=4, color=c, mec="white", mew=0.8)
    if b in ref:
        ax[0, j].axhline(100 * ref[b], ls="--", color="#555", lw=1.3)
        ax[0, j].text(x[-1], 100 * ref[b] + 1.5, "rule team (test)", ha="right", va="bottom", fontsize=8.5, color="#444")
    ax[0, j].set_title(f"budget {b} questions per player", fontsize=11)
    ax[0, j].set_ylim(0, 100); ax[1, j].set_ylim(0, 100)
    ax[1, j].set_xlabel("training games (thousands)")
    for a in ax[:, j]:
        a.grid(axis="y", color="#ddd", lw=0.6)
ax[0, 0].set_ylabel("success % (line: training games;\ndots: validation words)")
ax[1, 0].set_ylabel("rushed guesses %\n(guess with > 1 word left)")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.975))
fig.suptitle(f"Training curves, {algo.upper()}, no hints, {FEAT} (run {Path(res).name}) (mean of 3 seeds; band = min to max)",
             y=1.0, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=160, bbox_inches="tight")
print("wrote", out)

"""Episode statistics -> the evaluation metrics:

* free-riding is measured RELATIVELY: the less active player's share of the team's
  questions ('min_q_share'); an episode is 'free-ridden' if the team succeeds, asked at
  least 3 questions, and the less active player asked < 20% of them.  A balanced 7/7
  team is therefore never flagged.  An absolute rule is also kept as
  'free_ride_abs' for comparison.
* the headline comparison is not free-riding alone (H1 is nearly guaranteed under the
  individual reward) but team success, cost per success, and sharing.
"""
from __future__ import annotations

import numpy as np


def summarize(st: dict[str, np.ndarray], budget_q: int, lazy_threshold: float = 0.2) -> dict[str, float]:
    succ = st["success"] > 0.5
    n_ask = st["n_ask"]
    tot_q = n_ask.sum(1)
    min_share = np.where(tot_q > 0, n_ask.min(1) / np.maximum(tot_q, 1), np.nan)
    free_rel = succ & (tot_q >= 3) & (min_share < lazy_threshold)
    unused = budget_q - n_ask
    free_abs = succ & (((unused[:, 0] >= 2) & (n_ask[:, 1] >= 3)) | ((unused[:, 1] >= 2) & (n_ask[:, 0] >= 3)))
    total_cost = st["cost"].sum(1)
    n_share = st["n_share"].sum(1)
    qs = st["qscore"]
    qs_tot = qs.sum(1)
    out = {
        "success": succ.mean(),
        "timeout": st["timeout"].mean(),
        "log2C_guess": np.nanmean(st["log2C_guess"]) if np.isfinite(st["log2C_guess"]).any() else np.nan,
        "log2C_team_end": st["log2C_team_end"].mean(),
        "free_ride_rel": free_rel.mean(),
        "free_ride_abs": free_abs.mean(),
        "min_q_share": np.nanmean(min_share),
        "min_qscore_share": np.nanmean(np.where(qs_tot > 0, qs.min(1) / np.maximum(qs_tot, 1e-9), np.nan)),
        "questions_per_ep": tot_q.mean(),
        "tokens_per_ep": st["tok_used"].sum(1).mean(),
        "shares_per_ep": n_share.mean(),
        "useful_share_frac": st["useful_share"].sum() / max(n_share.sum(), 1),
        "summaries_per_ep": st["n_summary"].sum(1).mean() if "n_summary" in st else 0.0,
        "useful_summary_frac": (st["useful_summary"].sum() / max(st["n_summary"].sum(), 1)) if "n_summary" in st else 0.0,
        "dup_ask_rate": st["dup_ask"].sum() / max(tot_q.sum(), 1),
        "cost_per_success": total_cost.sum() / max(succ.sum(), 1),
        "guess_by_starter": np.mean(st["guesser"][st["guesser"] >= 0] == st["starter"][st["guesser"] >= 0])
        if (st["guesser"] >= 0).any() else np.nan,
        "steps": st["steps"].mean(),
        # H4 "rushed guesses": how many words were still possible for the guesser when it guessed
        "words_left_at_guess": float(np.nanmean(2.0 ** st["log2C_guess"])) if np.isfinite(st["log2C_guess"]).any() else np.nan,
        "rushed_guess_rate": float(np.mean(st["log2C_guess"][np.isfinite(st["log2C_guess"])] > 1e-6))
        if np.isfinite(st["log2C_guess"]).any() else np.nan,
        "guess_rate": float(np.isfinite(st["log2C_guess"]).mean()),
        "return_p0": st["ret"][:, 0].mean(),
        "return_p1": st["ret"][:, 1].mean(),
    }
    return {k: float(v) for k, v in out.items()}


def bootstrap_ci(x, n_boot: int = 2000, seed: int = 0, ci: float = 0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(x.mean()), float(lo), float(hi)

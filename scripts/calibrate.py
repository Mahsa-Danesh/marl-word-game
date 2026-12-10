#!/usr/bin/env python
"""Week-1 pilot: calibrate budgets with the reference policies (no learning involved).

For each budget B_q it reports the success of random / solo_greedy / rule_team and the
oracle-aware bound (solo budget and pooled team budget), plus token statistics so you can
check that asking + sharing fit into B_t = 12 * B_q (token-budget check).

Calibration targets:
  high (B_q=14): solo success close to the rule-based team
  medium (B_q=9): solo possible but unreliable; team clearly better
  low (B_q=6):   solo success <= 10%, team needs near-perfect splits

  python scripts/calibrate.py --table data/table_qwen7b.npz --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.baselines import POLICIES, oracle_bound, run_policy  # noqa: E402
from marl_wordgame.config import EnvConfig, reward_preset  # noqa: E402
from marl_wordgame.data import load_table, split_targets  # noqa: E402
from marl_wordgame.env import WordGameEnv  # noqa: E402
from marl_wordgame.metrics import summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="synthetic")
    ap.add_argument("--n-words", type=int, default=None)
    ap.add_argument("--budgets", default="4,5,6,7,8,9,10,12,14,16,18,20")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--kappa-q", type=float, default=0.05)
    ap.add_argument("--kappa-t", type=float, default=0.002)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/setup/calibration.json")
    a = ap.parse_args()

    table = load_table(a.table, None, a.n_words)
    sp = split_targets(table.n_words)
    print(f"{table.n_questions} questions x {table.n_words} words; question tokens: mean "
          f"{table.q_tokens.mean():.1f}, max {table.q_tokens.max()}; log2 N = {np.log2(table.n_words):.2f}")
    yes = table.answers.mean(1)
    print(f"yes-fraction of questions over the dictionary: median {np.median(yes):.2f}, "
          f"best |p-0.5| = {np.abs(yes - 0.5).min():.3f}")
    # Can the question bank tell every word apart?  Words with identical answers to ALL
    # questions can never be separated; the team then has to guess among them.
    _, inv, counts = np.unique(table.answers.T, axis=0, return_inverse=True, return_counts=True)
    group = counts[inv.ravel()]
    print(f"distinguishable words: {(group == 1).mean():.1%} unique; largest group of identical-answer words: "
          f"{counts.max()}; expected success if the team narrows down to its group and guesses: {np.mean(1 / group):.3f}")
    for g in np.nonzero(counts > 1)[0][np.argsort(-counts[counts > 1])][:5]:
        print("   identical answers:", ", ".join(table.words[i] for i in np.nonzero(inv.ravel() == g)[0][:8]))
    rng = np.random.default_rng(0)
    out = []
    hdr = f"{'Bq':>3} | {'random':>7} {'solo':>7} {'team':>7} {'or_solo':>7} {'or_team':>7} | team: q/ep share/ep tok_used/budget  solo log2C_end"
    print(hdr)
    print("-" * len(hdr))
    for bq in [int(x) for x in a.budgets.split(",")]:
        cfg = EnvConfig(budget_q=bq, max_slots=max(20, bq), kappa_q=a.kappa_q, kappa_t=a.kappa_t)
        tg = torch.as_tensor(rng.choice(sp["train"], a.episodes), device=a.device)
        st0 = torch.as_tensor(np.arange(a.episodes) % 2, device=a.device)
        row = {"budget_q": bq}
        for name, pol in POLICIES.items():
            env = WordGameEnv(table, cfg, reward_preset("A"), a.episodes, sp["train"], a.device, seed=1)
            s = summarize(run_policy(env, pol, tg, st0), bq)
            row[name] = s
        row["oracle_solo"] = float(oracle_bound(env, tg, bq)["success"].mean())
        row["oracle_team"] = float(oracle_bound(env, tg, 2 * bq)["success"].mean())
        rt = row["rule_team"]
        print(f"{bq:>3} | {row['random']['success']:7.3f} {row['solo_greedy']['success']:7.3f} {rt['success']:7.3f} "
              f"{row['oracle_solo']:7.3f} {row['oracle_team']:7.3f} | {rt['questions_per_ep']:5.1f} "
              f"{rt['shares_per_ep']:6.1f} {rt['tokens_per_ep'] / (2 * cfg.budget_t):10.2f}"
              f"  {row['solo_greedy']['log2C_team_end']:6.2f}")
        out.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

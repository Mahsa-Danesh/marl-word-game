#!/usr/bin/env python
"""Reference players (to anchor what "good" means).

  random       a uniformly random allowed action, both players
  solo_greedy  player 0 asks the best-splitting of its 8 offered questions (it SEES the 'yes for how many of
               my words' numbers), guesses from the <=10 list; player 1 always passes
  rule_team    both players do that and share every answer that narrowed their words
  oracle_bound one central mind with the pooled budget and full knowledge, best question of the whole bank

The rules act the same under every reward, so success / sharing are reward-independent; the rewards each
player COLLECTS differ, and are reported for every reward setting. Budgets 7 / 10 / 14; training, validation
and test words.

  python scripts/v2_reference.py --table data/table_qwen7b.npz --out results/study1_main/reference_players.json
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

REWARDS = ["A", "B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/table_qwen7b.npz")
    ap.add_argument("--budgets", default="7,10,14")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/study1_main/reference_players.json")
    a = ap.parse_args()
    t = load_table(a.table)
    sp = split_targets(t.n_words)
    rows = []
    for b in [int(x) for x in a.budgets.split(",")]:
        cfg = EnvConfig(budget_q=b)
        for split in ("train", "val", "test"):
            words = sp[split]
            rng = np.random.default_rng(0)
            tg = torch.as_tensor(rng.choice(words, a.episodes), device=a.device)
            st0 = torch.as_tensor(np.arange(a.episodes) % 2, device=a.device)
            for name, pol in POLICIES.items():
                row = {"policy": name, "budget": b, "words": split}
                for r in REWARDS:           # same seed -> same games; only the collected rewards differ
                    env = WordGameEnv(t, cfg, reward_preset(r), a.episodes, words, a.device, seed=1)
                    s = summarize(run_policy(env, pol, tg, st0), b)
                    if r == "A":
                        row.update({k: s[k] for k in ("success", "free_ride_rel", "min_q_share", "shares_per_ep",
                                                       "questions_per_ep", "cost_per_success", "words_left_at_guess",
                                                       "rushed_guess_rate")})
                    row[f"return_{r}"] = (s["return_p0"] + s["return_p1"]) / 2
                rows.append(row)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            env = WordGameEnv(t, cfg, reward_preset("A"), 10, words, a.device)
            rows.append({"policy": "oracle_bound", "budget": b, "words": split,
                         "success": float(oracle_bound(env, tg, 2 * b)["success"].mean())})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

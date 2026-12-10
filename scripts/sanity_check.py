#!/usr/bin/env python
"""MAPPO sanity check on a tiny cooperative communication task with KNOWN optimal behaviour
(MAPPO is first verified on a simple cooperative communication task).

Task (built from the same environment and trainer as the main study):
  * 16 words, 4 questions that each split the dictionary exactly in half (the bits of the index)
  * each player has 2 questions; a guess is only allowed when the player's space has exactly 1 word
  * so neither player can win alone: the team must ask DIFFERENT questions and SHARE the answers

Known answers:
  * optimal team policy: 100% success        * with communication disabled: 0% (impossible)
  * random valid policy: low

  python scripts/sanity_check.py --device cpu          # ~5-10 min on a laptop CPU
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.baselines import random_policy, run_policy  # noqa: E402
from marl_wordgame.config import EnvConfig, RunConfig, TrainConfig, reward_preset  # noqa: E402
from marl_wordgame.data import Table  # noqa: E402
from marl_wordgame.env import WordGameEnv  # noqa: E402
from marl_wordgame.mappo import Trainer  # noqa: E402
from marl_wordgame.metrics import summarize  # noqa: E402


def tiny_table(n_bits: int = 4) -> Table:
    n = 2 ** n_bits
    ans = np.array([[(w >> b) & 1 for w in range(n)] for b in range(n_bits)], dtype=bool)
    return Table([f"w{i}" for i in range(n)], [f"Is bit {b} set?" for b in range(n_bits)], ans,
                 np.full(n_bits, 4), None, None, meta={"oracle": "sanity-bits"})


def env_cfg(share: bool) -> EnvConfig:
    # horizon 5*B_q = 10 steps: ask, ask, ask, ask, share, share, guess fits with room to spare
    return EnvConfig(budget_q=2, tokens_per_q=12, horizon_mult=5, n_candidates=4, max_slots=4, display_k=1,
                     candidate_mode="random", allow_share=share, kappa_q=0.05, kappa_t=0.002)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--out", default="results/setup/sanity")
    a = ap.parse_args()
    table = tiny_table()
    out = Path(a.out)
    res = {}
    for share in (True, False):
        name = "with_communication" if share else "no_communication"
        cfg = RunConfig(env_cfg(share), reward_preset("A"),
                        TrainConfig(feature_mode="id", n_envs=a.n_envs, iterations=a.iterations, eval_every=25,
                                    eval_episodes=1000, device=a.device, out_dir=str(out / name), seed=0))
        # random reference on the same task
        env = WordGameEnv(table, cfg.env, cfg.reward, 2000, np.arange(table.n_words), a.device, seed=1)
        rnd = summarize(run_policy(env, random_policy), 2)["success"]
        tr = Trainer(cfg, table)
        tr.splits = {k: np.arange(table.n_words) for k in ("train", "val", "test")}   # tiny task: all words
        tr.env = WordGameEnv(table, cfg.env, cfg.reward, a.n_envs, tr.splits["train"], tr.device, seed=0)
        r = tr.train(log_every=25)
        res[name] = {"random_success": rnd, "learned_success": r["test"]["success"],
                     "learned_success_greedy": r["test_greedy"]["success"], "shares_per_ep": r["test"]["shares_per_ep"],
                     "dup_ask_rate": r["test"]["dup_ask_rate"]}
        print(f"{name}: random {rnd:.3f} -> learned {r['test']['success']:.3f} "
              f"(greedy {r['test_greedy']['success']:.3f}), shares/ep {r['test']['shares_per_ep']:.2f}")
    expect = {"with_communication": "close to 1.0 (optimum)", "no_communication": "0.0 (impossible without sharing)"}
    res["expected"] = expect
    (out / "sanity.json").write_text(json.dumps(res, indent=2))
    ok = res["with_communication"]["learned_success"] > 0.9 and res["no_communication"]["learned_success"] < 0.05
    print("SANITY CHECK", "PASSED" if ok else "FAILED", "| expected:", expect)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Week-1 training benchmark: how long does one PPO iteration take, and does the grid fit?

  python scripts/benchmark.py --table data/table_qwen7b.npz --embed data/qemb_qwen05b.npz --budget 14

Decision triggers (write the outcome in your log / report):
  * projected 'core' grid (18 runs) > 4 days on 2 GPUs  -> reduce --iterations or --n-envs,
    or use --n-words 500 (smaller fallback), or --no-recurrent.
  * one iteration > 10 s at n_envs=1024                  -> drop to --feature-mode id for the grid
                                                           and keep 'llm' only for the ablation.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train import build_parser, config_from_args  # noqa: E402
from marl_wordgame.data import load_table  # noqa: E402
from marl_wordgame.mappo import Trainer  # noqa: E402


def main():
    p = build_parser()
    p.add_argument("--bench-iters", type=int, default=5)
    p.add_argument("--concurrent", type=int, default=6, help="runs in parallel across both GPUs")
    a = p.parse_args()
    a.out = "runs/_benchmark"
    cfg = config_from_args(a)
    tr = Trainer(cfg, load_table(a.table, a.embed, a.n_words))
    tr.rollout()  # warm-up
    t0 = time.time()
    for _ in range(a.bench_iters):
        tr0 = time.time()
        buf, _ = tr.rollout()
        t_roll = time.time() - tr0
        tr.update(buf, 0.01)
    it = (time.time() - t0) / a.bench_iters
    ev0 = time.time()
    tr.evaluate("val")
    t_eval = time.time() - ev0
    per_run = (a.iterations * it + a.iterations / a.eval_every * t_eval) / 3600
    print(f"device {tr.device}  n_envs {a.n_envs}  budget {a.budget}")
    print(f"  one iteration: {it:.2f} s (rollout {t_roll:.2f} s)  = {a.n_envs / it:,.0f} episodes/s")
    print(f"  one run of {a.iterations} iterations ({a.iterations * a.n_envs / 1e6:.2f}M episodes): {per_run:.2f} h (alone on a GPU)")
    for name, n in [("pilot", 4), ("core", 18), ("medium", 9), ("controls", 18), ("ablations", 22)]:
        print(f"  grid {name:9s} ({n:2d} runs, {a.concurrent} in parallel, ~1.5x slowdown when sharing): "
              f"{n * per_run * 1.5 / a.concurrent:.1f} h")


if __name__ == "__main__":
    main()

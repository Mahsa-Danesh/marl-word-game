#!/usr/bin/env python
"""Record test games as transcripts, from a trained checkpoint or from the UNTRAINED network (the state
at the very start of training). Same game, oracle table and observation as training.

  python scripts/record_games.py --budget 10 --reward A --n 30 --out untrained_b10.txt
  python scripts/record_games.py --checkpoint runs_llm/v2_main/mappo_A_b14_s0/best.pt ... (same flags as that run)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train import build_parser, config_from_args  # noqa: E402
from marl_wordgame.data import load_table  # noqa: E402
from marl_wordgame.mappo import Trainer  # noqa: E402


def main():
    p = build_parser()
    p.add_argument("--checkpoint", default=None, help="trained network; omit for the untrained network")
    p.add_argument("--n", type=int, default=30, help="number of test games to record")
    a = p.parse_args()
    a.n_envs = 8
    cfg = config_from_args(a)
    cfg.train.out_dir = str(Path(a.out).parent / "_record_tmp")
    table = load_table(a.table, a.embed, a.n_words, drop_pattern=a.drop_questions)
    tr = Trainer(cfg, table)
    if a.checkpoint:
        tr.load(a.checkpoint)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(tr.transcripts(n=a.n))
    (Path(a.out).with_suffix(".config.json")).write_text(json.dumps(cfg.to_dict(), indent=1))
    print(f"saved {a.n} games to {a.out} ({'trained: ' + a.checkpoint if a.checkpoint else 'UNTRAINED network'})")


if __name__ == "__main__":
    main()

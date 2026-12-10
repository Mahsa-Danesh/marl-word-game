#!/usr/bin/env python
"""Turn the PLAYER's own LLM answers into its answer model: the player's LLM (e.g. Qwen2.5-1.5B) answered
every question about every word (build_answer_table.py with --oracle <player model>). Its yes/no margin is
the player's belief about the answer. We report how often the player's LLM agrees with the game's oracle
(7B) and save the margins in the answer-model format used by pure mode.

  python scripts/player_answer_model.py --player-table data/table_v2_player15b.npz --oracle-table data/table_v2.npz \
      --out data/am_15b_prompt.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from marl_wordgame.data import Table, split_targets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player-table", required=True)
    ap.add_argument("--oracle-table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o = Table.load(a.oracle_table)
    p = Table.load(a.player_table)
    qi = {q: i for i, q in enumerate(p.questions)}
    wi = {w: i for i, w in enumerate(p.words)}
    rows = [qi[q] for q in o.questions]
    cols = [wi[w] for w in o.words]
    margin = p.margin[np.ix_(rows, cols)]
    pred = margin > 0
    sp = split_targets(o.n_words)
    rep = {"feature": "prompt", "player_table": a.player_table}
    for name, idx in sp.items():
        A, P = o.answers[:, idx], pred[:, idx]
        rep[f"{name}_accuracy"] = float((A == P).mean())
        rep[f"{name}_balanced_accuracy"] = float(0.5 * ((P[A]).mean() + (~P[~A]).mean()))
    print(json.dumps(rep))
    np.savez_compressed(a.out, logits=margin.astype(np.float32), words=np.array(o.words, dtype=object),
                        questions=np.array(o.questions, dtype=object), report=json.dumps(rep),
                        qvec=np.zeros((o.n_questions, 1), np.float32), wvec=np.zeros((o.n_words, 1), np.float32),
                        bq=np.zeros(o.n_questions, np.float32))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

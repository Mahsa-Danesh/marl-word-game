#!/usr/bin/env python
"""Turn recorded games (transcripts.txt of a run, or scripts/record_games.py output) into the replay page
demo/game_replay.html (one button per game).

The transcript gives the actions; the oracle table gives every answer and the words each player can still
rule in after every step (|C_i| and the list once <= 10 words are left), exactly as the game computes them.

  python scripts/make_replay.py --game "Teamwork|what to look for|source text|path/to/transcripts.txt|moose" --game ...
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def one_game(transcript, word, table):
    z = np.load(ROOT / table, allow_pickle=True)
    W, Q, A, T = list(z["words"]), list(z["questions"]), z["answers"].astype(bool), z["q_tokens"]
    tpath = Path(transcript)
    cfg_path = tpath.parent / "results.json"
    cfg = (json.loads(cfg_path.read_text())["config"] if cfg_path.exists()
           else json.loads(tpath.with_suffix(".config.json").read_text()))
    budget = cfg["env"]["budget_q"]
    blk = [b for b in tpath.read_text().split("=== episode") if f"hidden word = '{word}'" in b][0].strip().split("\n")
    w, N = W.index(word), len(W)
    own = [np.ones(N, bool), np.ones(N, bool)]
    recv = [np.ones(N, bool), np.ones(N, bool)]
    steps = []
    for line in blk[1:-1]:
        line = line.strip()
        p, kind = int(line[1]), line.split()[1]
        m = re.search(r"'(.*)'", line)
        s = {"p": p, "kind": kind}
        if kind in ("ASK", "SHARE"):
            qi = Q.index(m[1])
            ans = bool(A[qi, w])
            s.update(q=m[1], ans=ans, tok=int(T[qi]) + (kind == "SHARE"))
            if kind == "ASK":
                own[p] &= A[qi] == ans
            else:
                recv[1 - p] &= A[qi] == ans
        elif kind == "GUESS":
            s.update(guess=m[1], correct="CORRECT" in line)
        for i in (0, 1):
            C = own[i] & recv[i]
            s[f"c{i}"] = int(C.sum())
            s[f"list{i}"] = [W[j] for j in np.where(C)[0]] if C.sum() <= 10 else None
        steps.append(s)
    rets = [float(x) for x in re.search(r"returns=\[([^\]]*)\]", blk[-1])[1].split(",")]
    return {"word": word, "n_words": N, "budget_q": budget, "budget_t": cfg["env"]["tokens_per_q"] * budget,
            "reward": cfg["reward"]["name"], "algo": cfg["train"]["algo"].upper(),
            "starter": int(re.search(r"starter = P(\d)", blk[0])[1]), "returns": [round(r, 2) for r in rets],
            "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", action="append", required=True, help="label|description|source|transcript|word")
    ap.add_argument("--table", default="data/table_qwen7b.npz")
    ap.add_argument("--page", default="demo/game_replay.html")
    a = ap.parse_args()
    games = []
    for spec in a.game:
        label, desc, source, transcript, word = spec.split("|")
        g = one_game(transcript, word, a.table)
        g.update(label=label, desc=desc, source=source)
        games.append(g)
        print(f"{label}: {word!r}, {len(g['steps'])} steps, success {g['steps'][-1].get('correct')}, returns {g['returns']}")
    page = ROOT / a.page
    new = "/*GAME*/" + json.dumps(games) + "/*ENDGAME*/"
    page.write_text(re.sub(r"/\*GAME\*/.*?/\*ENDGAME\*/", lambda _: new, page.read_text(), flags=re.S))
    print(f"wrote {page}")


if __name__ == "__main__":
    main()

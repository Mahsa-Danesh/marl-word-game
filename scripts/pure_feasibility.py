#!/usr/bin/env python
"""Can PURE mode be won at all? A scripted 'best strategy' team with the players' own answer model:
ask the question with the highest expected information under my belief, share every answer, name the most
likely word when my belief in it exceeds --threshold (or when I am out of questions).

Reports success on training / test words for each answer model, budget and dictionary size, plus the
reference with a PERFECT answer model (= knowing the oracle's table). If even this scripted team rarely
wins, RL agents in pure mode will not learn either.

  python scripts/pure_feasibility.py --table data/table_v2.npz --answer-models data/am_05b_llm.npz data/am_05b_id.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.config import EnvConfig, reward_preset  # noqa: E402
from marl_wordgame.data import Table, load_table, split_targets  # noqa: E402
from marl_wordgame.env import WordGameEnv  # noqa: E402


@torch.no_grad()
def play(table, logits, budget, words, thr, device, n=2000, eps=0.0):
    if eps > 0:     # error-tolerant reading of the answer model
        p = eps + (1 - 2 * eps) / (1 + np.exp(-logits))
        logits = np.log(p / (1 - p))
    env = WordGameEnv(table, EnvConfig(budget_q=budget, pure=True, tokens_per_q=1000, share_mode="pairs"),
                      reward_preset("A"), n, words, device, seed=1, answer_model={"logits": logits.astype(np.float32)})
    obs = env.reset()
    M, S = env.M, env.S
    while not bool(env.done.all()):
        gain = obs["ask_gain"].masked_fill(~obs["mask"][:, :M], -1)
        top = obs["belief"].max(-1)
        a = gain.argmax(-1)
        sv = obs["mask"][:, M:M + S]
        a = torch.where(sv.any(1), M + sv.float().argmax(1), a)
        go = (top.values.exp() > thr) | ~obs["mask"][:, :M].any(1)
        a = torch.where(go, env.off_guess + top.indices, a)
        obs, _, _, _ = env.step(a)
    return float(env.st["success"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--answer-models", nargs="*", default=[])
    ap.add_argument("--budgets", default="7,10,14")
    ap.add_argument("--n-words", default="1000,256", help="dictionary sizes to try")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--eps", default="0,0.1", help="error tolerance of the belief")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/study4_less_help/pure_feasibility.json")
    a = ap.parse_args()
    full = load_table(a.table)
    rows = []
    for nw in [int(x) for x in a.n_words.split(",")]:
        t = full if nw >= full.n_words else full.subset_words(nw)
        keep = [full.words.index(w) for w in t.words]
        qkeep = [full.questions.index(q) for q in t.questions]
        sp = split_targets(t.n_words)
        models = {"PERFECT (oracle table)": np.where(t.answers, 6.0, -6.0)}
        for f in a.answer_models:
            z = np.load(f, allow_pickle=True)
            models[Path(f).stem] = z["logits"][np.ix_(qkeep, keep)]
        for name, L in models.items():
            for eps in [float(x) for x in a.eps.split(",")]:
                if name.startswith("PERFECT") and eps > 0:
                    continue
                for b in [int(x) for x in a.budgets.split(",")]:
                    r = {"dictionary": t.n_words, "answer_model": name, "eps": eps, "budget": b}
                    for split in ("train", "test"):
                        r[f"success_{split}_words"] = play(t, L, b, sp[split], a.threshold, a.device)
                    rows.append(r)
                    print(json.dumps(r), flush=True)
    for f in a.answer_models:
        z = np.load(f, allow_pickle=True)
        print(Path(f).stem, json.loads(str(z["report"])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

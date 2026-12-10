#!/usr/bin/env python
"""Train one run (one reward condition x one budget x one seed).

Examples
  # smoke test on CPU with the synthetic table (no LLM needed)
  python scripts/train.py --table synthetic --feature-mode id --device cpu --n-envs 128 --iterations 20

  # real run on a 4090 with the oracle table and frozen-LLM question features
  python scripts/train.py --table data/table_qwen7b.npz --embed data/qemb_qwen05b.npz \
      --reward A --budget 14 --seed 0 --out runs/main/A_b14_s0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marl_wordgame.config import EnvConfig, RunConfig, TrainConfig, reward_preset  # noqa: E402
from marl_wordgame.data import load_table  # noqa: E402
from marl_wordgame.mappo import Trainer  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--table", default="synthetic")
    p.add_argument("--embed", default=None)
    p.add_argument("--n-words", type=int, default=None, help="use a random subset of the dictionary")
    p.add_argument("--question-split", default=None, help="json with train/test question texts")
    p.add_argument("--labels", default=None, help="summary label table .npz (or 'synthetic')")
    p.add_argument("--label-split", default=None, help="json with train/test labels")
    p.add_argument("--init-from", default=None, help="checkpoint (best.pt) to warm-start from")
    p.add_argument("--pure", action="store_true", help="pure mode: no menu, no helper numbers, named guesses")
    p.add_argument("--word-embed", default=None, help="frozen-LLM embeddings of the dictionary words")
    p.add_argument("--summarizer", default=None, help="HF model that writes summaries live (pure mode), or 'fake'")
    p.add_argument("--aux-guess", type=float, default=0.5, help="pure mode: weight of the training-only guess loss")
    p.add_argument("--answer-model", default=None, help="pure mode: the players' own answer model (.npz)")
    p.add_argument("--label-embed", default=None, help="frozen-LLM embeddings of the labels")
    p.add_argument("--share-mode", default="pairs", choices=["pairs", "summaries", "both"])
    p.add_argument("--n-summary", type=int, default=8)
    p.add_argument("--summary-cover", type=float, default=1.0)
    p.add_argument("--hide-split", action="store_true", help="hide |C_i|, displayed words and split statistics")
    p.add_argument("--no-hints", action="store_true", help="phase-1 v2: remove the oracle split hints only")
    p.add_argument("--n-candidates", type=int, default=8)
    p.add_argument("--drop-questions", default=None, help="regex: remove matching questions (robustness check)")
    p.add_argument("--reward", default="A", help="A | B | C | D | E | B_qonly | ... | C@0.25")
    p.add_argument("--nu", type=float, default=None)
    p.add_argument("--budget", type=int, default=14)
    p.add_argument("--kappa-q", type=float, default=0.05)
    p.add_argument("--kappa-t", type=float, default=0.002)
    p.add_argument("--tokens-per-q", type=int, default=12)
    p.add_argument("--no-share", action="store_true")
    p.add_argument("--candidate-mode", default="informative")
    p.add_argument("--algo", default="mappo", choices=["mappo", "ippo"])
    p.add_argument("--feature-mode", default="llm", choices=["llm", "id", "none"])
    p.add_argument("--no-recurrent", action="store_true")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--n-envs", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="runs/debug")
    return p


def config_from_args(a) -> RunConfig:
    # pure mode: no hidden token cap (players cannot see tokens); every token still costs kappa_t in the reward
    env = EnvConfig(budget_q=a.budget, kappa_q=a.kappa_q, kappa_t=a.kappa_t,
                    tokens_per_q=1000 if a.pure else a.tokens_per_q,
                    allow_share=not a.no_share, candidate_mode=a.candidate_mode, share_mode=a.share_mode,
                    n_summary=a.n_summary, summary_cover=a.summary_cover, hide_split=a.hide_split, no_hints=a.no_hints, pure=a.pure, n_candidates=a.n_candidates,
                    max_slots=max(20, a.budget))
    rew = reward_preset(a.reward, **({"nu": a.nu} if a.nu is not None else {}))
    tr = TrainConfig(algo=a.algo, feature_mode=a.feature_mode, recurrent=not a.no_recurrent, hidden=a.hidden,
                     n_envs=a.n_envs, iterations=a.iterations, lr_actor=a.lr_actor, ent_coef=a.ent_coef,
                     eval_every=a.eval_every, eval_episodes=a.eval_episodes, seed=a.seed, device=a.device,
                     table=a.table, embed=a.embed, n_words=a.n_words, out_dir=a.out,
                     question_split=a.question_split, labels=a.labels, label_embed=a.label_embed,
                     init_from=a.init_from, label_split=a.label_split, word_embed=a.word_embed,
                     summarizer=a.summarizer, aux_guess=a.aux_guess, answer_model=a.answer_model)
    return RunConfig(env, rew, tr)


def main():
    a = build_parser().parse_args()
    cfg = config_from_args(a)
    table = load_table(a.table, a.embed, a.n_words, drop_pattern=a.drop_questions)
    print(f"table: {table.n_questions} questions x {table.n_words} words ({table.meta.get('oracle')})")
    res = Trainer(cfg, table).train()
    t = res["test"]
    print(f"TEST success {t['success']:.3f}  free_ride_rel {t['free_ride_rel']:.3f}  "
          f"min_q_share {t['min_q_share']:.2f}  shares/ep {t['shares_per_ep']:.2f}  cost/succ {t['cost_per_success']:.2f}")


if __name__ == "__main__":
    main()

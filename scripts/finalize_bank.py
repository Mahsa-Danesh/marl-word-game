#!/usr/bin/env python
"""Turn a raw answer table (large, partly LLM-proposed bank) into a clean final bank + question split.

Removes, in order:
  1. spelling / word-form questions (the oracle is unreliable on them: 53% hand-label agreement)
  2. degenerate questions: 'yes' for < 1% or > 99% of the words
  3. low-confidence questions: the oracle is unsure (|logit(Yes) - logit(No)| < --min-margin) on more than
     --max-unsure of the words
  4. functional duplicates: questions whose answers differ from an already-kept question on fewer than
     --min-diff of the words (e.g. "Is it alive?" vs "Is it a living thing?")
Then splits the kept questions into training / unseen-test questions (stratified by how balanced they
are, so both sets contain broad and narrow questions).

  python scripts/finalize_bank.py --table data/table_v2_raw.npz --out data/table_v2.npz \
      --split data/question_split_v2.json --target 1000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from marl_wordgame.data import Table  # noqa: E402

SPELLING = re.compile(r"letter|spell|syllable|vowel|rhyme|\bthe word\b|\bwords?\b.*\b(start|end|contain)"
                      r"|[\"'][a-z][\"']", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--min-yes", type=float, default=0.005)
    ap.add_argument("--min-margin", type=float, default=1.0)
    ap.add_argument("--max-unsure", type=float, default=0.3)
    ap.add_argument("--min-diff", type=float, default=0.02)
    ap.add_argument("--target", type=int, default=None, help="keep at most this many (most balanced first)")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = Table.load(a.table)
    Q, N = t.answers.shape
    report = {"raw": Q}
    keep = np.array([not SPELLING.search(q) for q in t.questions])
    report["after_spelling"] = int(keep.sum())
    yes = t.answers.mean(1)
    keep &= (yes >= a.min_yes) & (yes <= 1 - a.min_yes)
    report["after_degenerate"] = int(keep.sum())
    if t.margin is not None:
        unsure = (np.abs(t.margin) < a.min_margin).mean(1)
        keep &= unsure <= a.max_unsure
    report["after_confidence"] = int(keep.sum())
    # functional duplicates: greedy, most balanced questions first
    order = [i for i in np.argsort(np.abs(yes - 0.5)) if keep[i]]
    kept: list[int] = []
    A = t.answers
    for i in order:
        if kept:
            diff = (A[kept] != A[i]).mean(1)
            if diff.min() < a.min_diff or (1 - diff).min() < a.min_diff:   # same or complementary answers
                continue
        kept.append(i)
        if a.target and len(kept) >= a.target:
            break
    report["after_duplicates"] = len(kept)
    kept = sorted(kept)
    final = Table(t.words, [t.questions[i] for i in kept], A[kept], t.q_tokens[kept],
                  None if t.margin is None else t.margin[kept], meta={**t.meta, "finalize": vars(a), "report": report})
    final.save(a.out)
    # stratified split by balance
    rng = np.random.default_rng(a.seed)
    bal = np.abs(final.answers.mean(1) - 0.5)
    strata = np.digitize(bal, np.quantile(bal, [0.25, 0.5, 0.75]))
    test = []
    for s_ in np.unique(strata):
        idx = np.nonzero(strata == s_)[0]
        test += list(rng.choice(idx, int(round(a.test_frac * len(idx))), replace=False))
    test = set(int(i) for i in test)
    split = {"train": [q for i, q in enumerate(final.questions) if i not in test],
             "test": [q for i, q in enumerate(final.questions) if i in test]}
    Path(a.split).write_text(json.dumps(split, indent=1))
    fy = final.answers.mean(1)
    _, counts = np.unique(final.answers.T, axis=0, return_counts=True)
    print(json.dumps(report))
    print(f"final bank: {final.n_questions} questions; median yes-fraction {np.median(fy):.3f}; "
          f"questions splitting 20-80%: {((fy > 0.2) & (fy < 0.8)).sum()}; words distinguishable: "
          f"{(counts == 1).sum() / N:.1%} unique patterns")
    print(f"split: {len(split['train'])} training / {len(split['test'])} unseen test questions -> {a.split}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Clean the summary-label bank and split it into training / unseen labels.

1. junk: run-together words ("somethingsweet"), tautologies ("edible or non-edible"), labels that fit
   almost every word (> --max-yes) or almost none, labels longer than 5 words
2. text near-duplicates: "living thing" / "living things" (plural), "a pet" / "pet"
3. meaning near-duplicates: labels whose word sets overlap with Jaccard similarity >= --min-jaccard
   ("living thing" / "something alive" / "living organism"); the shortest, seed label is kept
4. 70/30 split stratified by how many words a label fits

  python scripts/clean_labels.py --labels data/labels_v1.npz --out data/labels_v2.npz --split data/label_split_v2.json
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

SEED_FILE_MARK = 59     # the first 59 labels of data/labels.txt are the hand-written seed labels


def norm(label: str) -> str:
    w = [re.sub(r"(ies)$", "y", x) if len(x) > 4 else x for x in label.lower().split()]
    w = [x[:-1] if len(x) > 3 and x.endswith("s") and not x.endswith("ss") else x for x in w]
    w = [x for x in w if x not in ("a", "an", "the")]
    return " ".join(w)


def is_junk(label: str) -> bool:
    words = label.split()
    if any(len(x) > 13 for x in words):                        # run-together words
        return True
    if re.search(r"\b(\w+) or non-?\1\b", label) or re.search(r"or non|or not\b| vs\.? |\bor man-made", label):
        return True                                            # tautologies / contradictions
    if re.search(r"starts? with|letter|'[a-z]\b|\bwith an? '", label):   # spelling (unreliable oracle)
        return True
    return len(words) > 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seed-file", default="data/labels.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--min-jaccard", type=float, default=0.8, help="merge labels whose word sets overlap this much")
    ap.add_argument("--max-yes", type=float, default=0.85)
    ap.add_argument("--min-yes", type=float, default=0.003)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = Table.load(a.labels)
    seed_labels = set()
    if Path(a.seed_file).exists():
        seed_labels = set(l.strip() for l in Path(a.seed_file).read_text().splitlines()[:SEED_FILE_MARK])
    A = t.answers
    yes = A.mean(1)
    rep = {"in": t.n_questions}
    ok = [i for i, l in enumerate(t.questions) if not is_junk(l) and a.min_yes <= yes[i] <= a.max_yes]
    rep["after_junk_and_degenerate"] = len(ok)
    # preference order: seed labels first, then shorter labels
    ok.sort(key=lambda i: (t.questions[i] not in seed_labels, len(t.questions[i].split()), len(t.questions[i])))
    kept, seen_text, merged = [], {}, {}
    for i in ok:
        n = norm(t.questions[i])
        if n in seen_text:
            merged.setdefault(t.questions[seen_text[n]], []).append(t.questions[i])
            continue
        if kept:
            inter = (A[kept] & A[i]).sum(1)
            union = (A[kept] | A[i]).sum(1)
            jac = inter / np.maximum(union, 1)
            j = int(np.argmax(jac))
            if jac[j] >= a.min_jaccard:
                merged.setdefault(t.questions[kept[j]], []).append(t.questions[i])
                continue
        seen_text[n] = i
        kept.append(i)
    rep["after_dedup"] = len(kept)
    kept.sort()
    out = Table(t.words, [t.questions[i] for i in kept], A[kept], t.q_tokens[kept],
                None if t.margin is None else t.margin[kept], meta={**t.meta, "clean_labels": vars(a), "report": rep})
    out.save(a.out)
    rng = np.random.default_rng(a.seed)
    size = out.answers.mean(1)
    strata = np.digitize(size, np.quantile(size, [0.25, 0.5, 0.75]))
    test = set()
    for s_ in np.unique(strata):
        idx = np.nonzero(strata == s_)[0]
        test |= set(int(x) for x in rng.choice(idx, int(round(a.test_frac * len(idx))), replace=False))
    split = {"train": [l for i, l in enumerate(out.questions) if i not in test],
             "test": [l for i, l in enumerate(out.questions) if i in test]}
    Path(a.split).write_text(json.dumps(split, indent=1))
    print(json.dumps(rep))
    print("examples of merged labels:")
    for k, v in sorted(merged.items(), key=lambda kv: -len(kv[1]))[:12]:
        print(f"  kept {k!r:30} <- {v[:5]}")
    print(f"{out.n_questions} labels -> {a.out}; split {len(split['train'])} train / {len(split['test'])} unseen -> {a.split}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Oracle agreement with hand labels (~200 hand-labelled question-word pairs).

1) export:  python scripts/label_check.py --table data/table_qwen7b.npz --export results/setup/labels.csv
   -> open the CSV, fill the 'human' column with y / n (leave empty if ambiguous)
2) score:   python scripts/label_check.py --table data/table_qwen7b.npz --score results/setup/labels.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from marl_wordgame.data import Table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--export")
    ap.add_argument("--score", nargs="*")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[], help="label files whose pairs must not be repeated")
    a = ap.parse_args()
    t = Table.load(a.table)
    if a.export:
        rng = np.random.default_rng(a.seed)
        qi = {q: i for i, q in enumerate(t.questions)}
        wi = {w: i for i, w in enumerate(t.words)}
        seen = set()
        for f in a.exclude:
            seen |= {(qi[r["question"]], wi[r["word"]]) for r in csv.DictReader(open(f))}
        yes = np.array([p for p in np.argwhere(t.answers) if tuple(p) not in seen])
        no = np.array([p for p in np.argwhere(~t.answers) if tuple(p) not in seen])
        ny = min(len(yes), max(a.n // 2, a.n - len(no)))          # balanced when possible
        pick = np.concatenate([yes[rng.choice(len(yes), ny, replace=False)],
                               no[rng.choice(len(no), min(len(no), a.n - ny), replace=False)]])
        rng.shuffle(pick)
        Path(a.export).parent.mkdir(parents=True, exist_ok=True)
        with open(a.export, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["question", "word", "oracle", "margin", "human"])
            for qi, wi in pick:
                m = float(t.margin[qi, wi]) if t.margin is not None else float("nan")
                w.writerow([t.questions[qi], t.words[wi], "y" if t.answers[qi, wi] else "n", f"{m:.2f}", ""])
        blind = Path(a.export).with_name(Path(a.export).stem + "_blind.csv")
        with open(blind, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["question", "word", "human"])
            for qi, wi in pick:
                w.writerow([t.questions[qi], t.words[wi], ""])
        print(f"wrote {a.export} and {blind}: fill the 'human' column of the BLIND file with y/n "
              f"(it hides the oracle's answer so it cannot bias you)")
    if a.score:
        rows = [r for f in a.score for r in csv.DictReader(open(f)) if r["human"].strip().lower() in ("y", "n")]
        qi = {q: i for i, q in enumerate(t.questions)}
        wi = {w: i for i, w in enumerate(t.words)}
        for r in rows:  # look the oracle up in the table (works for the blind file too)
            r["oracle"] = "y" if t.answers[qi[r["question"]], wi[r["word"]]] else "n"
            if t.margin is not None:
                r["margin"] = str(t.margin[qi[r["question"]], wi[r["word"]]])
        o = np.array([r["oracle"] == "y" for r in rows])
        h = np.array([r["human"].strip().lower() == "y" for r in rows])
        acc = (o == h).mean()
        pe = o.mean() * h.mean() + (1 - o.mean()) * (1 - h.mean())
        kappa = (acc - pe) / (1 - pe)
        print(f"{len(rows)} labelled pairs: agreement {acc:.3f}, Cohen's kappa {kappa:.3f}")
        bad = [r for r in rows if (r["oracle"] == "y") != (r["human"].strip().lower() == "y")]
        print("disagreements:")
        for r in bad:
            print(f"  oracle={r['oracle']} you={r['human'].strip()}  {r['word']!r}: {r['question']}")
        mg = np.array([abs(float(r.get("margin", "nan"))) for r in rows])
        if len(rows) and np.isfinite(mg).all():
            lo = mg < np.median(mg)
            print(f"  agreement on low-confidence half {(o == h)[lo].mean():.3f}, high-confidence half {(o == h)[~lo].mean():.3f}")


if __name__ == "__main__":
    main()

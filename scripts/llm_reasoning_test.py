#!/usr/bin/env python
"""Live-reasoning test: given the facts a player has collected ("It is alive. It does not have four legs."),
can its LLM name the secret word, and how FAST is it?

For each model: secret words from the TEST split, a sensible 10-question history (answers from the game's
oracle table), and the first 3 / 6 / 10 facts as rule-based sentences. The LLM is asked for its 5 best
guesses. We report:
  top1 / top5      the secret word is the first guess / among the 5 guesses
  in_dictionary    share of guesses that are words of the game's dictionary
  consistent       share of dictionary guesses that fit ALL the facts (according to the oracle)
  ideal_top1/top5  what a perfect reasoner could reach: picking among the words that fit the facts
  timing           seconds per prompt, and the projected training time if each player "thinks" (asks its
                   LLM) about --thinks-per-game times per game

  python scripts/llm_reasoning_test.py --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct \
      Qwen/Qwen2.5-7B-Instruct --out results/study4_less_help/reasoning_test
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.data import Table, split_targets  # noqa: E402
from marl_wordgame.facts import facts_text  # noqa: E402
from marl_wordgame.llm import chat, load_model  # noqa: E402

PROMPT = ("We are playing twenty questions. Here is everything we know about a secret object:\n{facts}\n"
          "What is the object? Give your 5 best guesses, most likely first, one common noun per line, "
          "nothing else.")
SPELL = re.compile(r"[\"'][a-z][\"']|\bletter|\bspell|\bvowel|\bsyllable|\brhyme", re.I)


def histories(t: Table, words, n_q: int, rng):
    A = t.answers
    spelling = np.array([bool(SPELL.search(q)) for q in t.questions])
    out = []
    for w in words:
        C = np.ones(t.n_words, dtype=bool)
        asked = []
        for _ in range(n_q):
            p = A[:, C].mean(1)
            score = -np.abs(p - 0.5) + 0.05 * rng.random(len(p))
            score[spelling] = -9
            score[asked] = -9
            q = int(np.argmax(score))
            asked.append(q)
            C &= A[q] == A[q, w]
        out.append(asked)
    return out


def norm(word: str) -> str:
    w = re.sub(r"^[\s\-\*\d\.\)]+", "", word.strip().lower())
    w = re.sub(r"^(a|an|the)\s+", "", w).strip(" .,:;!\"'")
    return w


def to_dict(word: str, index: dict) -> int | None:
    w = norm(word)
    for cand in (w, w[:-1] if w.endswith("s") else None, w[:-2] if w.endswith("es") else None):
        if cand and cand in index:
            return index[cand]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/table_v2.npz")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n-words", type=int, default=150, help="secret words (from the test split)")
    ap.add_argument("--facts", default="3,6,10")
    ap.add_argument("--batch", type=int, default=150)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--thinks-per-game", type=float, default=2.0)
    ap.add_argument("--games-per-iteration", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--runs", type=int, default=36, help="runs in the grid, for the projection")
    ap.add_argument("--base-hours-per-run", type=float, default=0.3, help="RL time without the LLM (benchmark)")
    ap.add_argument("--out", default="results/study4_less_help/reasoning_test")
    a = ap.parse_args()
    t = Table.load(a.table)
    rng = np.random.default_rng(0)
    test_words = split_targets(t.n_words)["test"]
    words = rng.choice(test_words, min(a.n_words, len(test_words)), replace=False)
    ks = [int(k) for k in a.facts.split(",")]
    hist = histories(t, words, max(ks), rng)
    index = {w.lower(): i for i, w in enumerate(t.words)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report, examples = {}, []
    for name in a.models:
        tok, model = load_model(name, a.device)
        gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else float("nan")
        res = {"memory_GB": gb}
        secs, n_prompts = 0.0, 0
        for k in ks:
            prompts, consistent_sets = [], []
            for w, asked in zip(words, hist):
                pairs = [(t.questions[q], bool(t.answers[q, w])) for q in asked[:k]]
                prompts.append(chat(tok, PROMPT.format(facts=facts_text(pairs))))
                C = np.ones(t.n_words, dtype=bool)
                for q in asked[:k]:
                    C &= t.answers[q] == t.answers[q, w]
                consistent_sets.append(C)
            texts = []
            for s in range(0, len(prompts), a.batch):
                enc = tok(prompts[s:s + a.batch], return_tensors="pt", padding=True).to(a.device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                secs += time.time() - t0
                n_prompts += enc["input_ids"].shape[0]
                texts += [tok.decode(g, skip_special_tokens=True) for g in gen[:, enc["input_ids"].shape[1]:]]
            top1 = top5 = indict = cons = total = 0
            for w, C, txt in zip(words, consistent_sets, texts):
                guesses = [g for g in (l.strip() for l in txt.split("\n")) if g][:5]
                ids = [to_dict(g, index) for g in guesses]
                top1 += bool(ids and ids[0] == w)
                top5 += w in ids
                d = [i for i in ids if i is not None]
                indict += len(d)
                cons += sum(bool(C[i]) for i in d)
                total += len(guesses)
                if len(examples) < 60 and k in (3, max(ks)):
                    examples.append({"model": name, "facts": k, "secret": t.words[w], "guesses": guesses,
                                     "n_words_fitting_facts": int(C.sum())})
            sizes = np.array([C.sum() for C in consistent_sets])
            res[f"{k}_facts"] = {"top1": top1 / len(words), "top5": top5 / len(words),
                                 "in_dictionary": indict / max(total, 1), "consistent": cons / max(indict, 1),
                                 "ideal_top1": float(np.mean(1 / sizes)), "ideal_top5": float(np.mean(np.minimum(5 / sizes, 1))),
                                 "median_words_fitting": float(np.median(sizes))}
        per_prompt = secs / max(n_prompts, 1)
        llm_h = per_prompt * a.thinks_per_game * a.games_per_iteration * a.iterations / 3600
        per_gpu = 1 if "7B" in name else (2 if "3B" in name else 3)
        res["seconds_per_prompt_batched"] = per_prompt
        res["projected_hours_per_run"] = a.base_hours_per_run + llm_h
        res["projected_grid_hours_on_2_GPUs"] = (a.base_hours_per_run + llm_h) * a.runs / (2 * per_gpu) * (1.3 if per_gpu > 1 else 1.0)
        report[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    (out / "reasoning_test.json").write_text(json.dumps(report, indent=2))
    (out / "examples.json").write_text(json.dumps(examples, indent=1))
    print("\nSUMMARY (top5 hit rate by number of facts; projected grid hours on 2 GPUs)")
    for name, r in report.items():
        print(f"  {name:32} " + "  ".join(f"{k}f top5 {r[f'{k}_facts']['top5']:.2f}" for k in ks)
              + f"  | {r['seconds_per_prompt_batched']*1000:.0f} ms/prompt | grid ~{r['projected_grid_hours_on_2_GPUs']:.0f} h")


if __name__ == "__main__":
    main()

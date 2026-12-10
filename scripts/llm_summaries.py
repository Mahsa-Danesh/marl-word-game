#!/usr/bin/env python
"""Part 3: can the frozen LLM WRITE a good summary of what a player knows?

For n game states (a secret word + a Q&A history of 2-6 questions asked by a sensible player), the frozen
LLM reads the history and writes a short summary ("a farm animal"). The oracle then checks the summary on
every word of the dictionary. We measure, against two alternatives:
  * exact pairs : sharing all Q&A pairs (what the agents do now)
  * best label  : the most specific bank label implied by the history (what SHARE-SUMMARY offers)
the following:
  truthful      the summary fits the secret word (otherwise sharing it would mislead the partner)
  recall        share of the still-possible words that the summary keeps (< 1: it rules out possible words)
  narrowing     log2(N / |words that fit the summary|): bits of information a partner gains
  tokens        cost of the message

  python scripts/llm_summaries.py --model Qwen/Qwen2.5-7B-Instruct --n-states 200 --out results/study4_less_help/llm_summaries
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.data import Table  # noqa: E402
from marl_wordgame.llm import ORACLE_PROMPT, chat, last_token_logits, load_model, single_token_ids  # noqa: E402

WRITER_PROMPT = ("We play a guessing game about a secret object. Here is everything known about it:\n{facts}\n"
                 "Write a short description (1 to 4 words) of the secret object that is certainly true given these "
                 "facts and as specific as possible, for example 'a farm animal' or 'a kitchen tool'. "
                 "Reply with the description only.")
CAUTIOUS_PROMPT = ("We play a guessing game about a secret object. Here is everything known about it:\n{facts}\n"
                   "Do NOT guess the object. Write the category (1 to 4 words) that these facts PROVE, e.g. "
                   "'man-made object', 'something alive', 'an animal', 'food'. If the facts prove little, write a "
                   "broad category. Reply with the category only.")
TEMPLATE = 'Does the description "{q}" fit it?'
SPELL = re.compile(r"[\"'][a-z][\"']|\bletter|\bspell|\bvowel|\bsyllable|\brhyme", re.I)


def history(table, w, k, rng):
    """A sensible player: asks the most balanced question on the words still possible (some randomness)."""
    A = table.answers
    C = np.ones(table.n_words, dtype=bool)
    asked = []
    spelling = np.array([bool(SPELL.search(q)) for q in table.questions])
    for _ in range(k):
        p = A[:, C].mean(1)
        score = -np.abs(p - 0.5) + 0.05 * rng.random(len(p))
        score[spelling] = -9                       # the oracle is unreliable on spelling
        score[asked] = -9
        q = int(np.argmax(score))
        asked.append(q)
        C &= A[q] == A[q, w]
    return asked, C


@torch.no_grad()
def oracle_sets(tok, model, device, texts, words, yes, no, batch=512):
    """Membership of every word for every summary text (one oracle pass per (text, word))."""
    prompts = [chat(tok, ORACLE_PROMPT.format(w=w, q=TEMPLATE.format(q=t))) for t in texts for w in words]
    out = []
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True).to(device)
        lp = torch.log_softmax(last_token_logits(model, enc["input_ids"], enc["attention_mask"]), -1)
        out.append((torch.logsumexp(lp[:, yes], -1) > torch.logsumexp(lp[:, no], -1)).cpu())
    return torch.cat(out).view(len(texts), len(words)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/table_v2.npz")
    ap.add_argument("--labels", default="data/labels_v2.npz")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="the oracle (judge), same as the game")
    ap.add_argument("--writer", default=None, help="model that WRITES the summaries (default: the oracle model)")
    ap.add_argument("--n-states", type=int, default=200)
    ap.add_argument("--min-k", type=int, default=2)
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="specific", choices=["specific", "cautious"],
                    help="'specific' asks for the most specific true description; 'cautious' forbids guessing")
    ap.add_argument("--out", default="results/study4_less_help/llm_summaries")
    a = ap.parse_args()
    t = Table.load(a.table)
    L = Table.load(a.labels) if Path(a.labels).exists() else None
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wtok, writer = load_model(a.writer or a.model, a.device)

    states = []
    for _ in range(a.n_states):
        w = int(rng.integers(t.n_words))
        k = int(rng.integers(a.min_k, a.max_k + 1))
        asked, C = history(t, w, k, rng)
        facts = "\n".join(f"- {t.questions[q]} {'Yes' if t.answers[q, w] else 'No'}" for q in asked)
        states.append({"w": w, "asked": asked, "C": C, "facts": facts})
    # 1) the writer LLM writes the summaries (greedy)
    import time
    t0 = time.time()
    tok, model = wtok, writer
    summaries = []
    for s in range(0, len(states), 32):
        chunk = states[s:s + 32]
        prompt = CAUTIOUS_PROMPT if a.prompt == "cautious" else WRITER_PROMPT
        enc = tok([chat(tok, prompt.format(facts=x["facts"])) for x in chunk], return_tensors="pt",
                  padding=True).to(a.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        for g in gen[:, enc["input_ids"].shape[1]:]:
            summaries.append(tok.decode(g, skip_special_tokens=True).strip().split("\n")[0].strip(" .\"'"))
    write_s = time.time() - t0
    # 2) the oracle (judge) checks every summary on every word
    if a.writer and a.writer != a.model:
        del writer, model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        tok, model = load_model(a.model, a.device)
    yes = single_token_ids(tok, ["Yes", " Yes", "yes", " yes", "YES"])
    no = single_token_ids(tok, ["No", " No", "no", " no", "NO"])
    S = oracle_sets(tok, model, a.device, summaries, t.words, yes, no)
    N = t.n_words
    rows = []
    for x, summ, s_set in zip(states, summaries, S):
        C, w = x["C"], x["w"]
        row = {"summary": summ, "k": len(x["asked"]), "truthful": bool(s_set[w]),
               "recall": float((s_set & C).sum() / C.sum()), "bits_summary": float(np.log2(N / max(s_set.sum(), 1))),
               "bits_pairs": float(np.log2(N / C.sum())),
               "tokens_summary": len(wtok.encode(summ, add_special_tokens=False)) + 1,
               "tokens_pairs": int(sum(t.q_tokens[q] + 1 for q in x["asked"]))}
        if L is not None:   # best label: most specific bank label containing every still-possible word
            implied = ~(C[None, :] & ~L.answers).any(1)
            if implied.any():
                j = int(np.argmin(np.where(implied, L.answers.sum(1), N + 1)))
                row.update({"best_label": L.questions[j], "bits_label": float(np.log2(N / L.answers[j].sum())),
                            "tokens_label": int(L.q_tokens[j]) + 1})
            else:
                row.update({"best_label": None, "bits_label": 0.0, "tokens_label": np.nan})
        row["facts"] = x["facts"]
        row["word"] = t.words[w]
        rows.append(row)
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(out / "llm_summaries.csv", index=False)
    rep = {"writer": a.writer or a.model, "prompt": a.prompt, "write_seconds_per_summary": write_s / len(d),
           "n_states": len(d), "truthful_rate": d.truthful.mean(), "mean_recall": d.recall.mean(),
           "bits": {"summary": d.bits_summary.mean(), "pairs": d.bits_pairs.mean(),
                    **({"best_label": d.bits_label.mean()} if "bits_label" in d else {})},
           "tokens": {"summary": d.tokens_summary.mean(), "pairs": d.tokens_pairs.mean(),
                      **({"best_label_when_available": d.tokens_label.mean()} if "tokens_label" in d else {})},
           "bits_per_token": {"summary": (d.bits_summary / d.tokens_summary).mean(),
                              "pairs": (d.bits_pairs / d.tokens_pairs).mean()},
           "label_available_rate": float(d.best_label.notna().mean()) if "best_label" in d else None,
           "by_history_length": d.groupby("k")[["truthful", "recall", "bits_summary", "bits_pairs"]].mean().round(3).to_dict()}
    (out / "llm_summaries.json").write_text(json.dumps(rep, indent=2, default=float))
    with open(out / "examples.txt", "w") as f:
        for r in rows[:40]:
            f.write(f"secret word: {r['word']}\n{r['facts']}\n  LLM summary: \"{r['summary']}\"  "
                    f"(true: {r['truthful']}, keeps {r['recall']:.0%} of possible words, {r['bits_summary']:.1f} bits; "
                    f"pairs give {r['bits_pairs']:.1f} bits)   best bank label: {r.get('best_label')}\n\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "by_history_length"}, indent=2, default=float))


if __name__ == "__main__":
    main()

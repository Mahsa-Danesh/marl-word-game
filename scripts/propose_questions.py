#!/usr/bin/env python
"""Let the frozen player LLM PROPOSE questions, offline, to grow the question bank.

This keeps the idea ('the frozen model proposes candidate questions') but moves
the cost out of the training loop: the proposer sees a random handful of dictionary words and
writes a question that splits them; the results are filtered (yes/no form, <= 15 tokens,
deduplicated) and appended to data/questions_llm.txt.  Then rebuild the answer table.

  python scripts/propose_questions.py --rounds 3000 --out data/questions_llm.txt
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from marl_wordgame.data import DATA, load_questions, load_words  # noqa: E402
from marl_wordgame.llm import chat, load_model  # noqa: E402

PROMPTS = [
    ("We play a yes/no guessing game. The secret word is one of these: {words}.\n"
     "Write ONE short yes/no question (at most 12 words) about the object that would split "
     "these words into two groups of about equal size. Reply with the question only."),
    ("Here are some everyday nouns: {words}.\nWrite ONE yes/no question about a property of an object "
     "(what it is made of, where it is found, what it is used for, its size, shape or how it behaves) that is "
     "true for about half of them. Do not ask about letters or spelling. Reply with the question only."),
    ("In a game of twenty questions, the hidden object is one of: {words}.\nAsk ONE general yes/no question "
     "that a person could answer about any object, and that divides these candidates roughly in half. "
     "Reply with the question only."),
]
SPELLING = ("letter", "spell", "word ", "words ", "syllable", "vowel", "rhyme")
STARTS = ("is ", "does ", "can ", "do ", "are ", "has ", "would ", "could ", "will ", "was ")


def clean(text: str) -> str | None:
    line = text.strip().split("\n")[0].strip().strip('"').strip()
    line = re.sub(r"^(question:|q:)\s*", "", line, flags=re.I)
    if not line.endswith("?") or not line.lower().startswith(STARTS):
        return None
    if any(t in line.lower() + " " for t in SPELLING):        # spelling questions are unreliable for an LLM oracle
        return None
    return line[0].upper() + line[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--words-per-prompt", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(DATA / "questions_llm.txt"))
    a = ap.parse_args()
    words = load_words()
    seen = {q.lower() for q in load_questions([DATA / "questions.txt", a.out])}
    tok, model = load_model(a.player, a.device)
    rng = random.Random(0)
    new = []
    for s in range(0, a.rounds, a.batch):
        prompts = [chat(tok, PROMPTS[(s + i) % len(PROMPTS)].format(words=", ".join(rng.sample(words, a.words_per_prompt))))
                   for i in range(min(a.batch, a.rounds - s))]
        enc = tok(prompts, return_tensors="pt", padding=True).to(a.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=28, do_sample=True, temperature=a.temperature,
                                 top_p=0.95, pad_token_id=tok.pad_token_id)
        for seq in out[:, enc["input_ids"].shape[1]:]:
            q = clean(tok.decode(seq, skip_special_tokens=True))
            if q and q.lower() not in seen and len(tok.encode(q, add_special_tokens=False)) <= 15:
                seen.add(q.lower())
                new.append(q)
        print(f"  {s + len(prompts)}/{a.rounds} prompts, {len(new)} new questions", flush=True)
    with open(a.out, "a") as f:
        for q in new:
            f.write(q + "\n")
    print(f"appended {len(new)} questions to {a.out}")


if __name__ == "__main__":
    main()

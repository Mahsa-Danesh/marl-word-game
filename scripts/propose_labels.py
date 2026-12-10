#!/usr/bin/env python
"""Summary labels for SHARE-SUMMARY: short descriptions such as "farm animal", "kitchen tool",
"something sweet", "made of metal". Proposed by the LLM from random sets of dictionary words, plus a
hand-written seed list (the categories the dictionary was built from). Their membership (which words a
label fits) is then decided once by the oracle with build_answer_table.py --template.

  python scripts/propose_labels.py --player Qwen/Qwen2.5-7B-Instruct --rounds 3000 --out data/labels.txt
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from marl_wordgame.data import DATA, load_words  # noqa: E402
from marl_wordgame.llm import chat, load_model  # noqa: E402

SEED = """animal; mammal; bird; fish; insect; reptile; sea animal; farm animal; pet; wild animal; plant; tree; flower;
fruit; vegetable; food; drink; dessert; something sweet; snack; kitchen item; tool; vehicle; clothing; jewelry;
furniture; household item; electronic device; office supply; school supply; musical instrument; toy; sports equipment;
building; place; natural feature; weather; something in the sky; material; body part; person; job; weapon; container;
something made of metal; something made of wood; something made of glass; something soft; something heavy;
something small; something large; something found outdoors; something found indoors; something alive;
something you can eat; something you can wear; something you can ride; something with wheels; something with legs"""

PROMPTS = [
    ("Here are some everyday nouns: {words}.\nGive ONE short description (1 to 4 words) of a category or property "
     "that fits about half of them, for example 'farm animal', 'kitchen tool', 'something sweet', 'made of metal'. "
     "Reply with the description only."),
    ("Which short category (1 to 4 words) describes some, but not all, of these objects: {words}? "
     "Reply with the category only."),
]


def clean(text: str) -> str | None:
    line = text.strip().split("\n")[0].strip().strip('"\'.').strip().lower()
    line = re.sub(r"^(description|category|answer)\s*:\s*", "", line)
    if not re.fullmatch(r"[a-z][a-z \-']{1,40}", line) or not 1 <= len(line.split()) <= 5:
        return None
    if any(t in line for t in ("letter", "word", "spell", "vowel")):
        return None
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--words-per-prompt", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(DATA / "labels.txt"))
    a = ap.parse_args()
    labels = [s.strip() for s in SEED.replace("\n", " ").split(";") if s.strip()]
    seen = set(labels)
    words = load_words()
    tok, model = load_model(a.player, a.device)
    rng = random.Random(0)
    for s in range(0, a.rounds, a.batch):
        prompts = [chat(tok, PROMPTS[(s + i) % len(PROMPTS)].format(words=", ".join(rng.sample(words, a.words_per_prompt))))
                   for i in range(min(a.batch, a.rounds - s))]
        enc = tok(prompts, return_tensors="pt", padding=True).to(a.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=12, do_sample=True, temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.pad_token_id)
        for seq in out[:, enc["input_ids"].shape[1]:]:
            lab = clean(tok.decode(seq, skip_special_tokens=True))
            if lab and lab not in seen:
                seen.add(lab)
                labels.append(lab)
        print(f"  {s + len(prompts)}/{a.rounds} prompts, {len(labels)} labels", flush=True)
    Path(a.out).write_text("\n".join(labels) + "\n")
    print(f"saved {len(labels)} labels to {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Run the frozen oracle on every (question, word) pair ONCE and cache the answers.

This is also the Week-1 compute benchmark: it prints the oracle throughput and what the
original 'online' design (oracle run on all N words for every new question) would cost.

  # benchmark only (first 20 questions)
  python scripts/build_answer_table.py --oracle Qwen/Qwen2.5-7B-Instruct --benchmark-only

  # full table on one GPU
  python scripts/build_answer_table.py --oracle Qwen/Qwen2.5-7B-Instruct --out data/table_qwen7b.npz

  # both GPUs: run two shards in parallel, then merge
  CUDA_VISIBLE_DEVICES=0 python scripts/build_answer_table.py --shard 0/2 --out data/table_qwen7b.npz &
  CUDA_VISIBLE_DEVICES=1 python scripts/build_answer_table.py --shard 1/2 --out data/table_qwen7b.npz &
  wait; python scripts/build_answer_table.py --merge 2 --out data/table_qwen7b.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.data import DATA, Table, load_questions, load_words  # noqa: E402
from marl_wordgame.llm import ORACLE_PROMPT, chat, last_token_logits, load_model, single_token_ids  # noqa: E402


def shard_path(out: str, i: int, n: int) -> Path:
    return Path(out).with_suffix(f".shard{i}of{n}.npz")


def merge(out: str, n: int):
    parts = [Table.load(shard_path(out, i, n)) for i in range(n)]
    t = Table(parts[0].words, sum([p.questions for p in parts], []),
              np.concatenate([p.answers for p in parts]), np.concatenate([p.q_tokens for p in parts]),
              np.concatenate([p.margin for p in parts]), meta=parts[0].meta)
    t.save(out)
    print(f"merged {n} shards -> {out}: {t.n_questions} x {t.n_words}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--player", default="Qwen/Qwen2.5-0.5B-Instruct", help="tokenizer used for token costs")
    ap.add_argument("--words", default=str(DATA / "words.txt"))
    ap.add_argument("--n-words", type=int, default=1000)
    ap.add_argument("--questions", nargs="+", default=[str(DATA / "questions.txt"), str(DATA / "questions_llm.txt")])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--template", default="{q}",
                    help='how an item becomes the oracle question, e.g. for summary labels: '
                         '\'Does the description "{q}" fit it?\'')
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(DATA / "table_qwen7b.npz"))
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--merge", type=int, default=None, help="merge n shards and exit")
    ap.add_argument("--benchmark-only", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge(a.out, a.merge)

    words = load_words(a.words, a.n_words)
    questions = load_questions(a.questions)
    if a.benchmark_only:
        questions = questions[:20]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        questions = np.array_split(np.array(questions, dtype=object), n)[i].tolist()   # contiguous blocks
    print(f"{len(questions)} questions x {len(words)} words = {len(questions) * len(words):,} prompts")

    from transformers import AutoTokenizer
    ptok = AutoTokenizer.from_pretrained(a.player)
    q_tokens = np.array([len(ptok.encode(q, add_special_tokens=False)) for q in questions])
    print(f"question length (player tokens): mean {q_tokens.mean():.1f}, max {q_tokens.max()}, "
          f">15 tokens: {(q_tokens > 15).sum()}")

    tok, model = load_model(a.oracle, a.device)
    yes = single_token_ids(tok, ["Yes", " Yes", "yes", " yes", "YES"])
    no = single_token_ids(tok, ["No", " No", "no", " no", "NO"])
    print(f"yes ids {yes}  no ids {no}")

    prompts = [(qi, wi, chat(tok, ORACLE_PROMPT.format(w=w, q=a.template.format(q=q))))
               for qi, q in enumerate(questions) for wi, w in enumerate(words)]
    margin = np.zeros((len(questions), len(words)), dtype=np.float32)
    mass = np.zeros_like(margin)
    t0 = time.time()
    for s in range(0, len(prompts), a.batch):
        chunk = prompts[s:s + a.batch]
        enc = tok([c[2] for c in chunk], return_tensors="pt", padding=True).to(a.device)
        lp = torch.log_softmax(last_token_logits(model, enc["input_ids"], enc["attention_mask"]), -1)
        ly, ln = torch.logsumexp(lp[:, yes], -1), torch.logsumexp(lp[:, no], -1)
        qi = np.array([c[0] for c in chunk])
        wi = np.array([c[1] for c in chunk])
        margin[qi, wi] = (ly - ln).cpu().numpy()
        mass[qi, wi] = torch.logaddexp(ly, ln).exp().cpu().numpy()
        if (s // a.batch) % 50 == 0:
            el = time.time() - t0
            done = s + len(chunk)
            print(f"  {done:,}/{len(prompts):,} prompts  {done / el:,.0f} prompts/s  "
                  f"ETA {(len(prompts) - done) / (done / el) / 60:.1f} min", flush=True)
    el = time.time() - t0
    thr = len(prompts) / el
    print(f"\nBENCHMARK oracle={a.oracle}: {thr:,.0f} prompts/s on {torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}")
    print(f"  one new question over the dictionary (N={len(words)}): {len(words) / thr:.2f} s")
    for bq in (6, 9, 14):
        print(f"  ONLINE design, B_q={bq}: up to {2 * bq} questions/episode -> {2 * bq * len(words) / thr:.1f} s/episode "
              f"-> 1M training episodes = {2 * bq * len(words) / thr * 1e6 / 3600 / 24:.0f} GPU-days")
    print("  CACHED design (this table): oracle cost paid once; training never calls the LLM.")
    print(f"  Yes/No probability mass: mean {mass.mean():.3f} (low values = oracle not following the format)")
    if a.benchmark_only:
        return
    answers = margin > 0
    yesfrac = answers.mean(1)
    print(f"yes fraction per question: median {np.median(yesfrac):.2f}; constant questions: "
          f"{((yesfrac == 0) | (yesfrac == 1)).sum()}")
    t = Table(words, questions, answers, q_tokens, margin,
              meta={"oracle": a.oracle, "player_tokenizer": a.player, "prompt": ORACLE_PROMPT,
                    "prompts_per_s": thr, "yes_no_mass": float(mass.mean())})
    out = shard_path(a.out, *map(int, a.shard.split("/"))) if a.shard else a.out
    t.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

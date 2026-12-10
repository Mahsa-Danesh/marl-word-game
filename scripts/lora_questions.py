#!/usr/bin/env python
"""Generative extension (proof of concept): can a frozen LLM with a small LoRA adapter learn, by RL,
to WRITE more informative yes/no questions?

  player : Qwen2.5-0.5B-Instruct + LoRA (rank 16 on the attention projections), on --player-device
  oracle : Qwen2.5-1.5B-Instruct, answers every new question LIVE for every candidate word,
           on --oracle-device (a second GPU)
  state  : a list of K candidate words (the player's current search space)
  action : one generated question (free text)
  reward : how evenly the oracle's answers split the K words: 1 - |2 p_yes - 1| in [0, 1];
           -0.5 for an invalid question (not a yes/no question ending in '?', or > 15 tokens)
  update : GRPO-style policy gradient: G questions per state, advantage = reward minus the group mean
           (divided by the group std), plus a small KL penalty to the frozen model (adapter off).

The dictionary is split into training and held-out words; evaluation states use held-out words only.
Baselines on the same states and the same oracle: the frozen player (no adapter) and questions drawn
from the hand-written bank (random and best-of-8).

  python scripts/lora_questions.py --player-device cuda:0 --oracle-device cuda:1 --out results/extension_lora/lora
  # quick CPU smoke test with a tiny local model:
  python scripts/lora_questions.py --player <dir> --oracle <dir> --device-all cpu --steps 2 --n-words 32
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from marl_wordgame.data import load_questions, load_words  # noqa: E402
from marl_wordgame.llm import ORACLE_PROMPT, chat, last_token_logits, load_model, single_token_ids  # noqa: E402

PLAYER_PROMPT = ("We play a yes/no guessing game. The secret word is one of these {k} words: {words}.\n"
                 "Write ONE short yes/no question about the secret object that splits these words into two "
                 "groups of equal size. Reply with the question only.")
STARTS = ("is ", "does ", "can ", "do ", "are ", "has ", "would ", "could ", "will ", "was ")


def clean(text: str) -> str:
    line = text.strip().split("\n")[0].strip().strip('"').strip()
    return re.sub(r"^(question:|q:)\s*", "", line, flags=re.I)


def is_valid(q: str, tok) -> bool:
    return q.endswith("?") and q.lower().startswith(STARTS) and len(tok.encode(q, add_special_tokens=False)) <= 15


class Oracle:
    def __init__(self, name, device, batch=512):
        self.tok, self.model = load_model(name, device)
        self.device, self.batch = device, batch
        self.yes = single_token_ids(self.tok, ["Yes", " Yes", "yes", " yes", "YES"])
        self.no = single_token_ids(self.tok, ["No", " No", "no", " no", "NO"])
        self.cache: dict[tuple[str, str], bool] = {}
        self.calls = 0

    @torch.no_grad()
    def answers(self, pairs: list[tuple[str, str]]) -> list[bool]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for s in range(0, len(todo), self.batch):
            chunk = todo[s:s + self.batch]
            enc = self.tok([chat(self.tok, ORACLE_PROMPT.format(w=w, q=q)) for q, w in chunk], return_tensors="pt",
                           padding=True).to(self.device)
            lp = torch.log_softmax(last_token_logits(self.model, enc["input_ids"], enc["attention_mask"]), -1)
            yes = (torch.logsumexp(lp[:, self.yes], -1) > torch.logsumexp(lp[:, self.no], -1)).tolist()
            self.cache.update(zip(chunk, yes))
            self.calls += len(chunk)
        return [self.cache[p] for p in pairs]

    def split_reward(self, questions: list[str], states, valid: list[bool]) -> list[float]:
        states = [s[0] if isinstance(s, tuple) else s for s in states]
        pairs = [(q, w) for q, ws, v in zip(questions, states, valid) if v for w in ws]
        ans = iter(self.answers(pairs))
        out = []
        for q, ws, v in zip(questions, states, valid):
            if not v:
                out.append(-0.5)
                continue
            p = np.mean([next(ans) for _ in ws])
            out.append(1.0 - abs(2 * p - 1))
        return out


def make_states(words, n, k, rng):
    """A state is (candidate words, questions already asked)."""
    return [(rng.sample(words, k), []) for _ in range(n)]


def player_prompts(tok, states):
    out = []
    for ws, asked in states:
        msg = PLAYER_PROMPT.format(k=len(ws), words=", ".join(ws))
        if asked:
            msg += "\nQuestions already asked (do not repeat them): " + " ".join(asked)
        out.append(chat(tok, msg))
    return out


def narrow(oracle, state, q, rng):
    """Apply question q for a random hidden word of the state: keep the words with the same answer."""
    ws, asked = state
    hidden = rng.choice(ws)
    ans = oracle.answers([(q, w) for w in ws])
    keep = [w for w, a_ in zip(ws, ans) if a_ == ans[ws.index(hidden)]]
    return (keep, asked + [q])


@torch.no_grad()
def generate(model, tok, prompts, device, temperature=1.0, max_new=24, greedy=False):
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=not greedy, temperature=temperature if not greedy else None,
                         top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return enc, gen, [clean(tok.decode(g, skip_special_tokens=True)) for g in gen]


def seq_logprobs(model, enc, gen, pad_id, eos_ids):
    """Sum of log-probs of the generated tokens (up to and including the first EOS)."""
    ids = torch.cat([enc["input_ids"], gen], 1)
    # mask: prompt attention + generated tokens up to the first eos/pad
    is_end = torch.zeros_like(gen, dtype=torch.bool)
    for e in eos_ids:
        is_end |= gen == e
    is_end |= gen == pad_id
    after = (torch.cumsum(is_end.int(), 1) - is_end.int()) > 0          # strictly after the first end token
    gmask = ~after
    attn = torch.cat([enc["attention_mask"], gmask.long()], 1)
    n_gen = gen.shape[1]
    try:   # only compute vocabulary logits for the positions that predict generated tokens (saves GBs)
        logits = model(input_ids=ids, attention_mask=attn, logits_to_keep=n_gen + 1).logits[:, :-1]
    except TypeError:  # older transformers
        logits = model(input_ids=ids, attention_mask=attn).logits[:, -(n_gen + 1):-1]
    lp = torch.stack([torch.log_softmax(logits[:, t].float(), -1).gather(-1, gen[:, t, None]).squeeze(-1)
                      for t in range(n_gen)], 1)   # one position at a time: small float32 buffers
    lp = lp * gmask
    return lp.sum(1), gmask.sum(1).clamp(min=1)


def evaluate(model, tok, oracle, states, device, n_samples, use_adapter=True):
    ctx = model.disable_adapter() if (not use_adapter and hasattr(model, "disable_adapter")) else _null()
    with ctx:
        prompts = [p for p in player_prompts(tok, states) for _ in range(n_samples)]
        st = [s for s in states for _ in range(n_samples)]
        _, _, qs = generate(model, tok, prompts, device)
    valid = [is_valid(q, tok) for q in qs]
    r = oracle.split_reward(qs, st, valid)
    rv = [x for x, v in zip(r, valid) if v]
    return {"reward": float(np.mean(r)), "split_quality_valid": float(np.mean(rv)) if rv else float("nan"),
            "valid_rate": float(np.mean(valid)), "unique_rate": len(set(qs)) / len(qs)}, list(zip(st, qs, r))


def evaluate_multi(choose, oracle, states, turns, seed=5):
    """Ask `turns` questions in a row, narrowing the words with the oracle's answers for a fixed hidden
    word per episode. `choose(states) -> questions`. Reports split quality per turn, final words left and
    how many DIFFERENT questions each episode used (1.0 = never repeats)."""
    rng = random.Random(seed)
    hidden = [rng.choice(ws) for ws, _ in states]
    cur = [(list(ws), []) for ws, _ in states]
    rewards, distinct, examples = [], [], [[] for _ in states]
    for t in range(turns):
        qs = choose(cur)
        valid = [q.endswith("?") for q in qs]
        r = oracle.split_reward(qs, cur, valid)
        rewards.append(np.mean(r))
        nxt = []
        for i, ((ws, asked), q) in enumerate(zip(cur, qs)):
            examples[i].append((q, r[i], len(ws)))
            if valid[i]:
                ans = oracle.answers([(q, w) for w in ws])
                h = ans[ws.index(hidden[i])]
                ws = [w for w, a_ in zip(ws, ans) if a_ == h]
            nxt.append((ws, asked + [q]))
        cur = nxt
    for ex in examples:
        distinct.append(len({q for q, _, _ in ex}) / len(ex))
    return {"split_per_turn": [float(x) for x in rewards], "split_mean": float(np.mean(rewards)),
            "words_left": float(np.mean([len(ws) for ws, _ in cur])), "distinct_questions": float(np.mean(distinct))}, \
        list(zip([s[0] for s in states], examples))


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def bank_baseline(oracle, bank, states, rng, n=8):
    rand_r, best_r = [], []
    for s in states:
        qs = rng.sample(bank, n)
        r = oracle.split_reward(qs, [s[0]] * n, [True] * n)
        rand_r.append(np.mean(r))
        best_r.append(max(r))
    return {"bank_random": float(np.mean(rand_r)), "bank_best_of_8": float(np.mean(best_r))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--oracle", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--player-device", default="cuda:0")
    ap.add_argument("--oracle-device", default="cuda:1")
    ap.add_argument("--device-all", default=None, help="put both on one device (e.g. cpu for a smoke test)")
    ap.add_argument("--n-words", type=int, default=200, help="dictionary subset (split 75/25 train/held-out)")
    ap.add_argument("--k", type=int, default=12, help="words per state")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--states-per-step", type=int, default=8)
    ap.add_argument("--group", type=int, default=8, help="questions sampled per state (GRPO group)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-states", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--multi-turn", action="store_true",
                    help="train on narrowed states with the questions already asked (fixes mode collapse)")
    ap.add_argument("--turns", type=int, default=3, help="questions per episode in multi-turn training/eval")
    ap.add_argument("--out", default="results/extension_lora/lora")
    a = ap.parse_args()
    if a.device_all:
        a.player_device = a.oracle_device = a.device_all
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    words = load_words(n=None)
    words = rng.sample(words, a.n_words)
    cut = int(0.75 * len(words))
    train_words, test_words = words[:cut], words[cut:]
    k_test = min(a.k, len(test_words))
    eval_states = make_states(test_words, a.eval_states, k_test, random.Random(123))
    bank = load_questions()

    oracle = Oracle(a.oracle, a.oracle_device)
    tok, base = load_model(a.player, a.player_device, dtype=torch.bfloat16 if "cuda" in a.player_device else torch.float32)
    targets = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj") if any(n in m for m, _ in base.named_modules())]
    model = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                            target_modules=targets, task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA: {n_train:,} trainable of {n_all:,} parameters ({100 * n_train / n_all:.2f}%)")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    eos_ids = [i for i in {tok.eos_token_id, tok.pad_token_id} if i is not None]

    t0 = time.time()
    res = {"config": vars(a), "trainable_params": n_train, "total_params": n_all}
    res["bank"] = bank_baseline(oracle, bank, eval_states, random.Random(7))
    model.eval()
    res["frozen_player"], ex_before = evaluate(model, tok, oracle, eval_states, a.player_device, 4, use_adapter=False)
    print(f"bank: {res['bank']}  frozen player: {res['frozen_player']}")
    log = []
    pool: list = []
    for step in range(1, a.steps + 1):
        states = make_states(train_words, a.states_per_step, a.k, rng)
        if a.multi_turn:   # half of the states are later turns of earlier episodes
            for i in range(a.states_per_step // 2):
                if pool:
                    states[i] = pool.pop(rng.randrange(len(pool)))
        prompts = [p for p in player_prompts(tok, states) for _ in range(a.group)]
        st = [s for s in states for _ in range(a.group)]
        model.eval()
        enc, gen, qs = generate(model, tok, prompts, a.player_device)
        valid = [is_valid(q, tok) for q in qs]
        r = torch.tensor(oracle.split_reward(qs, st, valid), device=a.player_device).view(a.states_per_step, a.group)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
        if a.multi_turn:   # continue each episode with one of its valid sampled questions
            for g, state in enumerate(states):
                cands = [q for q, v in zip(qs[g * a.group:(g + 1) * a.group], valid[g * a.group:(g + 1) * a.group]) if v]
                if cands and len(state[1]) + 1 < a.turns:
                    nxt = narrow(oracle, state, rng.choice(cands), rng)
                    if len(nxt[0]) >= 3:
                        pool.append(nxt)
            pool = pool[-200:]
        model.train()
        lp, n_tok = seq_logprobs(model, enc, gen, tok.pad_token_id, eos_ids)
        with torch.no_grad(), model.disable_adapter():
            ref_lp, _ = seq_logprobs(model, enc, gen, tok.pad_token_id, eos_ids)
        kl = (lp - ref_lp) / n_tok                       # per-token log-ratio (sample estimate of KL)
        loss = -(adv * lp / n_tok).mean() + a.kl * kl.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        row = {"step": step, "reward": r.mean().item(), "valid_rate": float(np.mean(valid)),
               "kl": kl.mean().item(), "time": round(time.time() - t0, 1), "oracle_calls": oracle.calls}
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            ev, _ = evaluate(model, tok, oracle, eval_states, a.player_device, 4)
            row.update({f"eval_{k}": v for k, v in ev.items()})
        log.append(row)
        if step % 5 == 0 or step == 1:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    model.eval()
    res["lora_player"], ex_after = evaluate(model, tok, oracle, eval_states, a.player_device, 4)
    if a.multi_turn:
        def lora_choose(cur):
            return generate(model, tok, player_prompts(tok, cur), a.player_device)[2]

        def frozen_choose(cur):
            with model.disable_adapter():
                return generate(model, tok, player_prompts(tok, cur), a.player_device)[2]

        brng = random.Random(11)

        def bank_random(cur):
            return [brng.choice([q for q in bank if q not in asked]) for _, asked in cur]

        def bank_best8(cur):
            out_q = []
            for ws, asked in cur:
                qs8 = brng.sample([q for q in bank if q not in asked], 8)
                r8 = oracle.split_reward(qs8, [ws] * 8, [True] * 8)
                out_q.append(qs8[int(np.argmax(r8))])
            return out_q
        mt = {}
        for name, fn in [("lora", lora_choose), ("frozen", frozen_choose), ("bank_random", bank_random),
                         ("bank_best_of_8", bank_best8)]:
            mt[name], ex = evaluate_multi(fn, oracle, eval_states, a.turns)
            if name == "lora":
                ex_multi = ex
            print(name, mt[name], flush=True)
        res["multi_turn_eval"] = mt
        with open(out / "lora_multiturn_examples.txt", "w") as f:
            for ws, ex in ex_multi[:12]:
                f.write(f"words: {', '.join(ws)}\n")
                for q, r_, n in ex:
                    f.write(f"  [{n:2d} words left] Q: {q}   split {r_:.2f}\n")
    res["train_time_s"] = time.time() - t0
    res["oracle_calls"] = oracle.calls
    (out / "lora_results.json").write_text(json.dumps(res, indent=2))
    with open(out / "lora_train_log.csv", "w", newline="") as f:
        keys = sorted({k for r in log for k in r}, key=lambda k: (k != "step", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)
    with open(out / "lora_examples.txt", "w") as f:
        for title, ex in (("FROZEN PLAYER (before)", ex_before), ("LORA PLAYER (after)", ex_after)):
            f.write(f"===== {title} =====\n")
            for s, q, r in ex[:40:4]:
                f.write(f"words: {', '.join(s[0])}\n  Q: {q}   split reward {r:.2f}\n")
    model.save_pretrained(out / "adapter")
    print(json.dumps({k: res[k] for k in ("bank", "frozen_player", "lora_player")}, indent=2))


if __name__ == "__main__":
    main()

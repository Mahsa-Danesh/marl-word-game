#!/usr/bin/env python
"""The players' own ANSWER MODEL (pure mode): predicts what the oracle answers to question q about word w,
from the frozen-LLM embeddings of the question text and of the word ("Does a dog have four legs?" -> yes).

It is trained BEFORE RL, only on the TRAINING words (70%); validation and test words are never used, so on
test words the model must rely on the LLM's understanding of the word. The players then use it to keep their
own belief over the dictionary from their own Q&A (the game never tells them which words remain).

  feature 'llm': bilinear model on the frozen embeddings (generalises to unseen words through language)
  feature 'id' : learned vectors per question / word (cannot generalise to unseen words) -> ablation

  python scripts/train_answer_model.py --table data/table_v2.npz --embed data/qemb_v2all.npz \
      --word-embed data/wemb_v2.npz --feature llm --out data/answer_model_llm.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from marl_wordgame.data import load_table, split_targets  # noqa: E402


class AnswerModel(nn.Module):
    def __init__(self, feature, Q, N, eq=None, ew=None, dim=64, hidden=256):
        super().__init__()
        self.feature = feature
        if feature == "llm":
            self.register_buffer("eq", (eq - eq.mean(0)) / (eq.std(0) + 1e-6))
            self.register_buffer("ew", (ew - ew.mean(0)) / (ew.std(0) + 1e-6))
            self.fq = nn.Sequential(nn.Linear(eq.shape[1], hidden), nn.GELU(), nn.Linear(hidden, dim))
            self.fw = nn.Sequential(nn.Linear(ew.shape[1], hidden), nn.GELU(), nn.Linear(hidden, dim))
        else:
            self.vq = nn.Embedding(Q, dim)
            self.vw = nn.Embedding(N, dim)
            nn.init.normal_(self.vq.weight, std=0.1)
            nn.init.normal_(self.vw.weight, std=0.1)
        self.bq = nn.Parameter(torch.zeros(Q))

    def qvec(self):
        return self.fq(self.eq) if self.feature == "llm" else self.vq.weight

    def wvec(self):
        return self.fw(self.ew) if self.feature == "llm" else self.vw.weight

    def logits(self):          # [Q, N]
        return self.qvec() @ self.wvec().T / np.sqrt(self.qvec().shape[1]) + self.bq[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--embed", default=None)
    ap.add_argument("--word-embed", default=None)
    ap.add_argument("--feature", default="llm", choices=["llm", "id"])
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = load_table(a.table, a.embed if a.table != "synthetic" else None)
    sp = split_targets(t.n_words)
    A = torch.as_tensor(t.answers, dtype=torch.float32, device=a.device)
    eq = ew = None
    if a.feature == "llm":
        eq = torch.as_tensor(t.q_embed).float()
        if a.word_embed == "synthetic":
            ew = torch.randn(t.n_words, 64, generator=torch.Generator().manual_seed(0))
        else:
            z = np.load(a.word_embed, allow_pickle=True)
            assert list(z["questions"]) == list(t.words)
            ew = torch.as_tensor(z["embed"]).float()
    torch.manual_seed(0)
    m = AnswerModel(a.feature, t.n_questions, t.n_words, eq, ew).to(a.device)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    tr = torch.as_tensor(sp["train"], device=a.device)
    pos = A[:, tr].mean().clamp(1e-3, 1 - 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)   # questions are mostly 'no': balance the classes
    best, best_state = 1e9, None
    for ep in range(a.epochs):
        lg = m.logits()
        loss = lossf(lg[:, tr], A[:, tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 100 == 0 or ep == a.epochs - 1:
            with torch.no_grad():
                v = torch.as_tensor(sp["val"], device=a.device)
                vl = lossf(m.logits()[:, v], A[:, v]).item()
            if vl < best:
                best, best_state = vl, {k: x.detach().clone() for k, x in m.state_dict().items()}
    m.load_state_dict(best_state)
    with torch.no_grad():
        L = m.logits()
        P = (L > 0).float()
        rep = {"feature": a.feature}
        for name, idx in sp.items():
            idx = torch.as_tensor(idx, device=a.device)
            acc = (P[:, idx] == A[:, idx]).float().mean().item()
            # balanced accuracy (yes and no equally weighted)
            yes = A[:, idx] > 0.5
            bal = 0.5 * ((P[:, idx][yes] == 1).float().mean() + (P[:, idx][~yes] == 0).float().mean()).item()
            rep[f"{name}_accuracy"], rep[f"{name}_balanced_accuracy"] = acc, bal
        print(json.dumps(rep))
        np.savez_compressed(a.out, logits=L.cpu().numpy().astype(np.float32), words=np.array(t.words, dtype=object),
                            questions=np.array(t.questions, dtype=object), qvec=m.qvec().cpu().numpy(),
                            wvec=m.wvec().cpu().numpy(), bq=m.bq.detach().cpu().numpy(), report=json.dumps(rep))
        if a.feature == "llm":   # to read live summaries with the same question encoder
            np.savez_compressed(Path(a.out).with_suffix(".fq.npz"),
                                **{k: v.cpu().numpy() for k, v in m.fq.state_dict().items()},
                                eq_mu=eq.mean(0).numpy(), eq_sd=(eq.std(0) + 1e-6).numpy())
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

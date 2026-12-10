#!/usr/bin/env python
"""Frozen player-LLM features for every question in the bank.

Mean-pooled last hidden state of Qwen2.5-0.5B-Instruct (never trained) over the question
text, reduced with PCA to --dim dimensions.  The policy reads these through a small trainable
linear layer (feature_mode='llm'); the ablation 'id' replaces them by learned ID embeddings.

  python scripts/embed_questions.py --table data/table_qwen7b.npz --out data/qemb_qwen05b.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from marl_wordgame.data import Table  # noqa: E402
from marl_wordgame.llm import load_model, mean_pooled_hidden  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--player", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--words-out", default=None, help="also embed the dictionary words (pure mode: named guesses)")
    ap.add_argument("--labels", default=None, help="label table .npz: embed labels in the same PCA space")
    ap.add_argument("--labels-out", default=None)
    ap.add_argument("--split", default=None,
                    help="question split json: fit the PCA on the TRAINING questions only (clean unseen-question test)")
    a = ap.parse_args()
    t = Table.load(a.table)
    tok, model = load_model(a.player, a.device)
    E = mean_pooled_hidden(model, tok, t.questions, a.device)
    fit = torch.ones(len(t.questions), dtype=torch.bool)
    if a.split:
        train_q = set(json.loads(Path(a.split).read_text())["train"])
        fit = torch.tensor([q in train_q for q in t.questions])
        print(f"PCA fitted on {int(fit.sum())} training questions only")
    mu = E[fit].mean(0)
    Ef = E[fit] - mu
    U, S, V = torch.pca_lowrank(Ef, q=min(a.dim, Ef.shape[0] - 1, Ef.shape[1]), center=False)
    Z = ((E - mu) @ V).numpy().astype(np.float32)          # project ALL questions with the training PCA
    var = (S ** 2 / (Ef ** 2).sum()).sum().item()
    np.savez_compressed(a.out, questions=np.array(t.questions, dtype=object), embed=Z,
                        model=a.player, explained_var=var, pca_mu=mu.numpy(), pca_V=V.numpy())
    print(f"saved {a.out}: {Z.shape}, PCA keeps {var:.1%} of the variance")
    if a.words_out:
        EW = mean_pooled_hidden(model, tok, list(t.words), a.device)
        muw = EW.mean(0)
        _, SW, VW = torch.pca_lowrank(EW - muw, q=min(a.dim, EW.shape[0] - 1, EW.shape[1]), center=False)
        ZW = ((EW - muw) @ VW).numpy().astype(np.float32)
        np.savez_compressed(a.words_out, questions=np.array(t.words, dtype=object), embed=ZW, model=a.player)
        print(f"saved {a.words_out}: {ZW.shape} (dictionary words)")
    if a.labels:
        lt = Table.load(a.labels)
        EL = mean_pooled_hidden(model, tok, lt.questions, a.device)
        ZL = ((EL - mu) @ V).numpy().astype(np.float32)          # same centring and projection as the questions
        np.savez_compressed(a.labels_out, questions=np.array(lt.questions, dtype=object), embed=ZL,
                            model=a.player, explained_var=var)
        print(f"saved {a.labels_out}: {ZL.shape} (labels in the question PCA space)")


if __name__ == "__main__":
    main()

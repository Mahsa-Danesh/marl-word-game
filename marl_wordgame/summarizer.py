"""Live summaries for pure mode: the player's own frozen LLM writes a short summary of its questions and
answers, e.g. "Is it alive? Yes / Does it have four legs? Yes" -> "an animal with four legs".

The text is sent to the partner as is; the game never checks or changes it. The partner reads it through
the same frozen LLM: the summary is embedded (mean-pooled hidden state) and projected with the SAME PCA as
the question embeddings, so the partner's network sees summaries and questions in one space.
Summaries are cached by their facts (the same facts always give the same greedy summary).
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

PROMPT = ("You are a player in a guessing game about a secret object. These are the questions you asked and the "
          "answers you received:\n{facts}\nTell your teammate what these answers show about the object in ONE short "
          "phrase (1 to 6 words). Do not guess the object. Reply with the phrase only.")


def _facts_text(facts):
    return "\n".join(f"- {q} {'Yes' if a else 'No'}" for q, a in facts)


class LiveSummarizer:
    def __init__(self, model_name: str, embed_path: str, device, batch: int = 256, max_new: int = 16):
        from .llm import chat, load_model, mean_pooled_hidden
        self._chat, self._pool = chat, mean_pooled_hidden
        self.tok, self.model = load_model(model_name, str(device))
        self.device = str(device)
        z = np.load(embed_path, allow_pickle=True)
        assert "pca_mu" in z and "pca_V" in z, "re-run embed_questions.py (it now saves the PCA) with the same model"
        assert str(z["model"]) == model_name, f"embeddings were made with {z['model']}, summarizer is {model_name}"
        self.mu = torch.as_tensor(z["pca_mu"]).float()
        self.V = torch.as_tensor(z["pca_V"]).float()
        self.dim = self.V.shape[1]
        self.batch, self.max_new = batch, max_new
        self.cache: dict = {}
        self.calls = 0

    @torch.no_grad()
    def __call__(self, facts_list):
        keys = [tuple(f) for f in facts_list]
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        for s in range(0, len(todo), self.batch):
            chunk = todo[s:s + self.batch]
            prompts = [self._chat(self.tok, PROMPT.format(facts=_facts_text(k))) for k in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            texts = [self.tok.decode(g, skip_special_tokens=True).strip().split("\n")[0].strip(" .\"'") or "nothing"
                     for g in out[:, enc["input_ids"].shape[1]:]]
            emb = self._pool(self.model, self.tok, texts, self.device)
            emb = (emb.float() - self.mu) @ self.V
            for k, t, e in zip(chunk, texts, emb):
                self.cache[k] = (t, e, len(self.tok.encode(t, add_special_tokens=False)))
            self.calls += len(chunk)
        res = [self.cache[k] for k in keys]
        return [r[0] for r in res], torch.stack([r[1] for r in res]), torch.tensor([r[2] for r in res])


class FakeSummarizer:
    """For tests without an LLM: deterministic text and embedding per set of facts."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.calls = 0

    def __call__(self, facts_list):
        texts, embs = [], []
        for f in facts_list:
            h = int(hashlib.md5(repr(f).encode()).hexdigest()[:8], 16)
            g = torch.Generator().manual_seed(h)
            texts.append(f"summary of {len(f)} facts")
            embs.append(torch.randn(self.dim, generator=g))
            self.calls += 1
        return texts, torch.stack(embs), torch.tensor([3] * len(facts_list))


def make_summarizer(name: str | None, embed_path: str | None, device):
    if name in (None, "", "fake"):
        dim = 64
        if embed_path and embed_path != "synthetic":
            dim = int(np.load(embed_path, allow_pickle=True)["embed"].shape[1])
        return FakeSummarizer(dim)
    return LiveSummarizer(name, embed_path, device)

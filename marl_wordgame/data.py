"""Dictionary, question bank and the cached oracle answer table.

The whole game is driven by one boolean matrix ``answers[q, w]`` (question x word):
"what does the oracle answer to question q when the secret word is w".  It is
computed ONCE, offline, by the oracle LLM (``scripts/build_answer_table.py``) and
then the environment never calls an LLM again.  This is the simplification the
design choice: the oracle defines the truth, and caching it makes PPO cheap.

For development without a GPU there is ``synthetic_table`` which produces a table
with the same shape and similar statistics (correlated questions, uneven splits).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_words(path: str | Path = DATA / "words.txt", n: int | None = 1000, seed: int = 0) -> list[str]:
    words = [w.strip() for w in Path(path).read_text().splitlines() if w.strip() and not w.startswith("#")]
    words = list(dict.fromkeys(words))  # dedupe, keep order
    if n is not None and n < len(words):
        rng = random.Random(seed)
        words = sorted(rng.sample(words, n), key=words.index)
    return words


def load_questions(paths=(DATA / "questions.txt",)) -> list[str]:
    qs: list[str] = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                qs.append(line)
    return list(dict.fromkeys(qs))


def approx_token_len(text: str) -> int:
    """Cheap stand-in for the player tokenizer (used only without an LLM)."""
    return max(1, round(len(text.split()) * 1.3 + 1))


@dataclass
class Table:
    words: list[str]
    questions: list[str]
    answers: np.ndarray            # bool [Q, N]
    q_tokens: np.ndarray           # int  [Q]   token length of each question (player tokenizer)
    margin: np.ndarray | None = None   # float [Q, N] logit(Yes) - logit(No), optional
    q_embed: np.ndarray | None = None  # float [Q, D] frozen-LLM embedding of each question, optional
    meta: dict = field(default_factory=dict)

    @property
    def n_words(self) -> int:
        return len(self.words)

    @property
    def n_questions(self) -> int:
        return len(self.questions)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            words=np.array(self.words, dtype=object),
            questions=np.array(self.questions, dtype=object),
            answers=self.answers.astype(bool),
            q_tokens=self.q_tokens.astype(np.int32),
            margin=self.margin if self.margin is not None else np.zeros(0),
            meta=json.dumps(self.meta),
        )

    @staticmethod
    def load(path: str | Path, embed_path: str | Path | None = None) -> "Table":
        z = np.load(path, allow_pickle=True)
        margin = z["margin"] if z["margin"].size else None
        t = Table(
            words=list(z["words"]),
            questions=list(z["questions"]),
            answers=z["answers"].astype(bool),
            q_tokens=z["q_tokens"].astype(np.int64),
            margin=margin,
            meta=json.loads(str(z["meta"])),
        )
        if embed_path is not None:
            e = np.load(embed_path, allow_pickle=True)
            assert list(e["questions"]) == t.questions, "embedding file does not match the table's questions"
            t.q_embed = e["embed"].astype(np.float32)
        return t

    def filter_questions(self, max_tokens: int = 15, min_yes: int = 1) -> "Table":
        """Drop questions that are too long (> 15 tokens are rejected) or that
        give the same answer for every word (they can never split anything)."""
        yes = self.answers.sum(1)
        keep = (self.q_tokens <= max_tokens) & (yes >= min_yes) & (yes <= self.n_words - min_yes)
        idx = np.nonzero(keep)[0]
        return Table(
            words=self.words,
            questions=[self.questions[i] for i in idx],
            answers=self.answers[idx],
            q_tokens=self.q_tokens[idx],
            margin=None if self.margin is None else self.margin[idx],
            q_embed=None if self.q_embed is None else self.q_embed[idx],
            meta={**self.meta, "filtered_from": int(len(self.questions)), "max_tokens": max_tokens},
        )

    def subset_words(self, n: int, seed: int = 0) -> "Table":
        """Smaller dictionary (for quick first results, e.g. 256 words)."""
        if n >= self.n_words:
            return self
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(self.n_words, n, replace=False))
        return Table(
            words=[self.words[i] for i in idx],
            questions=self.questions,
            answers=self.answers[:, idx],
            q_tokens=self.q_tokens,
            margin=None if self.margin is None else self.margin[:, idx],
            q_embed=self.q_embed,
            meta={**self.meta, "word_subset": n},
        ).filter_questions(max_tokens=99)


def synthetic_table(n_words: int = 1000, n_questions: int = 330, n_clusters: int = 25,
                    dim: int = 24, embed_dim: int = 64, seed: int = 0) -> Table:
    """A stand-in answer table with realistic structure.

    Words live in clusters in a latent space (like semantic categories); each question
    is a random half-space whose threshold is chosen so that the fraction of 'yes'
    answers varies between ~2% and ~50% (real questions split the dictionary unevenly).
    The question embedding is a noisy copy of its normal vector, so it carries useful
    but imperfect information - like an LLM embedding would.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim)) * 2.0
    lab = rng.integers(0, n_clusters, n_words)
    z = centers[lab] + rng.normal(size=(n_words, dim))
    normals = rng.normal(size=(n_questions, dim))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    proj = z @ normals.T                                    # [N, Q]
    frac = rng.beta(0.8, 2.0, n_questions) * 0.48 + 0.02    # skewed towards unbalanced questions
    thr = np.array([np.quantile(proj[:, j], 1 - frac[j]) for j in range(n_questions)])
    answers = (proj > thr).T                                # [Q, N]
    noise = rng.random(answers.shape) < 0.03                # oracle noise
    answers = answers ^ noise
    q_tokens = rng.integers(5, 13, n_questions)
    mix = rng.normal(size=(dim + 1, embed_dim))
    q_embed = np.concatenate([normals, thr[:, None] / 3], 1) @ mix + 0.5 * rng.normal(size=(n_questions, embed_dim))
    words = [f"word{i:04d}" for i in range(n_words)]
    questions = [f"Q{j:03d}?" for j in range(n_questions)]
    t = Table(words, questions, answers, q_tokens, None, q_embed.astype(np.float32),
              meta={"oracle": "synthetic", "seed": seed})
    return t.filter_questions(max_tokens=15)


def synthetic_labels(t: Table, n_labels: int = 60, seed: int = 1) -> Table:
    """Stand-in label bank for tests: each label is the 'yes' set of one question or the intersection of
    two, with random embeddings and 1-3 tokens."""
    rng = np.random.default_rng(seed)
    sets, names = [], []
    while len(sets) < n_labels:
        i, j = rng.integers(0, t.n_questions, 2)
        s_ = t.answers[i] & (t.answers[j] if rng.random() < 0.5 else True)
        if 0.005 * t.n_words <= s_.sum() <= 0.9 * t.n_words:
            sets.append(s_)
            names.append(f"label{len(names)}")
    emb = rng.normal(size=(n_labels, t.q_embed.shape[1] if t.q_embed is not None else 64)).astype(np.float32)
    return Table(t.words, names, np.array(sets), rng.integers(1, 4, n_labels), None, emb, meta={"oracle": "synthetic"})


def split_targets(n_words: int, seed: int = 0, frac=(0.7, 0.1, 0.2)) -> dict[str, np.ndarray]:
    """70/10/20 split of *targets* (hidden words). All words always stay in the
    dictionary / search space; only which word can be drawn as the secret changes.
    The policy never sees word identities in its guess features, so it cannot learn
    to avoid held-out words."""
    rng = np.random.default_rng(seed + 12345)
    perm = rng.permutation(n_words)
    a = int(frac[0] * n_words)
    b = a + int(frac[1] * n_words)
    return {"train": np.sort(perm[:a]), "val": np.sort(perm[a:b]), "test": np.sort(perm[b:])}


def drop_questions(t: Table, pattern: str) -> Table:
    """Remove questions whose text matches the regex (e.g. unreliable spelling questions)."""
    import re
    keep = np.array([re.search(pattern, q, flags=re.I) is None for q in t.questions])
    idx = np.nonzero(keep)[0]
    return Table(t.words, [t.questions[i] for i in idx], t.answers[idx], t.q_tokens[idx],
                 None if t.margin is None else t.margin[idx], None if t.q_embed is None else t.q_embed[idx],
                 meta={**t.meta, "dropped_pattern": pattern, "dropped": int((~keep).sum())})


def load_table(spec: str, embed: str | None = None, n_words: int | None = None, seed: int = 0,
               drop_pattern: str | None = None) -> Table:
    """``spec`` is either 'synthetic' or a path to an .npz produced by build_answer_table.py."""
    if spec == "synthetic":
        t = synthetic_table(n_words=n_words or 1000, seed=seed)
    else:
        t = Table.load(spec, embed).filter_questions(max_tokens=15)
        if drop_pattern:
            t = drop_questions(t, drop_pattern)
        if n_words:
            t = t.subset_words(n_words, seed=seed)
    return t

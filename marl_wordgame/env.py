"""Batched two-player hidden-word game (Dec-POMDP with costly communication).

Everything is a tensor of shape [B, ...] so thousands of episodes run in parallel on a
GPU.  The oracle is the cached answer table ``A[q, w]`` (see data.py).

Turn structure: players alternate (random starter); at each step only the *current*
player acts.  Episode ends on GUESS or at the horizon H = 3 * B_q (timeout = wrong).

Fixed-size action set with masking:

    index                     action        valid when
    [0, M)                    ASK(cand m)   question unknown to me, I have >=1 question and enough tokens
    [M, M+S)                  SHARE(slot j) slot j holds one of MY verified (question, answer) pairs,
                                            not yet shared, enough tokens (cost = len(q) + 1 tokens)
    [M+S, M+S+G)              GUESS(k)      only when |C_i| <= G: the k-th displayed consistent word
    M+S+G                     PASS          always (free)

A player can NOT guess before its own search space has at most G (=10) words.  Shares
are always verified pairs - free-text messages are not part of the main design.

What player i observes (``observe``): its own budgets, the turn, |C_i| where C_i is the
set of words consistent with its own answers AND the pairs its partner shared, numeric
features of its M candidate questions computed on C_i, its own question-answer slots,
and the displayed words.  It never sees the hidden word, the partner's private answers
or the partner's budgets.  ``global_state`` (both players + team space) is only used by
the centralized critic during training.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .config import EnvConfig, RewardConfig
from .data import Table

# Sizes of the feature vectors the actor receives:
# N_SCAL = 13 scalar 'dashboard' numbers (see _scalars), N_CAND = 4 numbers per offered question,
# N_SLOT = 8 per own answered pair, N_GUESS = 2 per guess slot, N_GLOBAL_EXTRA = 5 team numbers (critic only).
N_SCAL = 13
N_CAND = 4
N_SLOT = 8
N_GUESS = 2
N_GLOBAL_EXTRA = 5
N_SUM = 3      # summary-candidate features: token cost, valid, specificity (hidden in hide_split mode)
N_IN = 4       # inbox features: exists, is-summary, answer, recency


# Binary entropy H2(p) in bits: how uncertain a yes/no answer is (1 bit when p = 0.5).
# Only a hint feature: it is set to 0 in the main game (Study 1, no hints).
def _h2(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))


class WordGameEnv:
    def __init__(self, table: Table, cfg: EnvConfig, rcfg: RewardConfig, n_envs: int,
                 targets: np.ndarray, device: str = "cpu", seed: int = 0, allowed_q: np.ndarray | None = None,
                 labels: Table | None = None, allowed_labels: np.ndarray | None = None, summarizer=None,
                 answer_model: dict | None = None):
        assert cfg.max_slots >= cfg.budget_q
        self.cfg, self.rcfg, self.B, self.device = cfg, rcfg, n_envs, torch.device(device)
        # A[q, w] = cached oracle answer (True = yes) of question q for word w: 322 questions x 1000 words.
        # Qwen2.5-7B answered every pair once before training; during training the game only looks it up.
        self.A = torch.as_tensor(table.answers, dtype=torch.bool, device=self.device)   # [Q, N]
        self.Af = self.A.float()
        self.Q, self.N = self.A.shape
        # token length of every question (used for the token budget and the token cost)
        self.qlen = torch.as_tensor(table.q_tokens, dtype=torch.long, device=self.device)
        yes = self.Af.sum(1)
        self.bits_yes = torch.log2(self.N / yes.clamp(min=1))         # info of a 'yes' over the full dictionary
        self.bits_no = torch.log2(self.N / (self.N - yes).clamp(min=1))
        self.log2N = math.log2(self.N)
        self.targets = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        # question pool offered as candidates (train/test question split); default: the whole bank
        self.allowed_q = (torch.ones(self.Q, dtype=torch.bool, device=self.device) if allowed_q is None
                          else torch.as_tensor(allowed_q, dtype=torch.bool, device=self.device))
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.M, self.S, self.G = cfg.n_candidates, cfg.max_slots, cfg.display_k
        # summary labels: a second oracle table (label x word); item ids of labels are offset by Q
        if labels is not None:
            self.Lset = torch.as_tensor(labels.answers, dtype=torch.bool, device=self.device)   # [L, N]
            self.llen = torch.as_tensor(labels.q_tokens, dtype=torch.long, device=self.device)
            self.L = self.Lset.shape[0]
            self.K = cfg.n_summary
            self.lspec = torch.log2(self.N / self.Lset.float().sum(1).clamp(min=1)) / self.log2N
            self.allowed_l = (torch.ones(self.L, dtype=torch.bool, device=self.device) if allowed_labels is None
                              else torch.as_tensor(allowed_labels, dtype=torch.bool, device=self.device))
        else:
            self.L, self.K = 0, 0
        self.pure = cfg.pure
        self.summarizer = summarizer
        self.qtext = list(table.questions)
        if self.pure:
            # no menu: every question is an action; guesses name any dictionary word; summaries are written live
            self.M, self.G = self.Q, self.N
            self.L = 0
            self.K = 1 if (summarizer is not None and cfg.share_mode in ("summaries", "both")) else 0
            self.qidx = torch.arange(self.Q, device=self.device)
            self.widx = torch.arange(self.N, device=self.device)
        # the players' OWN answer model (pure mode): predicted P(yes | question, word) from frozen-LLM embeddings,
        # trained on training words only. Used to keep each player's belief over the dictionary from its own
        # evidence; this is the player's reasoning (computed here for speed), not information from the game.
        self.am = None
        if answer_model is not None:
            F = torch.as_tensor(answer_model["logits"], dtype=torch.float32, device=self.device)   # [Q, N]
            self.am = {"LY": torch.nn.functional.logsigmoid(F), "LN": torch.nn.functional.logsigmoid(-F),
                       "Y": torch.sigmoid(F), "summ": answer_model.get("summ")}
            Y = self.am["Y"].clamp(1e-6, 1 - 1e-6)
            self.am["YlogY"], self.am["NlogN"] = Y * torch.log(Y), (1 - Y) * torch.log(1 - Y)
        self.R = self.S if self.pure else 2 * self.S         # inbox capacity (received pairs + summaries)
        self.D = summarizer.dim if summarizer is not None else 0
        self.off_share, self.off_sum = self.M, self.M + self.S
        self.off_guess = self.M + self.S + self.K
        self.n_actions = self.M + self.S + self.K + self.G + 1
        self.H, self.Bq, self.Bt = cfg.horizon, cfg.budget_q, cfg.budget_t
        self.ar = torch.arange(self.B, device=self.device)
        self.word_order = torch.arange(self.N, device=self.device, dtype=torch.float32) / self.N

    # ------------------------------------------------------------------ helpers
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    # ---- Knowledge sets: boolean masks over the 1000 words, per game b and player p ----
    # own[b, p]  : words consistent with the answers player p ASKED itself
    # recv[b, p] : words consistent with the pairs the partner SHARED with p
    # C_p    = own & recv          -> the words player p still considers possible (its search space)
    # C_team = own[0] & own[1]     -> what the team would know if everything were shared (used for credit)
    def know(self, p: torch.Tensor) -> torch.Tensor:
        """C_p: words consistent with p's own answers and the pairs shared with p. [B, N]"""
        return self.own[self.ar, p] & self.recv[self.ar, p]

    def team_space(self) -> torch.Tensor:
        """C_team: consistent with the answers obtained by EITHER player (shared or not)."""
        return self.own[:, 0] & self.own[:, 1]

    # Credit for shrinking a word set from `before` to `after` words:
    #   relative (default): rho = 1 - after/before   e.g. 1000 -> 300 words gives 0.7
    #   bits (B_bits ablation, reward E): rho = 0.5 * log2(before/after)
    def _rho(self, before: torch.Tensor, after: torch.Tensor, form: str | None = None) -> torch.Tensor:
        form = form or self.rcfg.rho_form
        b, a = before.float().clamp(min=1), after.float().clamp(min=1)
        if form == "relative":
            return 1.0 - a / b
        return 0.5 * torch.log2(b / a)

    # ------------------------------------------------------------------ reset
    def reset(self, targets: torch.Tensor | None = None, starters: torch.Tensor | None = None):
        B, N, Q, S, dev = self.B, self.N, self.Q, self.S, self.device
        # New batch of games: a hidden word per game, drawn from the TRAINING words with replacement
        # (so a word can appear more than once in the 1024 games), and a random starting player.
        # During evaluation fixed targets and starters are passed in, so all runs play identical games.
        if targets is None:
            targets = self.targets[torch.randint(len(self.targets), (B,), generator=self.gen, device=dev)]
        if starters is None:
            starters = torch.randint(2, (B,), generator=self.gen, device=dev)
        self.w = targets.to(dev).long()
        self.cur = starters.to(dev).long().clone()
        # At the start every word is possible for both players (all masks True).
        self.own = torch.ones(B, 2, N, dtype=torch.bool, device=dev)
        self.recv = torch.ones(B, 2, N, dtype=torch.bool, device=dev)
        self.asked = torch.zeros(B, 2, Q, dtype=torch.bool, device=dev)
        self.recvq = torch.zeros(B, 2, Q, dtype=torch.bool, device=dev)
        self.slots_q = torch.zeros(B, 2, S, dtype=torch.long, device=dev)
        self.slots_ans = torch.zeros(B, 2, S, dtype=torch.bool, device=dev)
        self.slots_shared = torch.zeros(B, 2, S, dtype=torch.bool, device=dev)
        self.slots_gain = torch.zeros(B, 2, S, device=dev)
        self.n_slots = torch.zeros(B, 2, dtype=torch.long, device=dev)
        self.q_left = torch.full((B, 2), self.Bq, dtype=torch.long, device=dev)
        self.tok_left = torch.full((B, 2), self.Bt, dtype=torch.long, device=dev)
        self.t = torch.zeros(B, dtype=torch.long, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.inbox_item = torch.zeros(B, 2, self.R, dtype=torch.long, device=dev)   # question id or Q + label id
        self.inbox_ans = torch.zeros(B, 2, self.R, dtype=torch.bool, device=dev)
        self.inbox_lab = torch.zeros(B, 2, self.R, dtype=torch.bool, device=dev)
        self.n_inbox = torch.zeros(B, 2, dtype=torch.long, device=dev)
        self.sent_label = torch.zeros(B, 2, max(self.L, 1), dtype=torch.bool, device=dev)
        self.inbox_emb = torch.zeros(B, 2, self.R, max(self.D, 1), device=dev)
        self.n_summarized = torch.zeros(B, 2, dtype=torch.long, device=dev)
        self.logb = torch.zeros(B, 2, N, device=dev)        # each player's own log-belief over the dictionary
        self.summary_log = [[] for _ in range(B)] if self.pure and self.K else None
        # episode statistics (for metrics, independent of the reward condition)
        z2 = lambda: torch.zeros(B, 2, device=dev)  # noqa: E731
        self.st = {
            "n_ask": z2(), "n_share": z2(), "tok_used": z2(), "cost": z2(), "qscore": z2(),
            "ret": z2(), "useful_share": z2(), "dup_ask": z2(), "n_summary": z2(), "useful_summary": z2(),
            "success": torch.zeros(B, device=dev), "timeout": torch.zeros(B, device=dev),
            "guesser": torch.full((B,), -1.0, device=dev), "steps": torch.zeros(B, device=dev),
            "log2C_guess": torch.full((B,), float("nan"), device=dev),
            "log2C_team_end": torch.zeros(B, device=dev),
            "starter": starters.float().clone(),
        }
        self._new_candidates()
        return self.observe()

    # ------------------------------------------------------------------ candidates
    def _new_candidates(self):
        """Emulates the frozen-LLM proposer: M questions not yet known to the current
        player, preferring ones that split its current search space (mode 'informative').
        Quality still varies a lot, so the policy has to learn which one to ask.
        In pure mode there is no menu: every question not yet asked (or received) is allowed."""
        p = self.cur
        if self.pure:
            known = self.asked[self.ar, p] | self.recvq[self.ar, p]
            self.cands = self.qidx.expand(self.B, -1)
            self.cand_valid = ~known & self.allowed_q[None, :] & (self.q_left[self.ar, p] > 0)[:, None]
            self.csize_cur = self.know(p).sum(1)
            if self.K:
                ok = self.cfg.allow_share and self.cfg.share_mode in ("summaries", "both")
                self.sum_valid = ((self.n_slots[self.ar, p] > self.n_summarized[self.ar, p]) & ok)[:, None]
            return
        know = self.know(p)
        csize = know.sum(1)
        # cnt[b, q] = how many of MY possible words would answer 'yes' to question q
        cnt = know.float() @ self.Af.T                                  # [B, Q] yes-count on C_p
        known = self.asked[self.ar, p] | self.recvq[self.ar, p]
        afford = self.qlen[None, :] <= self.tok_left[self.ar, p][:, None]
        # The question MENU (8 questions) for the player whose turn it is:
        #   score = random noise in [0, 1) + 1 if the question is unknown to me + 2 if it is 'informative'
        #   (my possible words disagree on it: some yes, some no, so any answer removes words).
        # The hidden word is NOT used here. Known, unaffordable or disallowed questions get -1
        # and are never offered; the 8 highest scores form the menu. A slot is valid if its score >= 1.
        score = self._rand(self.B, self.Q) + (~known).float()
        if self.cfg.candidate_mode == "informative":
            informative = (cnt > 0) & (cnt < csize[:, None].float())
            score = score + 2.0 * informative.float()
        score = torch.where(afford & ~known & self.allowed_q[None, :], score, torch.full_like(score, -1.0))
        vals, idx = score.topk(self.M, dim=1)
        self.cands = idx
        self.cand_valid = (vals >= 1.0) & (self.q_left[self.ar, p] > 0)[:, None]
        self.cand_yes = cnt.gather(1, idx)
        self.csize_cur = csize
        if self.K:
            self._new_summaries(p, know)

    def _new_summaries(self, p, know):
        """Summary labels the current player may share: only labels IMPLIED by what it knows (every word
        still possible for it belongs to the label), so a summary is true by construction. The most
        specific implied labels are offered first."""
        outside = know.float() @ (~self.Lset).float().T                  # [B, L] my words NOT in the label
        implied = outside <= (1.0 - self.cfg.summary_cover) * know.sum(1, keepdim=True).float() + 1e-6
        fresh = implied & ~self.sent_label[self.ar, p] & self.allowed_l[None, :]
        afford = (self.llen + 1)[None, :] <= self.tok_left[self.ar, p][:, None]
        score = torch.where(fresh & afford, 2.0 + self.lspec[None, :] + 0.01 * self._rand(self.B, self.L),
                            torch.full((self.B, self.L), -1.0, device=self.device))
        vals, idx = score.topk(min(self.K, self.L), dim=1)
        if idx.shape[1] < self.K:                                       # tiny label banks (tests)
            pad = self.K - idx.shape[1]
            idx = torch.cat([idx, idx[:, :1].expand(-1, pad)], 1)
            vals = torch.cat([vals, torch.full((self.B, pad), -1.0, device=self.device)], 1)
        self.sums = idx
        allowed = self.cfg.allow_share and self.cfg.share_mode in ("summaries", "both")
        self.sum_valid = (vals >= 2.0) & allowed

    def display(self, p: torch.Tensor):
        know = self.know(p)
        # Guess slots: only when I have <= 10 possible words; they are shown lowest word index first.
        # The player sees only [valid, 1/|C_p|] per slot (see observe), never the word itself.
        key = know.float() * 2.0 - self.word_order[None, :]
        idx = key.topk(self.G, dim=1).indices                            # lowest-index consistent words
        csize = know.sum(1)
        valid = know.gather(1, idx) & (csize <= self.G)[:, None]
        return idx, valid, csize

    # ------------------------------------------------------------------ observations
    def _scalars(self, p: torch.Tensor, hide: bool = False) -> torch.Tensor:
        ar = self.ar
        # The 13 scalars = the player's 'dashboard', each normalised to about [0, 1]:
        #   1 questions left   2 tokens left   3 time used   4 time left
        #   5 log2|C_p| / log2(1000)  (1 = start, 0 = answer found)
        #   6 |C_p| <= 10 (can guess)   7 |C_p| == 1 (certain)
        #   8 pairs received   9 pairs I shared   10 pairs I own   11 pairs not yet shared
        #  12 budget B_q / 20  13 is it my turn
        csize = self.know(p).sum(1).float()
        n_sl = self.n_slots[ar, p].float()
        n_sh = self.slots_shared[ar, p].sum(1).float()
        f = [
            self.q_left[ar, p] / self.Bq,
            self.tok_left[ar, p] / self.Bt,
            self.t / self.H,
            (self.H - self.t) / self.H,
            torch.log2(csize.clamp(min=1)) / self.log2N,
            (csize <= self.G).float(),
            (csize == 1).float(),
            self.recvq[ar, p].sum(1) / self.Bq,
            n_sh / self.Bq,
            n_sl / self.Bq,
            (n_sl - n_sh) / self.Bq,
            torch.full_like(csize, self.Bq / 20.0),
            (self.cur == p).float(),
        ]
        if hide:   # the player no longer sees how many words are left
            f[4], f[5], f[6] = (torch.zeros_like(csize),) * 3
            f[7] = self.n_inbox[ar, p].float() / self.Bq
        return torch.stack([x.float() for x in f], 1)

    def global_state(self) -> torch.Tensor:
        # Global state, used ONLY by the MAPPO critic during training (actors never see it):
        # both players' 13 scalars (26) + 5 team numbers (log2 team space, <= 10, == 1, whose turn) = 31.
        # The critic appends a one-hot player id -> 33 inputs.
        team = self.team_space().sum(1).float()
        extra = torch.stack([
            torch.log2(team.clamp(min=1)) / self.log2N, (team <= self.G).float(), (team == 1).float(),
            (self.cur == 0).float(), (self.cur == 1).float()], 1)
        zero = torch.zeros_like(self.cur)
        return torch.cat([self._scalars(zero), self._scalars(zero + 1), extra], 1)

    def _observe_pure(self) -> dict:
        """Only: my questions + answers, what my partner sent me, and how many questions I have left."""
        p, ar, dev = self.cur, self.ar, self.device
        sq, sans = self.slots_q[ar, p], self.slots_ans[ar, p]
        exists = torch.arange(self.S, device=dev)[None, :] < self.n_slots[ar, p][:, None]
        shared = self.slots_shared[ar, p]
        recency = (self.n_slots[ar, p][:, None] - 1 - torch.arange(self.S, device=dev)[None]).clamp(min=0) / self.S
        z = torch.zeros_like(recency)
        slot_num = torch.stack([exists.float(), shared.float(), (sans & exists).float(), (self.qlen[sq] + 1) / 15.0,
                                z, z, z, recency * exists], -1)
        slot_valid = exists & ~shared
        if not self.cfg.allow_share or self.cfg.share_mode == "summaries":
            slot_valid = torch.zeros_like(slot_valid)
        ni = self.n_inbox[ar, p]
        iex = torch.arange(self.R, device=dev)[None, :] < ni[:, None]
        irec = (ni[:, None] - 1 - torch.arange(self.R, device=dev)[None]).clamp(min=0) / self.R
        inbox_num = torch.stack([iex.float(), (self.inbox_lab[ar, p] & iex).float(),
                                 (self.inbox_ans[ar, p] & iex).float(), irec * iex], -1)
        scal = torch.zeros(self.B, 13, device=dev)
        scal[:, 0] = self.q_left[ar, p].float() / 20.0                   # the only number the GAME gives
        extra = {}
        if self.am is not None:   # the player's own inference from its own evidence and its own answer model
            lb = torch.log_softmax(self.logb[ar, p], -1)
            pbel = lb.exp()
            H = -(pbel * lb).sum(-1)
            scal[:, 1] = H / math.log(self.N)
            scal[:, 2] = pbel.max(-1).values
            Y, plb = self.am["Y"], pbel * lb
            py = (pbel @ Y.T).clamp(1e-6, 1 - 1e-6)                     # P(answer yes) for every question [B, Q]
            sy = plb @ Y.T + pbel @ self.am["YlogY"].T                   # sum p y log(p y)
            sn = plb @ (1 - Y).T + pbel @ self.am["NlogN"].T
            Hy = torch.log(py) - sy / py
            Hn = torch.log(1 - py) - sn / (1 - py)
            gain = (H[:, None] - py * Hy - (1 - py) * Hn).clamp(min=0) / math.log(2)   # expected bits per question
            extra = {"belief": lb, "ask_gain": gain}
        if self.K:
            sum_valid = self.sum_valid
            sum_num = torch.stack([torch.zeros_like(sum_valid, dtype=torch.float), sum_valid.float(),
                                   torch.zeros_like(sum_valid, dtype=torch.float)], -1)
        else:
            sum_valid = torch.zeros(self.B, 0, dtype=torch.bool, device=dev)
            sum_num = torch.zeros(self.B, 0, 3, device=dev)
        mask = torch.cat([self.cand_valid, slot_valid, sum_valid, torch.ones(self.B, self.N, dtype=torch.bool, device=dev),
                          torch.ones(self.B, 1, dtype=torch.bool, device=dev)], 1)
        obs = {**extra, "scal": scal, "cand_num": torch.zeros(self.B, 0, 4, device=dev),
               "cand_q": torch.zeros(self.B, 0, dtype=torch.long, device=dev),
               "slot_num": slot_num, "slot_q": sq, "sum_num": sum_num,
               "sum_q": torch.zeros(self.B, self.K, dtype=torch.long, device=dev),
               "inbox_num": inbox_num, "inbox_q": self.inbox_item[ar, p],
               "guess_num": torch.zeros(self.B, 0, 2, device=dev), "mask": mask,
               "gstate": self.global_state(), "cur": p.clone()}
        if self.D:
            obs["inbox_emb"] = self.inbox_emb[ar, p]
        obs["_aux_know"] = self.know(p)        # training-only target for the auxiliary loss; never fed to the actor
        self._display = self.widx.expand(self.B, -1)
        return obs

    def observe(self) -> dict:
        if self.pure:
            return self._observe_pure()
        p, ar = self.cur, self.ar
        hide = self.cfg.hide_split
        csize = self.csize_cur.float().clamp(min=1)
        # candidates
        py = self.cand_yes / csize[:, None]
        nohint = hide or self.cfg.no_hints
        if nohint:
            py = torch.zeros_like(py)
        # Features of each offered question: [yes-fraction, split entropy, length / 15, valid].
        # In Study 1 (no_hints) the first two are 0: the player must judge a question from its LLM embedding.
        cand_num = torch.stack([py, _h2(py) * (not nohint), self.qlen[self.cands] / 15.0, self.cand_valid.float()], -1)
        # own slots
        sq = self.slots_q[ar, p]
        sans = self.slots_ans[ar, p]
        exists = torch.arange(self.S, device=self.device)[None, :] < self.n_slots[ar, p][:, None]
        shared = self.slots_shared[ar, p]
        gbits = torch.where(sans, self.bits_yes[sq], self.bits_no[sq]) / self.log2N
        told = self.recvq[ar, p].gather(1, sq) & exists
        recency = (self.n_slots[ar, p][:, None] - 1 - torch.arange(self.S, device=self.device)[None]).clamp(min=0) / self.S
        gain = self.slots_gain[ar, p]
        if hide or self.cfg.no_hints:
            gbits, gain = torch.zeros_like(gbits), torch.zeros_like(gain)
        # Features of each of MY answered pairs (8): exists, already shared, answer yes/no, share cost,
        # two informativeness hints (0 in Study 1), partner already knows it, how recent.
        slot_num = torch.stack([exists.float(), shared.float(), sans.float(), (self.qlen[sq] + 1) / 15.0,
                                gbits * exists, gain, told.float(), recency * exists], -1)
        slot_valid = exists & ~shared & ((self.qlen[sq] + 1) <= self.tok_left[ar, p][:, None])
        if not self.cfg.allow_share or self.cfg.share_mode == "summaries":
            slot_valid = torch.zeros_like(slot_valid)
        # summaries I may share (labels implied by what I know)
        if self.K:
            sum_num = torch.stack([(self.llen[self.sums] + 1) / 15.0, self.sum_valid.float(),
                                   self.lspec[self.sums] * (not hide) * self.sum_valid.float()], -1)
            sum_item, sum_valid = self.sums + self.Q, self.sum_valid
        else:
            sum_num = torch.zeros(self.B, 0, N_SUM, device=self.device)
            sum_item = torch.zeros(self.B, 0, dtype=torch.long, device=self.device)
            sum_valid = torch.zeros(self.B, 0, dtype=torch.bool, device=self.device)
        # inbox: everything my partner told me (pairs and summaries), with its text embedding
        ni = self.n_inbox[ar, p]
        iex = torch.arange(self.R, device=self.device)[None, :] < ni[:, None]
        irec = (ni[:, None] - 1 - torch.arange(self.R, device=self.device)[None]).clamp(min=0) / self.R
        # Inbox = what my partner shared with me: exists, is-summary, answer, how recent.
        inbox_num = torch.stack([iex.float(), (self.inbox_lab[ar, p] & iex).float(),
                                 (self.inbox_ans[ar, p] & iex).float(), irec * iex], -1)
        # guesses
        disp, gvalid, gsize = self.display(p)
        if hide:   # one "guess now" action: the env guesses a random word still possible for me
            gvalid = torch.zeros_like(gvalid)
            gvalid[:, 0] = True
            guess_num = torch.zeros(self.B, self.G, 2, device=self.device)
            guess_num[:, 0, 0] = 1.0
        else:
            guess_num = torch.stack([gvalid.float(), gvalid.float() / gsize.float().clamp(min=1)[:, None]], -1)
        # Action mask (True = allowed), in action order:
        # [8 ASK | 20 SHARE | summaries (none in the main game) | 10 GUESS | PASS] = 39 actions.
        mask = torch.cat([self.cand_valid, slot_valid, sum_valid, gvalid,
                          torch.ones(self.B, 1, dtype=torch.bool, device=self.device)], 1)
        self._display = disp
        return {
            "scal": self._scalars(p, hide), "cand_num": cand_num, "cand_q": self.cands, "slot_num": slot_num,
            "slot_q": sq, "sum_num": sum_num, "sum_q": sum_item, "inbox_num": inbox_num,
            "inbox_q": self.inbox_item[ar, p], "guess_num": guess_num, "mask": mask,
            "gstate": self.global_state(), "cur": p.clone(),
        }

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor):
        cfg, rc, ar = self.cfg, self.rcfg, self.ar
        M, S, G = self.M, self.S, self.G
        p, o = self.cur, 1 - self.cur
        alive = ~self.done
        rew = torch.zeros(self.B, 2, device=self.device)
        step_cost = torch.zeros(self.B, device=self.device)
        tok_spent = torch.zeros(self.B, dtype=torch.long, device=self.device)
        team_before = self.team_space().sum(1)

        # ===== One step of ALL B games at once. Only the current player p acts; o is the partner. =====
        # rew[b, i] holds the reward of BOTH players at this step: the partner can also get a reward
        # (for example the win when p guesses correctly under a shared reward).
        # ---------------- ASK
        is_ask = alive & (a < M)
        q = self.cands.gather(1, a.clamp(0, M - 1)[:, None]).squeeze(1)
        ans = self.A[q, self.w]
        match = self.A[q] == ans[:, None]
        kb = self.know(p).sum(1)
        # ASK: the oracle answers (ans = A[q, hidden word]); I keep only my words with the same answer.
        self.own[ar, p] = torch.where(is_ask[:, None], self.own[ar, p] & match, self.own[ar, p])
        ka = self.know(p).sum(1)
        team_after = self.team_space().sum(1)
        # Question credit rho is measured on the TEAM space: asking what the partner already asked
        # removes nothing from the team space, so it earns 0 credit.
        rho = self._rho(team_before, team_after) * is_ask
        rho_rel = self._rho(team_before, team_after, "relative") * is_ask
        self.st["dup_ask"][ar, p] += (is_ask & self.asked[ar, o, q]).float()
        self.asked[ar, p, q] |= is_ask
        j_new = self.n_slots[ar, p].clamp(max=S - 1)
        # store the (question, answer) pair in my next slot, so that I can SHARE it later
        self.slots_q[ar, p, j_new] = torch.where(is_ask, q, self.slots_q[ar, p, j_new])
        self.slots_ans[ar, p, j_new] = torch.where(is_ask, ans, self.slots_ans[ar, p, j_new])
        self.slots_gain[ar, p, j_new] = torch.where(is_ask, self._rho(kb, ka, "relative"), self.slots_gain[ar, p, j_new])
        self.n_slots[ar, p] += is_ask.long()
        self.q_left[ar, p] -= is_ask.long()
        if self.am is not None:
            upd = torch.where(ans[:, None], self.am["LY"][q], self.am["LN"][q])
            self.logb[ar, p] += upd * is_ask[:, None]
        # cost of asking = kappa_q (0.05) per question + kappa_t (0.002) per token (applied below);
        # about 0.06 for an average question (6.3 tokens in the main bank)
        tok_spent += self.qlen[q] * is_ask
        step_cost += cfg.kappa_q * is_ask.float()

        # ---------------- SHARE
        is_share = alive & (a >= M) & (a < M + S)
        j = (a - M).clamp(0, S - 1)
        sq = self.slots_q[ar, p, j]
        sans = self.slots_ans[ar, p, j]
        smatch = self.A[sq] == sans[:, None]
        pb = self.know(o).sum(1)
        # SHARE: my stored pair j is sent to the partner o, whose received set is filtered by it.
        # It costs tokens only (question length + 1 for the answer) and uses no question from the budget.
        self.recv[ar, o] = torch.where(is_share[:, None], self.recv[ar, o] & smatch, self.recv[ar, o])
        pa = self.know(o).sum(1)
        # share_rho = how much the share shrank the PARTNER's space (paid only under B+share)
        share_rho = self._rho(pb, pa) * is_share
        self.recvq[ar, o, sq] |= is_share
        self.slots_shared[ar, p, j] |= is_share
        tok_spent += (self.qlen[sq] + 1) * is_share
        self.st["useful_share"][ar, p] += (is_share & (pa < pb)).float()
        if self.am is not None:
            upd = torch.where(sans[:, None], self.am["LY"][sq], self.am["LN"][sq])
            self.logb[ar, o] += upd * is_share[:, None]
        self._to_inbox(o, is_share, sq, sans, torch.zeros_like(is_share))

        # ---------------- SHARE-SUMMARY (a label implied by what I know)
        if self.K and not self.pure:
            is_sum = alive & (a >= self.off_sum) & (a < self.off_guess)
            lab = self.sums.gather(1, (a - self.off_sum).clamp(0, self.K - 1)[:, None]).squeeze(1)
            pb2 = self.know(o).sum(1)
            self.recv[ar, o] = torch.where(is_sum[:, None], self.recv[ar, o] & self.Lset[lab], self.recv[ar, o])
            pa2 = self.know(o).sum(1)
            share_rho = share_rho + self._rho(pb2, pa2) * is_sum
            self.sent_label[ar, p, lab] |= is_sum
            tok_spent += (self.llen[lab] + 1) * is_sum
            self.st["n_summary"][ar, p] += is_sum.float()
            self.st["useful_summary"][ar, p] += (is_sum & (pa2 < pb2)).float()
            self._to_inbox(o, is_sum, lab + self.Q, torch.ones_like(is_sum), torch.ones_like(is_sum))

        # ---------------- SUMMARIZE (pure mode: my own LLM writes a summary of my Q&A; the game never checks it)
        if self.pure and self.K:
            is_sum = alive & (a == self.off_sum)
            idx = torch.nonzero(is_sum).squeeze(1).tolist()
            if idx:
                facts = []
                for b in idx:
                    pb_, n_ = int(p[b]), int(self.n_slots[b, p[b]])
                    facts.append([(self.qtext[int(self.slots_q[b, pb_, j])], bool(self.slots_ans[b, pb_, j]))
                                  for j in range(n_)])
                texts, emb, ntok = self.summarizer(facts)
                bi = torch.tensor(idx, device=self.device)
                ob, pp = o[bi], p[bi]
                j = self.n_inbox[bi, ob].clamp(max=self.R - 1)
                self.inbox_emb[bi, ob, j] = emb.to(self.device).float()
                self.inbox_lab[bi, ob, j] = True
                self.inbox_ans[bi, ob, j] = True
                self.inbox_item[bi, ob, j] = 0
                self.n_inbox[bi, ob] += 1
                self.n_summarized[bi, pp] = self.n_slots[bi, pp]
                if self.am is not None and self.am["summ"] is not None:
                    self.logb[bi, ob] += torch.nn.functional.logsigmoid(self.am["summ"](emb.to(self.device).float()))
                tok_spent[bi] += ntok.to(self.device).long() + 1
                self.st["n_summary"][bi, pp] += 1
                if self.summary_log is not None:
                    for b, txt in zip(idx, texts):
                        self.summary_log[b].append((int(self.t[b]), int(p[b]), txt))

        # ---------------- GUESS
        is_guess = alive & (a >= self.off_guess) & (a < self.off_guess + G)
        k = (a - self.off_guess).clamp(0, G - 1)
        if self.pure:                         # a named guess: the player picks any dictionary word itself
            word = k
        elif self.cfg.hide_split:   # "guess now": a random word that is still possible for me
            word = torch.multinomial(self.know(p).float() + 1e-12, 1, generator=self.gen).squeeze(1)
        else:
            word = self._display.gather(1, k[:, None]).squeeze(1)
        # GUESS: compare with the hidden word. T = +10 (win) or -2 (wrong guess).
        # log2C_guess = log2 of my possible words when guessing (> 0 means a 'rushed' guess).
        correct = is_guess & (word == self.w)
        T = torch.where(correct, torch.full_like(rho, rc.win), torch.full_like(rho, rc.lose)) * is_guess
        self.st["log2C_guess"] = torch.where(is_guess, torch.log2(kb.float().clamp(min=1)), self.st["log2C_guess"])

        # ---------------- costs and budgets
        # Costs: 'private' (default) = only the acting player pays; 'shared' ablation = split in half.
        self.tok_left[ar, p] -= tok_spent
        step_cost += cfg.kappa_t * tok_spent.float()
        if rc.cost_mode == "private":
            rew[ar, p] -= step_cost
        else:
            rew -= step_cost[:, None] / 2.0

        # ---------------- credit
        # ---- The reward rule:  R_i = alpha * (nu * K_i + T_i) + (1 - alpha) * T - c_i ----
        #   credit 'question'      (B, C, B-ask): the asker gets alpha * nu * rho
        #   credit 'team_question' (D)          : both players get alpha * nu * rho
        #   share_credit           (B+share)    : the sharer also gets alpha * nu * share_rho
        #   accountable = True  (B, C, E, B-win): the alpha part of the outcome goes to the GUESSER only
        #   accountable = False (D, B-ask)      : the alpha part of the outcome goes to both players
        #   (1 - alpha) * T always goes to both players. A has alpha = 0, so everything is shared.
        al = rc.alpha
        if rc.credit == "question":
            rew[ar, p] += al * rc.nu * rho
        elif rc.credit == "team_question":
            rew += al * rc.nu * rho[:, None]
        if rc.share_credit:
            rew[ar, p] += al * rc.nu * share_rho
        # outcome on guess
        if rc.accountable:
            rew[ar, p] += al * T
        else:
            rew += al * T[:, None]
        rew += (1.0 - al) * T[:, None]

        # ---------------- termination
        self.t += alive.long()
        # Timeout: no guess after H = 3 * B_q steps -> the game is lost, -2 for both players.
        timeout = alive & ~is_guess & (self.t >= self.H)
        rew += rc.lose * timeout.float()[:, None]           # timeout penalty to BOTH players, every condition
        ended = is_guess | timeout
        # Reward E (difference reward), paid at the end of the game: player i gets the bits the team
        # would lose without i's own answers = 0.5 * log2(|words consistent with the partner's answers| / |team space|).
        if rc.credit == "difference":
            team = self.team_space().sum(1)
            for i in (0, 1):
                without_i = self.own[:, 1 - i].sum(1)
                rew[:, i] += al * rc.nu * self._rho(without_i, team) * ended

        # ---------------- statistics
        # Per-game statistics used by metrics.py (questions, shares, cost, success, who guessed, ...)
        st = self.st
        st["n_ask"][ar, p] += is_ask.float()
        st["n_share"][ar, p] += is_share.float()
        st["tok_used"][ar, p] += tok_spent.float()
        st["cost"][ar, p] += step_cost
        st["qscore"][ar, p] += rho_rel
        st["ret"] += rew
        st["success"] += correct.float()
        st["timeout"] += timeout.float()
        st["guesser"] = torch.where(is_guess, p.float(), st["guesser"])
        st["steps"] += alive.float()
        st["log2C_team_end"] = torch.where(ended, torch.log2(self.team_space().sum(1).float().clamp(min=1)),
                                           st["log2C_team_end"])

        self.done = self.done | ended
        # the turn passes to the partner; a new question menu is built for the next player
        self.cur = torch.where(alive, o, p)
        if not bool(self.done.all()):
            self._new_candidates()
        return self.observe(), rew, self.done.clone(), alive

    def _to_inbox(self, o, mask, item, ans, is_label):
        ar = self.ar
        j = self.n_inbox[ar, o].clamp(max=self.R - 1)
        self.inbox_item[ar, o, j] = torch.where(mask, item, self.inbox_item[ar, o, j])
        self.inbox_ans[ar, o, j] = torch.where(mask, ans, self.inbox_ans[ar, o, j])
        self.inbox_lab[ar, o, j] = torch.where(mask, is_label, self.inbox_lab[ar, o, j])
        self.n_inbox[ar, o] += mask.long()

    # ------------------------------------------------------------------ episode summary
    def episode_stats(self) -> dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy() for k, v in self.st.items()}

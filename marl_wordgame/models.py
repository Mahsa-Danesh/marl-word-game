"""Actor (one per player, no parameter sharing) and critic (one per player).

Actor: a context vector h (scalars + pooled candidate/slot summaries, optional GRU memory)
scores every item of the masked action set:
    ASK(m)   <- MLP([h, candidate numeric features, question features])
    SHARE(j) <- MLP([h, slot numeric features, question features])
    GUESS(k) <- MLP([h, guess features])
    PASS     <- Linear(h)
'question features' depend on feature_mode:
    llm  : frozen LLM embedding of the question text (precomputed, PCA-reduced) -> Linear
    id   : learned embedding of the question ID (ablation 'frozen LLM vs ID features')
    none : nothing (numeric features only)

Critic (one value per player): MAPPO -> per-player network over the global state
(both players' scalars + team search space) plus the player's one-hot id; IPPO -> per-player
network over the player's own scalar observation only.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .env import N_CAND, N_GLOBAL_EXTRA, N_GUESS, N_IN, N_SCAL, N_SLOT, N_SUM


# Small MLP: `layers` hidden layers of size h with tanh, then a linear output of size o.
def mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.Tanh()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class QuestionFeatures(nn.Module):
    def __init__(self, mode: str, n_questions: int, q_embed: torch.Tensor | None, dim: int = 32):
        super().__init__()
        self.mode, self.dim = mode, dim
# How the actor reads a question:
#   llm (main game): frozen Qwen2.5-0.5B embedding (896 -> PCA 64, precomputed, NEVER trained),
#                    standardised, then a TRAINABLE Linear 64 -> 32 + tanh
#   id  (Study 2 / ablation): a learned 32-dim vector per question ID, trained from scratch
        if mode == "llm":
            assert q_embed is not None, "feature_mode='llm' needs question embeddings (scripts/embed_questions.py)"
            e = q_embed.float()
            self.register_buffer("mu", e.mean(0))
            self.register_buffer("sd", e.std(0) + 1e-6)
            self.register_buffer("frozen", (e - self.mu) / self.sd)            # frozen: never trained
            self.proj = nn.Linear(e.shape[1], dim)
        elif mode == "id":
            self.emb = nn.Embedding(n_questions, dim)
        elif mode == "none":
            self.dim = 0
        else:
            raise ValueError(mode)

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        """Features of a free-text message from its frozen-LLM embedding (same space as the items)."""
        if self.mode == "llm":
            return torch.tanh(self.proj((x - self.mu) / self.sd))
        return x.new_zeros(*x.shape[:-1], self.dim)

    def table(self) -> torch.Tensor:
        """Features of ALL items at once, [n_items, dim] (pure mode: score every question / word)."""
        if self.mode == "llm":
            return torch.tanh(self.proj(self.frozen))
        if self.mode == "id":
            return self.emb.weight
        raise ValueError("pure mode needs llm or id features")

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        if self.mode == "llm":
            return torch.tanh(self.proj(self.frozen[q]))
        if self.mode == "id":
            return self.emb(q)
        return q.new_zeros(*q.shape, 0, dtype=torch.float32)


class Actor(nn.Module):
    def __init__(self, n_questions: int, q_embed, feature_mode: str = "llm", hidden: int = 128,
                 recurrent: bool = True, pure: bool = False, n_words: int = 0, w_embed=None, q_tokens=None):
        super().__init__()
        self.qf = QuestionFeatures(feature_mode, n_questions, q_embed)
        self.pure = pure
        if pure:   # score every question and every dictionary word by its frozen-LLM meaning
            self.wf = QuestionFeatures(feature_mode, n_words, w_embed)
            self.ask_q = nn.Linear(hidden, self.qf.dim)
            self.ask_tok = nn.Linear(1, 1)
            self.register_buffer("qtok", torch.as_tensor(q_tokens, dtype=torch.float32)[:, None] / 15.0)
            self.guess_q = nn.Linear(hidden, self.wf.dim)
            self.guess_bias = nn.Linear(hidden, 1)
            self.sum_pure = nn.Linear(hidden + N_SUM, 1)
            # use of the player's OWN belief (if it has an answer model): learned weights, start at 1
            self.gain_w = nn.Linear(1, 1)
            nn.init.constant_(self.gain_w.weight, 1.0)
            nn.init.zeros_(self.gain_w.bias)
            self.bel_w = nn.Parameter(torch.ones(()))
        dq = self.qf.dim
        self.recurrent, self.hidden = recurrent, hidden
        # context = scalars + pooled item statistics + a "knowledge vector": the frozen-LLM embeddings of
        # everything I asked or was told, signed by the answer (yes +1 / no -1), averaged
        # ctx: one tanh layer from [13 scalars + pooled item features + own/told knowledge vectors] to 128
        self.ctx = mlp(N_SCAL + 2 * N_CAND + 2 * N_SLOT + 2 * N_SUM + N_IN + 2 * dq, hidden, hidden, layers=1)
        if recurrent:
            self.gru = nn.GRUCell(hidden, hidden)
        # One scoring head per action type. ASK and SHARE heads see h + the item's numbers + its 32-dim
        # question embedding; GUESS sees h + [valid, 1/|C|]; PASS is a linear function of h.
        self.cand_head = mlp(hidden + N_CAND + dq, hidden, 1)
        self.slot_head = mlp(hidden + N_SLOT + dq, hidden, 1)
        self.sum_head = mlp(hidden + N_SUM + dq, hidden, 1)
        self.guess_head = mlp(hidden + N_GUESS, hidden // 2, 1, layers=1)
        self.pass_head = nn.Linear(hidden, 1)

    def init_hidden(self, B: int, device) -> torch.Tensor:
        return torch.zeros(B, self.hidden, device=device)

    @staticmethod
    def _pool(x, m):
        if x.shape[-2] == 0:
            return x.new_zeros(*x.shape[:-2], 2 * x.shape[-1])
        return torch.cat([(x * m).sum(-2) / m.sum(-2).clamp(min=1), (x * m).max(-2).values], -1)

    def encode(self, obs: dict) -> torch.Tensor:
        cn, sn, un, inn = obs["cand_num"], obs["slot_num"], obs["sum_num"], obs["inbox_num"]
        sm, im = sn[..., 0:1], inn[..., 0:1]
        # Knowledge vectors: average embedding of the questions I asked (own) and of those I was told (told),
        # each multiplied by +1 for a 'yes' answer and -1 for a 'no'.
        own = (self.qf(obs["slot_q"]) * (2 * sn[..., 2:3] - 1) * sm).sum(-2) / sm.sum(-2).clamp(min=1)
        tf = self.qf(obs["inbox_q"])
        if "inbox_emb" in obs:     # live summaries: read the text through the same frozen LLM space
            tf = torch.where(inn[..., 1:2] > 0.5, self.qf.raw(obs["inbox_emb"]), tf)
        told = (tf * (2 * inn[..., 2:3] - 1) * im).sum(-2) / im.sum(-2).clamp(min=1)
        # Pool the variable-length lists (menu, my pairs, inbox) by mean and max -> a fixed-size vector.
        pooled = torch.cat([self._pool(cn, cn[..., 3:4]), self._pool(sn, sm), self._pool(un, un[..., 1:2]),
                            (inn * im).sum(-2) / im.sum(-2).clamp(min=1), own, told], -1)
        return torch.tanh(self.ctx(torch.cat([obs["scal"], pooled], -1)))

    def heads(self, obs: dict, h: torch.Tensor) -> torch.Tensor:
        if self.pure:
            return self._heads_pure(obs, h)
        cn, sn, gn = obs["cand_num"], obs["slot_num"], obs["guess_num"]
        hc = h.unsqueeze(-2)
        ex = lambda n: hc.expand(*hc.shape[:-2], n, hc.shape[-1])  # noqa: E731
        lc = self.cand_head(torch.cat([ex(cn.shape[-2]), cn, self.qf(obs["cand_q"])], -1)).squeeze(-1)
        ls = self.slot_head(torch.cat([ex(sn.shape[-2]), sn, self.qf(obs["slot_q"])], -1)).squeeze(-1)
        un = obs["sum_num"]
        lu = self.sum_head(torch.cat([ex(un.shape[-2]), un, self.qf(obs["sum_q"])], -1)).squeeze(-1)
        lg = self.guess_head(torch.cat([ex(gn.shape[-2]), gn], -1)).squeeze(-1)
        lp = self.pass_head(h)
        # 39 logits in action order; invalid actions get -1e9, so their probability is 0.
        logits = torch.cat([lc, ls, lu, lg, lp], -1)
        return logits.masked_fill(~obs["mask"], -1e9)

    def _heads_pure(self, obs: dict, h: torch.Tensor) -> torch.Tensor:
        sn, un = obs["slot_num"], obs["sum_num"]
        hc = h.unsqueeze(-2)
        ex = lambda n: hc.expand(*hc.shape[:-2], n, hc.shape[-1])  # noqa: E731
        # group priors: all Q ask actions together start as likely as one action, all N guesses less likely,
        # so an untrained player is not flooded with guesses (the network learns to move these logits)
        nq, nw = self.qf.table().shape[0], self.wf.table().shape[0]
        la = self.ask_q(h) @ self.qf.table().T + self.ask_tok(self.qtok).T - math.log(nq)   # [.., Q]
        if "ask_gain" in obs:                       # expected information of each question under MY belief
            la = la + self.gain_w(obs["ask_gain"].unsqueeze(-1)).squeeze(-1)
        ls = self.slot_head(torch.cat([ex(sn.shape[-2]), sn, self.qf(obs["slot_q"])], -1)).squeeze(-1)
        lu = self.sum_pure(torch.cat([ex(un.shape[-2]), un], -1)).squeeze(-1)
        lg = self.guess_q(h) @ self.wf.table().T + self.guess_bias(h) - math.log(nw) - 2.0  # [.., N]
        if "belief" in obs:                         # name the word I believe in (0 for a uniform belief)
            lg = lg + self.bel_w * (obs["belief"] + math.log(nw))
        lp = self.pass_head(h)
        logits = torch.cat([la, ls, lu, lg, lp], -1)
        return logits.masked_fill(~obs["mask"], -1e9)

    def forward(self, obs: dict, h: torch.Tensor):
        """One step (acting)."""
        x = self.encode(obs)
        # GRU = the actor's memory of earlier turns (the observation is only partial)
        h_new = self.gru(x, h) if self.recurrent else x
        return self.heads(obs, h_new), h_new

    def forward_seq(self, obs: dict, act_mask: torch.Tensor) -> torch.Tensor:
        """Whole episodes at once: obs tensors are [T, B, ...]; the hidden state only advances on
        this player's own turns (act_mask [T, B]).  Returns logits [T, B, A]."""
        x = self.encode(obs)                                   # [T, B, H] in one batched call
        if self.recurrent:
            T, B = act_mask.shape
            h = x.new_zeros(B, self.hidden)
            hs = []
            for t in range(T):                                 # only the GRU cell is sequential
                hn = self.gru(x[t], h)
                hs.append(hn)
                h = torch.where(act_mask[t][:, None], hn, h)
            x = torch.stack(hs)
        return self.heads(obs, x)


class Critic(nn.Module):
    def __init__(self, centralized: bool, player: int, hidden: int = 128):
        super().__init__()
        self.centralized, self.player = centralized, player
        # MAPPO: global state (2 x 13 scalars + 5 team numbers) + one-hot player id = 33 inputs.
        # IPPO : only the player's own 13 scalars. Then an MLP 128-128-1 gives one value.
        d = (2 * N_SCAL + N_GLOBAL_EXTRA + 2) if centralized else N_SCAL
        self.net = mlp(d, hidden, 1)

    def forward(self, obs: dict) -> torch.Tensor:
        if self.centralized:
            g = obs["gstate"]
            pid = torch.zeros(g.shape[0], 2, device=g.device)
            pid[:, self.player] = 1.0
            x = torch.cat([g, pid], -1)
        else:
            x = obs["scal"]
        return self.net(x).squeeze(-1)

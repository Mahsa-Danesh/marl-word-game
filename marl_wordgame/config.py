"""All knobs in one place. Every run saves its full config next to its results."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class EnvConfig:
    budget_q: int = 14              # B_q questions per player (6 / 9 / 14)
    tokens_per_q: int = 12          # B_t = tokens_per_q * B_q
    horizon_mult: int = 3           # H = horizon_mult * B_q total steps (players alternate)
    n_candidates: int = 8           # M candidate questions offered per turn
    max_slots: int = 20             # architecture constant, must be >= budget_q
    display_k: int = 10             # words are displayed (and GUESS allowed) when |C_i| <= display_k
    candidate_mode: str = "informative"  # 'informative' (proposer emulation) | 'random'
    allow_share: bool = True        # ablation: communication disabled
    kappa_q: float = 0.05           # private cost per question
    kappa_t: float = 0.002          # private cost per token written (questions and shares)
    # ---- phase 2: summaries and language-only observations
    share_mode: str = "pairs"       # 'pairs' (Q&A pairs) | 'summaries' (labels) | 'both'
    n_summary: int = 8              # summary labels offered per turn (only labels implied by what I know)
    summary_cover: float = 1.0      # a label is offered if it contains >= this fraction of my possible words
                                    # (1.0 = always true; < 1 tolerates oracle noise but may be false)
    pure: bool = False              # PURE mode: no candidate menu (any question), no helper numbers at all
                                    # (only own Q&A, partner's messages, questions left), named guesses over
                                    # the whole dictionary, live LLM summaries (share_mode summaries/both)
    no_hints: bool = False          # phase-1 v2: remove the split hints computed from the oracle table (the
                                    # 'yes for how many of my words' of each offered question, and the
                                    # informativeness / gain of my own pairs); |C_i|, the <=10 list and the
                                    # useful-question menu stay (default observation)
    hide_split: bool = False        # hide |C_i|, the displayed words and all split statistics: the player must
                                    # judge questions/labels by their text (LLM embedding); GUESS = "guess now"

    @property
    def budget_t(self) -> int:
        return self.tokens_per_q * self.budget_q

    @property
    def horizon(self) -> int:
        return self.horizon_mult * self.budget_q


@dataclass
class RewardConfig:
    """R_i = alpha * (nu * K_i + T * acc_i) + (1 - alpha) * T - c_i

    K_i   credit term: 'question' (sum of rho_ij of own questions, given when asked),
          'team_question' (both players get every question's rho: same density, no
          attribution -> the shaping control), 'difference' (Wolpert-Tumer style:
          how much smaller the team space is with i's answers than without, at the end),
          'none'.
    acc_i 1[i submitted the guess] if accountable else 1.
    Timeout (nobody guessed by H): both players get T = lose in every condition.
    """
    name: str = "A"
    win: float = 10.0
    lose: float = -2.0
    alpha: float = 0.0
    nu: float = 1.0                 # scale of the question credit relative to the outcome
    credit: str = "question"
    accountable: bool = True
    rho_form: str = "relative"      # 'relative' 1-|after|/|before|  or 'bits' 0.5*log2(before/after)
    share_credit: bool = False      # ablation: credit SHARE by partner search-space reduction
    cost_mode: str = "private"      # 'private' | 'shared' (ablation)


REWARD_PRESETS: dict[str, dict] = {
    # main conditions
    "A": dict(alpha=0.0),                                              # equal shared reward
    "B": dict(alpha=1.0, credit="question", accountable=True),         # individual contribution
    "C": dict(alpha=0.5, credit="question", accountable=True),         # hybrid
    # controls / stretch
    "D": dict(alpha=1.0, credit="team_question", accountable=False),   # dense shared shaping control
    "E": dict(alpha=1.0, credit="difference", accountable=True, rho_form="bits"),  # difference reward
    # ablations
    "B_qonly": dict(alpha=1.0, credit="question", accountable=False),  # question term only
    "B_subonly": dict(alpha=1.0, credit="none", accountable=True),     # submitter term only
    "B_bits": dict(alpha=1.0, credit="question", accountable=True, rho_form="bits"),
    "B_share": dict(alpha=1.0, credit="question", accountable=True, share_credit=True),
    "A_sharedcost": dict(alpha=0.0, cost_mode="shared"),
}


def reward_preset(name: str, **overrides) -> RewardConfig:
    """'C@0.25' gives the hybrid with alpha=0.25 (alpha sweep)."""
    alpha = None
    if "@" in name:
        name, a = name.split("@")
        alpha = float(a)
    cfg = RewardConfig(name=name, **REWARD_PRESETS[name])
    if alpha is not None:
        cfg.alpha = alpha
        cfg.name = f"{name}@{alpha}"
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


@dataclass
class TrainConfig:
    algo: str = "mappo"             # 'mappo' (per-player centralized critic) | 'ippo' (local critic)
    feature_mode: str = "llm"       # 'llm' frozen question embeddings | 'id' learned IDs | 'none'
    recurrent: bool = True          # GRU memory in the actor
    hidden: int = 128
    n_envs: int = 1024              # parallel episodes per PPO iteration
    iterations: int = 500
    aux_guess: float = 0.5          # pure mode: auxiliary loss (training only) teaching the guess head which
                                    # words fit what the player knows; players still act on their own info
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    epochs: int = 4
    minibatches: int = 4
    clip: float = 0.2
    gamma: float = 1.0
    gae_lambda: float = 0.95
    ent_coef: float = 0.02
    ent_coef_final: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval_every: int = 50
    eval_episodes: int = 2000
    seed: int = 0
    device: str = "cuda"
    table: str = "synthetic"
    embed: str | None = None
    n_words: int | None = None
    out_dir: str = "runs/debug"
    question_split: str | None = None   # json with "train"/"test" question texts (unseen-question test)
    init_from: str | None = None        # checkpoint to warm-start from (curriculum, e.g. budget 14 -> 7)
    word_embed: str | None = None       # pure mode: frozen-LLM embeddings of the dictionary words (named guesses)
    answer_model: str | None = None     # pure mode: the players' own answer model (scripts/train_answer_model.py)
    summarizer: str | None = None       # pure mode: HF model that writes summaries live (e.g. Qwen2.5-1.5B-Instruct)
    label_split: str | None = None      # json with "train"/"test" labels (unseen-label test)
    labels: str | None = None           # label (summary) answer table .npz
    label_embed: str | None = None      # frozen-LLM embeddings of the labels (same PCA space as the questions)


@dataclass
class RunConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return {"env": asdict(self.env), "reward": asdict(self.reward), "train": asdict(self.train)}

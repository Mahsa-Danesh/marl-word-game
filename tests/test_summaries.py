"""Phase 2: summary labels, inbox, and the hide-split mode."""
import numpy as np
import pytest
import torch

from marl_wordgame.config import EnvConfig, reward_preset
from marl_wordgame.data import Table
from marl_wordgame.env import WordGameEnv

N = 8
BITS = np.array([[(w >> b) & 1 for w in range(N)] for b in range(3)], dtype=bool)
TABLE = Table([f"w{i}" for i in range(N)], [f"q{j}?" for j in range(3)], BITS, np.array([4, 4, 4]))
# labels: "odd" (= bit0 yes), "big" (index >= 4), "w5 or w7"
LAB = np.array([BITS[0], np.arange(N) >= 4, np.isin(np.arange(N), [5, 7])], dtype=bool)
LABELS = Table(TABLE.words, ["odd", "big", "five or seven"], LAB, np.array([1, 1, 3]))


def make(share_mode="summaries", hide=False):
    cfg = EnvConfig(budget_q=3, n_candidates=3, max_slots=4, display_k=4, candidate_mode="random",
                    kappa_q=0.0, kappa_t=0.0, share_mode=share_mode, n_summary=3, hide_split=hide)
    return WordGameEnv(TABLE, cfg, reward_preset("A"), 1, np.arange(N), "cpu", seed=0, labels=LABELS)


def ask(env, q):
    env.cands[:, 0] = q
    env.cand_valid[:, 0] = True
    return env.step(torch.zeros(1, dtype=torch.long))


def test_summary_only_offered_when_implied_and_narrows_partner():
    env = make()
    env.reset(torch.tensor([5]), torch.tensor([0]))
    assert not bool(env.sum_valid.any())              # knows nothing yet: no label is implied
    ask(env, 0)                                       # P0 learns "odd" (bit0 = 1)
    env.step(torch.tensor([env.n_actions - 1]))       # P1 passes
    names = [LABELS.questions[int(i)] for i, v in zip(env.sums[0], env.sum_valid[0]) if v]
    assert names == ["odd"]                           # only the implied label
    k = int(torch.nonzero(env.sum_valid[0])[0])
    obs, _, _, _ = env.step(torch.tensor([env.off_sum + k]))   # P0 shares the summary "odd"
    assert env.know(torch.tensor([1])).sum().item() == 4       # partner's space halves
    assert env.n_inbox[0, 1].item() == 1 and bool(env.inbox_lab[0, 1, 0])
    assert env.inbox_item[0, 1, 0].item() == TABLE.n_questions + 0
    assert env.st["n_summary"][0, 0].item() == 1 and env.st["useful_summary"][0, 0].item() == 1
    assert env.tok_left[0, 0].item() == 36 - 4 - 2   # question tokens + label tokens + 1


def test_pairs_disabled_in_summaries_mode_and_summaries_disabled_in_pairs_mode():
    env = make("summaries")
    env.reset(torch.tensor([5]), torch.tensor([0]))
    ask(env, 0)
    env.step(torch.tensor([env.n_actions - 1]))
    obs = env.observe()
    assert not bool(obs["mask"][0, env.off_share:env.off_sum].any())
    env = make("pairs")
    env.reset(torch.tensor([5]), torch.tensor([0]))
    ask(env, 0)
    env.step(torch.tensor([env.n_actions - 1]))
    obs = env.observe()
    assert not bool(obs["mask"][0, env.off_sum:env.off_guess].any())
    assert bool(obs["mask"][0, env.off_share])


def test_hide_split_hides_sizes_and_guess_now():
    env = make("both", hide=True)
    obs = env.reset(torch.tensor([5]), torch.tensor([0]))
    assert obs["scal"][0, 4].item() == 0.0 and obs["cand_num"][0, :, 0].abs().sum().item() == 0.0
    g = obs["mask"][0, env.off_guess:env.off_guess + env.G]
    assert bool(g[0]) and not bool(g[1:].any())      # exactly one "guess now" action
    for q in range(3):                               # P0 identifies the word alone, then guesses
        ask(env, q)
        env.step(torch.tensor([env.n_actions - 1]))
    env.step(torch.tensor([env.off_guess]))
    assert env.st["success"][0].item() == 1.0        # one word left -> the random guess is right

"""Hand-built cases with known answers (checks of a correct implementation).

Tiny world: 8 words, 3 questions that each split it exactly in half (binary code of the
word index) plus one duplicate-ish question and one useless question.
"""
import numpy as np
import pytest
import torch

from marl_wordgame.config import EnvConfig, reward_preset
from marl_wordgame.data import Table
from marl_wordgame.env import WordGameEnv

N = 8
BITS = np.array([[(w >> b) & 1 for w in range(N)] for b in range(3)], dtype=bool)   # 3 halving questions
ANS = np.concatenate([BITS, BITS[:1], np.ones((1, N), bool)], 0)                     # q3 == q0, q4 useless
TABLE = Table([f"w{i}" for i in range(N)], [f"q{j}?" for j in range(5)], ANS, np.array([4, 4, 4, 4, 4]))


def make_env(reward="A", budget=3, B=1, display_k=4, cand_mode="random", **kw):
    cfg = EnvConfig(budget_q=budget, n_candidates=5, max_slots=4, display_k=display_k,
                    candidate_mode=cand_mode, kappa_q=0.0, kappa_t=0.0, **kw)
    env = WordGameEnv(TABLE, cfg, reward_preset(reward), B, np.arange(N), "cpu", seed=0)
    return env


def ask(env, q):
    """Force the current player to ask question q (place it in candidate slot 0)."""
    env.cands[:, 0] = q
    env.cand_valid[:, 0] = True
    return env.step(torch.zeros(env.B, dtype=torch.long))


def act(env, idx):
    return env.step(torch.full((env.B,), idx, dtype=torch.long))


def reset(env, w=5, starter=0):
    return env.reset(torch.tensor([w] * env.B), torch.tensor([starter] * env.B))


def test_halving_question_earns_half_and_duplicate_zero():
    env = make_env("B")
    reset(env)
    _, r, _, _ = ask(env, 0)              # P0: 8 -> 4 words
    assert r[0, 0].item() == pytest.approx(0.5)
    assert r[0, 1].item() == 0.0
    _, r, _, _ = ask(env, 3)              # P1 asks the same split: team space unchanged -> 0
    assert r[0, 1].item() == pytest.approx(0.0)
    _, r, _, _ = ask(env, 1)              # P0: 4 -> 2 (team) = 0.5 again
    assert r[0, 0].item() == pytest.approx(0.5)
    _, r, _, _ = ask(env, 4)              # useless question
    assert r[0, 1].item() == pytest.approx(0.0)


def test_bits_form():
    env = make_env("B_bits")
    reset(env)
    _, r, _, _ = ask(env, 0)
    assert r[0, 0].item() == pytest.approx(0.5)   # 0.5 * log2(8/4)


@pytest.mark.parametrize("reward", ["A", "B", "C", "D", "E"])
def test_timeout_penalises_both_players_in_every_condition(reward):
    env = make_env(reward, budget=1)       # H = 3 steps
    reset(env)
    pass_a = env.n_actions - 1
    total = torch.zeros(1, 2)
    for _ in range(3):
        _, r, done, _ = act(env, pass_a)
        total += r
    assert bool(done.all())
    assert total[0, 0].item() == pytest.approx(-2.0)
    assert total[0, 1].item() == pytest.approx(-2.0)


def _solve_and_guess(env, w=5):
    """P0 asks the three halving questions while P1 passes, then P0 guesses correctly."""
    reset(env, w)
    pass_a = env.n_actions - 1
    total = torch.zeros(1, 2)
    for q in range(3):
        _, r, _, _ = ask(env, q)
        total += r
        _, r, _, _ = act(env, pass_a)     # P1 passes
        total += r
    obs = env.observe()
    M, S = env.M, env.S
    gvalid = obs["mask"][0, M + S: M + S + env.G]
    k = int(torch.nonzero(gvalid)[0])
    assert env._display[0, k].item() == w
    _, r, done, _ = act(env, M + S + k)
    total += r
    assert bool(done.all()) and env.st["success"][0].item() == 1
    return total[0]


def test_reward_A_shared_outcome():
    tot = _solve_and_guess(make_env("A"))
    assert tot.tolist() == pytest.approx([10.0, 10.0])


def test_reward_B_individual():
    tot = _solve_and_guess(make_env("B"))
    # P0: 0.5 + 0.5 + 0.5 question credit + 10 for submitting; P1 nothing
    assert tot.tolist() == pytest.approx([11.5, 0.0])


def test_reward_C_hybrid():
    tot = _solve_and_guess(make_env("C"))
    assert tot.tolist() == pytest.approx([0.5 * 11.5 + 0.5 * 10, 0.5 * 10])


def test_reward_D_dense_shared_control():
    tot = _solve_and_guess(make_env("D"))
    assert tot.tolist() == pytest.approx([11.5, 11.5])


def test_difference_reward():
    tot = _solve_and_guess(make_env("E"))
    # without P0's answers the team space is all 8 words; with them 1 -> 0.5*log2(8) = 1.5
    assert tot.tolist() == pytest.approx([1.5 + 10.0, 0.0])


def test_private_costs():
    cfg = EnvConfig(budget_q=3, n_candidates=5, max_slots=4, display_k=4, candidate_mode="random",
                    kappa_q=0.05, kappa_t=0.002)
    env = WordGameEnv(TABLE, cfg, reward_preset("A"), 1, np.arange(N), "cpu", seed=0)
    reset(env)
    _, r, _, _ = ask(env, 0)
    assert r[0, 0].item() == pytest.approx(-(0.05 + 0.002 * 4))
    assert r[0, 1].item() == 0.0


def test_observation_privacy_and_share():
    env = make_env("A", budget=3)
    reset(env)
    ask(env, 0)                           # P0 learns bit 0
    o1 = env.observe()                    # P1's view
    assert o1["cur"][0].item() == 1
    assert o1["scal"][0, 4].item() == pytest.approx(1.0)       # log2|C_1|/log2 N: still all 8 words
    act(env, env.n_actions - 1)           # P1 passes
    o0 = env.observe()
    assert bool(o0["mask"][0, env.M])     # P0 may share slot 0
    act(env, env.M)                       # P0 shares (q0, answer)
    o1 = env.observe()
    assert o1["scal"][0, 4].item() == pytest.approx(2 / 3)     # |C_1| = 4 -> log2 4 / log2 8
    assert env.st["useful_share"][0, 0].item() == 1


def test_guess_only_when_displayed():
    env = make_env("A", display_k=2)
    obs = reset(env)
    M, S = env.M, env.S
    assert not bool(obs["mask"][0, M + S: M + S + env.G].any())   # 8 words > 2: no guessing
    ask(env, 0); act(env, env.n_actions - 1); ask(env, 1); obs = act(env, env.n_actions - 1)[0]
    assert bool(obs["mask"][0, M + S: M + S + env.G].all())       # |C_0| = 2: both displayed


def test_gae_assigns_partner_outcome_to_last_action():
    """Under reward A the passive player's last action must receive the +10 when the partner
    guesses later (turn-based credit)."""
    from marl_wordgame.mappo import Trainer  # noqa: F401  (import check)
    T, B = 4, 1
    rew = torch.zeros(T, B, 2)
    rew[3, 0, :] = 10.0                   # P0 guesses at t=3, both get 10
    cur = torch.tensor([[0], [1], [0], [1]])
    cur[3] = 0
    buf = {"act": torch.zeros(T, B, dtype=torch.long), "rew": rew, "cur": cur,
           "alive": torch.ones(T, B, dtype=torch.bool), "val": torch.zeros(T, B)}

    class Dummy:
        pass
    d = Dummy()
    d.cfg = type("c", (), {"train": type("t", (), {"gamma": 1.0, "gae_lambda": 1.0})()})()
    d.device = torch.device("cpu")
    Trainer._gae(d, buf)
    assert buf["ret"][1, 0].item() == pytest.approx(10.0)   # P1's only action gets the team outcome
    assert buf["ret"][0, 0].item() == pytest.approx(10.0)


def test_no_hints_removes_split_hints_but_keeps_size_and_list():
    cfg = EnvConfig(budget_q=3, n_candidates=3, max_slots=4, display_k=4, candidate_mode="random",
                    kappa_q=0.0, kappa_t=0.0, no_hints=True)
    env = WordGameEnv(TABLE, cfg, reward_preset("A"), 1, np.arange(N), "cpu", seed=0)
    reset(env)
    ask(env, 0)
    act(env, env.n_actions - 1)
    ask(env, 1)
    obs = act(env, env.n_actions - 1)[0]
    assert obs["cand_num"][0, :, 0:2].abs().sum().item() == 0.0      # no 'yes for how many of my words'
    assert obs["slot_num"][0, :, 4:6].abs().sum().item() == 0.0      # no informativeness / gain of my pairs
    assert obs["scal"][0, 4].item() == pytest.approx(1 / 3)          # |C_0| = 2 of 8 words is still visible
    M, S = env.M, env.S
    assert bool(obs["mask"][0, M + S: M + S + 2].all())              # the <= display_k list is still shown

"""Reference policies.  Precise definitions:

random       uniformly random valid action for both players.
solo_greedy  player 0 plays alone: it asks the best-splitting question AMONG ITS M OFFERED
             CANDIDATES on its own space C_0, guesses as soon as |C_0| = 1 (or when it can no
             longer split / is out of questions and the words are displayed); player 1 always
             passes.  Used to calibrate the budgets (solo success).
rule_team    both players act like solo_greedy, and in addition each player SHARES every own
             answer that actually shrank its own space (one share per turn, most recent first)
             before asking again.  Because C_i includes the partner's shared answers, "best
             split on C_i" automatically picks complementary questions.  Communication-heavy.
oracle_bound not a player in the game: one centralized mind with the team's pooled budget
             (2 * B_q questions), no communication cost, choosing from the FULL question bank
             (not just M candidates) the question that best splits the team space.  An upper
             bound on what the question bank allows.
"""
from __future__ import annotations

import numpy as np
import torch

from .env import WordGameEnv


def _balance(obs):
    py = obs["cand_num"][..., 0]
    bal = 1.0 - (2 * py - 1).abs()                      # 1 = perfect half split, 0 = useless
    bal = torch.where(obs["mask"][:, : py.shape[1]], bal, torch.full_like(bal, -1.0))
    return bal


def random_policy(env: WordGameEnv, obs):
    m = obs["mask"].float()
    return torch.multinomial(m / m.sum(1, keepdim=True), 1, generator=env.gen).squeeze(1)


def _greedy_core(env: WordGameEnv, obs, allow_share: bool):
    M, S, G, og = env.M, env.S, env.G, env.off_guess
    B = obs["mask"].shape[0]
    pass_a = torch.full((B,), env.n_actions - 1, dtype=torch.long, device=obs["mask"].device)
    bal = _balance(obs)
    best_bal, best = bal.max(1)
    can_split = best_bal > 0
    csize_one = obs["scal"][:, 6] > 0.5
    # random displayed word when forced to guess
    gvalid = obs["mask"][:, og: og + G].float()
    rand_guess = og + torch.multinomial(gvalid + 1e-9, 1, generator=env.gen).squeeze(1)
    gv_any = gvalid.sum(1) > 0
    a = pass_a.clone()
    a = torch.where(can_split, best, a)
    if allow_share:
        slot_valid = obs["mask"][:, M: M + S]
        useful = slot_valid & (obs["slot_num"][..., 5] > 0)               # own gain > 0
        rec = torch.where(useful, obs["slot_num"][..., 7], torch.full_like(obs["slot_num"][..., 7], 9.0))
        j = rec.argmin(1)                                                # most recent useful unshared
        a = torch.where(useful.any(1), M + j, a)
    a = torch.where(gv_any & (csize_one | ~can_split), rand_guess, a)
    return a


def solo_greedy(env: WordGameEnv, obs):
    a = _greedy_core(env, obs, allow_share=False)
    pass_a = env.n_actions - 1
    return torch.where(obs["cur"] == 0, a, torch.full_like(a, pass_a))


def rule_team(env: WordGameEnv, obs):
    return _greedy_core(env, obs, allow_share=env.cfg.allow_share)


POLICIES = {"random": random_policy, "solo_greedy": solo_greedy, "rule_team": rule_team}


@torch.no_grad()
def run_policy(env: WordGameEnv, policy, targets=None, starters=None) -> dict[str, np.ndarray]:
    obs = env.reset(targets, starters)
    while not bool(env.done.all()):
        obs, _, _, _ = env.step(policy(env, obs))
    return env.episode_stats()


@torch.no_grad()
def oracle_bound(env: WordGameEnv, targets: torch.Tensor, n_questions: int) -> dict[str, np.ndarray]:
    """Centralized greedy over the full bank with `n_questions` questions in total."""
    A, Af = env.A, env.Af
    B = len(targets)
    w = targets.to(env.device)
    C = torch.ones(B, env.N, dtype=torch.bool, device=env.device)
    used = torch.zeros(B, env.Q, dtype=torch.bool, device=env.device)
    for _ in range(n_questions):
        size = C.sum(1, keepdim=True).float()
        cnt = C.float() @ Af.T
        bal = 1 - (2 * cnt / size - 1).abs()
        bal = torch.where(used, torch.full_like(bal, -1), bal)
        q = bal.argmax(1)
        go = (bal.max(1).values > 0) & (size.squeeze(1) > 1)
        ans = A[q, w]
        C = torch.where(go[:, None], C & (A[q] == ans[:, None]), C)
        used[torch.arange(B, device=env.device), q] = True
    size = C.sum(1).float()
    p_success = torch.where(size <= env.G, 1.0 / size, torch.zeros_like(size))
    return {"success": p_success.cpu().numpy(), "log2C_team_end": torch.log2(size).cpu().numpy()}

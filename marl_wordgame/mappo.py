"""MAPPO / IPPO for the two-player turn-based game.

* separate actor and separate critic per player (under rewards B/C the players get
  different rewards, so one shared value of the global state cannot fit both);
* recurrent actors are re-run over the full episode sequence in every PPO epoch, so hidden
  states are never stale (episodes are short: H <= 42 steps);
* turn-based credit: a player's transition at its acting step t receives every reward it gets
  until its next acting step (e.g. the team outcome when the partner guesses), then GAE.
* every PPO iteration = n_envs complete episodes run in parallel.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .config import RunConfig
from .data import Table, split_targets
from .env import WordGameEnv
from .metrics import summarize
from .models import Actor, Critic


class ValueNorm(nn.Module):
    """Running mean/std of value targets (as in the MAPPO paper)."""

    def __init__(self, beta: float = 0.999):
        super().__init__()
        self.beta = beta
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("sq", torch.zeros(()))
        self.register_buffer("debias", torch.zeros(()))

    def update(self, x: torch.Tensor):
        self.mean.mul_(self.beta).add_(x.mean() * (1 - self.beta))
        self.sq.mul_(self.beta).add_((x ** 2).mean() * (1 - self.beta))
        self.debias.mul_(self.beta).add_(1 - self.beta)

    def stats(self):
        d = self.debias.clamp(min=1e-5)
        m, s = self.mean / d, self.sq / d
        return m, (s - m ** 2).clamp(min=1e-4).sqrt()

    def normalize(self, x):
        m, s = self.stats()
        return (x - m) / s

    def denormalize(self, x):
        m, s = self.stats()
        return x * s + m


def _stack(obs_list: list[dict]) -> dict:
    return {k: torch.stack([o[k] for o in obs_list]) for k in obs_list[0]}


class Trainer:
    def __init__(self, cfg: RunConfig, table: Table):
        self.cfg = cfg
        tc = cfg.train
        self.device = torch.device(tc.device if (tc.device == "cpu" or torch.cuda.is_available()) else "cpu")
        torch.manual_seed(tc.seed)
        np.random.seed(tc.seed)
        self.table = table
        self.splits = split_targets(table.n_words, seed=0)   # fixed across runs (paired evaluation)
        self.qpools = {"all": None}
        if tc.question_split:
            qs = json.loads(Path(tc.question_split).read_text())
            idx = {q: i for i, q in enumerate(table.questions)}
            for name in ("train", "test"):
                m = np.zeros(table.n_questions, dtype=bool)
                m[[idx[q] for q in qs[name] if q in idx]] = True
                self.qpools[name] = m
            print(f"question split: {self.qpools['train'].sum()} training / {self.qpools['test'].sum()} unseen test questions")
        self.labels = None
        if tc.labels == "synthetic":
            from .data import synthetic_labels
            self.labels = synthetic_labels(table)
        elif tc.labels:
            from .data import Table as _T
            self.labels = _T.load(tc.labels, tc.label_embed)
            print(f"summary labels: {self.labels.n_questions}")
        self.lpools = {"all": None}
        if tc.label_split:
            ls = json.loads(Path(tc.label_split).read_text())
            lidx = {q: i for i, q in enumerate(self.labels.questions)}
            for name in ("train", "test"):
                m = np.zeros(self.labels.n_questions, dtype=bool)
                m[[lidx[q] for q in ls[name] if q in lidx]] = True
                self.lpools[name] = m
            print(f"label split: {self.lpools['train'].sum()} training / {self.lpools['test'].sum()} unseen test labels")
        self.train_q = self.qpools.get("train")
        self.answer_model = None
        if cfg.env.pure and tc.answer_model:
            self.answer_model = self._load_answer_model(tc.answer_model)
        self.summarizer = None
        if cfg.env.pure and cfg.env.share_mode in ("summaries", "both"):
            from .summarizer import make_summarizer
            self.summarizer = make_summarizer(tc.summarizer, tc.embed, self.device)
        self.env = WordGameEnv(table, cfg.env, cfg.reward, tc.n_envs, self.splits["train"], self.device, seed=tc.seed,
                               allowed_q=self.train_q, labels=self.labels,
                               allowed_labels=self.lpools.get("train"), summarizer=self.summarizer,
                               answer_model=self.answer_model)
        q_embed = torch.as_tensor(table.q_embed) if table.q_embed is not None else None
        if self.labels is not None and q_embed is not None:
            assert self.labels.q_embed is not None, "pass --label-embed for feature_mode='llm'"
            q_embed = torch.cat([q_embed, torch.as_tensor(self.labels.q_embed)])     # items = questions + labels
        n_items = table.n_questions + (self.labels.n_questions if self.labels is not None else 0)
        if tc.feature_mode == "llm" and q_embed is None:
            raise ValueError("feature_mode='llm' but the table has no question embeddings; pass --embed")
        w_embed = None
        if cfg.env.pure and tc.feature_mode == "llm":
            assert tc.word_embed, "pure mode with LLM features needs --word-embed (scripts/embed_questions.py --words-out)"
            if tc.word_embed == "synthetic":
                w_embed = torch.randn(table.n_words, 64, generator=torch.Generator().manual_seed(0))
            else:
                z = np.load(tc.word_embed, allow_pickle=True)
                pos = {w: i for i, w in enumerate(z["questions"])}          # match by name (dictionary subsets)
                w_embed = torch.as_tensor(z["embed"][[pos[w] for w in table.words]]).float()
        # Two actors (one per player, no parameter sharing) and two critics.
        # MAPPO: each critic sees the global state; IPPO: only its player's own 13 scalars.
        # Each player has its own Adam optimisers (actor lr 3e-4, critic lr 1e-3) and value normaliser.
        self.actors = nn.ModuleList([Actor(n_items, q_embed, tc.feature_mode, tc.hidden, tc.recurrent,
                                           pure=cfg.env.pure, n_words=table.n_words, w_embed=w_embed,
                                           q_tokens=table.q_tokens) for _ in range(2)]).to(self.device)
        central = tc.algo == "mappo"
        self.critics = nn.ModuleList([Critic(central, i, tc.hidden) for i in range(2)]).to(self.device)
        self.vnorm = nn.ModuleList([ValueNorm() for _ in range(2)]).to(self.device)
        self.opt_a = [torch.optim.Adam(a.parameters(), lr=tc.lr_actor, eps=1e-5) for a in self.actors]
        self.opt_c = [torch.optim.Adam(c.parameters(), lr=tc.lr_critic, eps=1e-5) for c in self.critics]
        if tc.init_from:
            self.load(tc.init_from)
            print(f"warm start from {tc.init_from}")
        self.out = Path(tc.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    def _load_answer_model(self, path):
        z = np.load(path, allow_pickle=True)
        wpos = {w: i for i, w in enumerate(z["words"])}
        qpos = {q: i for i, q in enumerate(z["questions"])}
        wi = [wpos[w] for w in self.table.words]                        # match by name (dictionary subsets)
        qi = [qpos[q] for q in self.table.questions]
        am = {"logits": z["logits"][np.ix_(qi, wi)], "summ": None}
        fq_path = Path(path).with_suffix(".fq.npz")
        if fq_path.exists() and self.cfg.env.share_mode in ("summaries", "both"):
            f = np.load(fq_path)
            W1, b1, W2, b2 = (torch.as_tensor(f[k]).float().to(self.device) for k in ("0.weight", "0.bias", "2.weight", "2.bias"))
            mu, sd = (torch.as_tensor(f[k]).float().to(self.device) for k in ("eq_mu", "eq_sd"))
            wv = torch.as_tensor(z["wvec"][wi]).float().to(self.device)

            def summ(emb):            # a summary is read as a 'yes' fact: P(summary fits word w)
                x = (emb - mu) / sd
                x = torch.nn.functional.gelu(x @ W1.T + b1) @ W2.T + b2
                return x @ wv.T / np.sqrt(wv.shape[1])
            am["summ"] = summ
        r = json.loads(str(z["report"]))
        print(f"answer model ({r['feature']}): balanced accuracy train {r['train_balanced_accuracy']:.3f} "
              f"test words {r['test_balanced_accuracy']:.3f}")
        return am

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def _policy_step(self, obs, h, greedy=False):
        # Both actors are run; the action comes from the actor of the player whose turn it is.
        # greedy=True takes the most likely action; otherwise the action is SAMPLED (used in training and the report).
        cur = obs["cur"]
        outs = [self.actors[i](obs, h[i]) for i in range(2)]
        logits = torch.where((cur == 0)[:, None], outs[0][0], outs[1][0])
        dist = Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else dist.sample()
        return a, dist.log_prob(a), outs

    @torch.no_grad()
    def play(self, env: WordGameEnv, greedy=False, targets=None, starters=None, record=False):
        # Play complete games without learning (evaluation). Player i's GRU memory only updates on i's turns.
        obs = env.reset(targets, starters)
        h = [a.init_hidden(env.B, self.device) for a in self.actors]
        log = []
        while not bool(env.done.all()):
            a, _, outs = self._policy_step(obs, h, greedy)
            alive = ~env.done
            for i in range(2):
                h[i] = torch.where(((obs["cur"] == i) & alive)[:, None], outs[i][1], h[i])
            if record:
                log.append((obs["cur"].clone(), a.clone(), env.cands.clone(), env._display.clone(),
                            env.slots_q.clone(), alive.clone(), env.sums.clone() if (env.K and not env.pure) else None))
            obs, _, _, _ = env.step(a)
        return env.episode_stats(), log

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def rollout(self):
        env = self.env
        obs = env.reset()
        h = [a.init_hidden(env.B, self.device) for a in self.actors]
        # Collect one batch: 1024 games played in parallel to the end with the CURRENT policy.
        # For every step we store observation, action, its log-probability (pi_old),
        # the critic's value of the acting player, and the rewards of both players.
        obs_l, act_l, logp_l, val_l, rew_l, alive_l = [], [], [], [], [], []
        while not bool(env.done.all()):
            a, logp, outs = self._policy_step(obs, h)
            cur = obs["cur"]
            alive = ~env.done
            for i in range(2):
                h[i] = torch.where(((cur == i) & alive)[:, None], outs[i][1], h[i])
            # value of the acting player from ITS OWN critic, converted back to real reward units
            v = torch.where(cur == 0, self.vnorm[0].denormalize(self.critics[0](obs)),
                            self.vnorm[1].denormalize(self.critics[1](obs)))
            obs_l.append(obs); act_l.append(a); logp_l.append(logp); val_l.append(v); alive_l.append(alive)
            obs, rew, _, _ = env.step(a)
            rew_l.append(rew)
        buf = {"obs": _stack(obs_l), "act": torch.stack(act_l), "logp": torch.stack(logp_l),
               "val": torch.stack(val_l), "rew": torch.stack(rew_l), "alive": torch.stack(alive_l)}
        buf["cur"] = buf["obs"]["cur"]
        self._gae(buf)
        return buf, env.episode_stats()

    def _gae(self, buf):
        tc = self.cfg.train
        T, B = buf["act"].shape
        # Turn-based GAE (gamma = 1, lambda = 0.95), separately for each player i, going backwards in time:
        #   acc   = all rewards i received since its last action (also on the partner's turns, e.g. the win)
        #   delta = acc + gamma * V(i's next turn) - V(now)
        #   adv   = delta + gamma * lambda * adv(i's next turn)
        # Only the steps where player i acted get an advantage for i; acc is then reset.
        adv = torch.zeros(T, B, device=self.device)
        for i in range(2):
            next_v = torch.zeros(B, device=self.device)
            next_adv = torch.zeros(B, device=self.device)
            acc = torch.zeros(B, device=self.device)
            for t in reversed(range(T)):
                acc = acc + buf["rew"][t, :, i]
                act = (buf["cur"][t] == i) & buf["alive"][t]
                delta = acc + tc.gamma * next_v - buf["val"][t]
                a_t = delta + tc.gamma * tc.gae_lambda * next_adv
                adv[t] = torch.where(act, a_t, adv[t])
                next_v = torch.where(act, buf["val"][t], next_v)
                next_adv = torch.where(act, a_t, next_adv)
                acc = torch.where(act, torch.zeros_like(acc), acc)
        buf["adv"] = adv
        # return target for the critic = advantage + old value
        buf["ret"] = adv + buf["val"]

    # ------------------------------------------------------------------ update
    def update(self, buf, ent_coef: float):
        tc = self.cfg.train
        T, B = buf["act"].shape
        info = {}
        for i in range(2):
            actor, critic, vn = self.actors[i], self.critics[i], self.vnorm[i]
            act_mask = (buf["cur"] == i) & buf["alive"]
            if act_mask.sum() < 2:
                continue
            # normalise the advantages over this player's acting steps (mean 0, std 1)
            adv_i = buf["adv"][act_mask]
            adv_n = torch.zeros_like(buf["adv"])
            adv_n[act_mask] = (adv_i - adv_i.mean()) / (adv_i.std() + 1e-8)
            # update the running mean/std of the returns; the critic learns the NORMALISED return
            vn.update(buf["ret"][act_mask])
            ret_n = vn.normalize(buf["ret"])
            stats = []
            # PPO: 4 epochs x 4 minibatches of 256 games = 16 gradient steps per player per iteration
            for _ in range(tc.epochs):
                perm = torch.randperm(B, device=self.device)
                for mb in perm.chunk(tc.minibatches):
                    o_mb = {k: v[:, mb] for k, v in buf["obs"].items()}
                    # re-run the actor (with its GRU) over the whole games with the CURRENT weights
                    logits = actor.forward_seq(o_mb, act_mask[:, mb])
                    d = Categorical(logits=logits)
                    lp, ent = d.log_prob(buf["act"][:, mb]), d.entropy()
                    m = act_mask[:, mb]
                    # Clipped PPO objective: r = pi_new / pi_old; loss = -min(r * A, clip(r, 0.8, 1.2) * A)
                    # minus an entropy bonus (0.02 -> 0.002) that keeps exploring. Only this player's steps (m).
                    ratio = torch.exp(lp - buf["logp"][:, mb])
                    a = adv_n[:, mb]
                    pg = -torch.min(ratio * a, ratio.clamp(1 - tc.clip, 1 + tc.clip) * a)
                    pg_loss = pg[m].mean()
                    ent_m = ent[m].mean()
                    loss_a = pg_loss - ent_coef * ent_m
                    # (auxiliary loss for the 'pure' variant only; not used in the main game)
                    if "_aux_know" in o_mb and tc.aux_guess > 0 and self.answer_model is None:
                        # which dictionary words fit what I know? (uniform target over my consistent words)
                        lg = logits[..., self.env.off_guess:self.env.off_guess + self.env.N]
                        tgt = o_mb["_aux_know"].float()
                        tgt = tgt / tgt.sum(-1, keepdim=True).clamp(min=1)
                        aux = -(tgt * torch.log_softmax(lg, -1)).sum(-1)[m].mean()
                        loss_a = loss_a + tc.aux_guess * aux
                    # actor update with gradient-norm clipping at 0.5
                    self.opt_a[i].zero_grad()
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), tc.max_grad_norm)
                    self.opt_a[i].step()
                    # critic on acting steps only
                    sel = {k: v[m] for k, v in o_mb.items()}
                    # Critic: Huber loss between its prediction and the normalised return, weight vf_coef = 0.5
                    v_pred = critic(sel)
                    loss_c = tc.vf_coef * nn.functional.huber_loss(v_pred, ret_n[:, mb][m], delta=10.0)
                    self.opt_c[i].zero_grad()
                    loss_c.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), tc.max_grad_norm)
                    self.opt_c[i].step()
                    with torch.no_grad():
                        # approximate KL(old || new), logged to check that the updates stay small
                        kl = (buf["logp"][:, mb] - lp)[m].mean()
                    stats.append([pg_loss.item(), loss_c.item(), ent_m.item(), kl.item()])
            s = np.mean(stats, 0)
            info.update({f"pg_loss_{i}": s[0], f"v_loss_{i}": s[1], f"entropy_{i}": s[2], f"kl_{i}": s[3]})
        return info

    # ------------------------------------------------------------------ evaluation
    def eval_env(self, split: str, n: int, qpool: str = "train") -> tuple[WordGameEnv, torch.Tensor, torch.Tensor]:
        # Evaluation games are FIXED: the split's words repeated in the same order (test: 200 words x 10 = 2000),
        # starters alternate, environment seed 999. So every run is tested on identical games (paired comparison).
        words = self.splits[split]
        reps = int(np.ceil(n / len(words)))
        targets = torch.as_tensor(np.tile(words, reps)[:n], device=self.device)
        starters = torch.as_tensor(np.arange(n) % 2, device=self.device)
        env = WordGameEnv(self.table, self.cfg.env, self.cfg.reward, n, words, self.device, seed=999,
                          allowed_q=self.qpools.get(qpool), labels=self.labels,
                          allowed_labels=self.lpools.get(qpool), summarizer=self.summarizer,
                          answer_model=self.answer_model)
        return env, targets, starters

    def evaluate(self, split: str = "val", n: int | None = None, greedy: bool = False, qpool: str = "train"):
        n = n or self.cfg.train.eval_episodes
        env, tg, sp = self.eval_env(split, n, qpool)
        st, _ = self.play(env, greedy, tg, sp)
        return summarize(st, self.cfg.env.budget_q), st

    def transcripts(self, n: int = 5, split: str = "test") -> str:
        env, tg, sp = self.eval_env(split, n)
        st, log = self.play(env, False, tg, sp, record=True)
        M, S, G = env.M, env.S, env.G
        lines = []
        qs, ws = self.table.questions, self.table.words
        A = self.table.answers
        for b in range(n):
            w = int(tg[b])
            nsum = 0
            lines.append(f"=== episode {b}: hidden word = {ws[w]!r}, starter = P{int(sp[b])} ===")
            for cur, a, cands, disp, slots, alive, sums in log:
                if not bool(alive[b]):
                    break
                p, ab = int(cur[b]), int(a[b])
                if ab < M:
                    q = int(cands[b, ab])
                    lines.append(f"  P{p} ASK   {qs[q]!r} -> {'Yes' if A[q, w] else 'No'}")
                elif ab < M + S:
                    q = int(slots[b, p, ab - M])
                    lines.append(f"  P{p} SHARE {qs[q]!r} = {'Yes' if A[q, w] else 'No'}")
                elif ab < env.off_guess:
                    if env.pure:
                        txt = env.summary_log[b][nsum][2] if env.summary_log and nsum < len(env.summary_log[b]) else "?"
                        nsum += 1
                        lines.append(f"  P{p} SUMMARY (written by its LLM) \"{txt}\"")
                    else:
                        lab = int(sums[b, ab - env.off_sum])
                        lines.append(f"  P{p} SUMMARY \"{self.labels.questions[lab]}\"")
                elif ab < env.off_guess + G:
                    if env.pure:
                        g = ab - env.off_guess
                        lines.append(f"  P{p} GUESS {ws[g]!r} -> {'CORRECT' if g == w else 'wrong'}")
                    elif self.cfg.env.hide_split:
                        lines.append(f"  P{p} GUESS NOW -> {'CORRECT' if st['success'][b] > 0.5 else 'wrong'}")
                    else:
                        g = int(disp[b, ab - env.off_guess])
                        lines.append(f"  P{p} GUESS {ws[g]!r} -> {'CORRECT' if g == w else 'wrong'}")
                else:
                    lines.append(f"  P{p} PASS")
            lines.append(f"  success={bool(st['success'][b])}  questions={st['n_ask'][b].tolist()}  "
                         f"shares={st['n_share'][b].tolist()}  returns={np.round(st['ret'][b], 2).tolist()}")
        return "\n".join(lines)

    def save(self, path):
        torch.save({"actors": self.actors.state_dict(), "critics": self.critics.state_dict(),
                    "vnorm": self.vnorm.state_dict(), "config": self.cfg.to_dict()}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.actors.load_state_dict(ck["actors"])
        self.critics.load_state_dict(ck["critics"])
        self.vnorm.load_state_dict(ck["vnorm"])

    # ------------------------------------------------------------------ main loop
    def train(self, log_every: int = 10):
        tc = self.cfg.train
        log_path = self.out / "train_log.csv"
        writer, fh = None, open(log_path, "w", newline="")
        best, t0, episodes = -1e9, time.time(), 0
        for it in range(1, tc.iterations + 1):
            # One iteration = play 1024 games (rollout) + one PPO update. Entropy coefficient: 0.02 -> 0.002 linearly.
            frac = (it - 1) / max(tc.iterations - 1, 1)
            ent = tc.ent_coef + frac * (tc.ent_coef_final - tc.ent_coef)
            buf, st = self.rollout()
            info = self.update(buf, ent)
            episodes += tc.n_envs
            row = {"iter": it, "episodes": episodes, "time": round(time.time() - t0, 1), "ent_coef": ent,
                   **{f"train_{k}": v for k, v in summarize(st, self.cfg.env.budget_q).items()}, **info}
            # Every 50 iterations: 2000 validation games; keep the checkpoint with the best
            # score = success - 0.01 * cost per success (saved as best.pt).
            if it % tc.eval_every == 0 or it == tc.iterations:
                ev, _ = self.evaluate("val")
                row.update({f"val_{k}": v for k, v in ev.items()})
                score = ev["success"] - 0.01 * ev["cost_per_success"]
                if score > best:
                    best = score
                    self.save(self.out / "best.pt")
            if writer is None:
                keys = list(row.keys())
                keys += [f"val_{k}" for k in summarize(st, 1).keys() if f"val_{k}" not in keys]
                writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            if it % log_every == 0 or it == 1:
                print(f"[{self.cfg.reward.name} Bq={self.cfg.env.budget_q} s={tc.seed}] it {it} "
                      f"succ {row['train_success']:.3f} q/ep {row['train_questions_per_ep']:.1f} "
                      f"share/ep {row['train_shares_per_ep']:.1f} minQshare {row['train_min_q_share']:.2f} "
                      f"R0 {row['train_return_p0']:.2f} R1 {row['train_return_p1']:.2f} "
                      f"ent {info.get('entropy_0', float('nan')):.2f} t {row['time']}s", flush=True)
        fh.close()
        self.save(self.out / "last.pt")
        # final: best-on-validation checkpoint, evaluated on the held-out test words
        self.load(self.out / "best.pt")
        res = {"config": self.cfg.to_dict(), "episodes": episodes, "train_time_s": time.time() - t0}
        ev, _ = self.evaluate("train")               # also report the training words
        res["train_words"] = ev
        for split in ("val", "test"):
            for greedy in (False, True):
                ev, st = self.evaluate(split, greedy=greedy)
                res[f"{split}{'_greedy' if greedy else ''}"] = ev
                if split == "test" and not greedy:
                    np.savez_compressed(self.out / "test_episodes.npz", **st)
        if self.qpools.get("test") is not None or self.lpools.get("test") is not None:   # unseen items
            ev, st = self.evaluate("test", qpool="test")
            res["test_unseen_questions"] = ev
            np.savez_compressed(self.out / "test_unseenq_episodes.npz", **st)
            print(f"TEST unseen questions: success {ev['success']:.3f} (seen questions {res['test']['success']:.3f})")
        (self.out / "results.json").write_text(json.dumps(res, indent=2))
        (self.out / "transcripts.txt").write_text(self.transcripts())
        return res

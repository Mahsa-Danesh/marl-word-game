# Learning to Cooperate or Free-Ride?

**Reward design for two learning agents that must share information in a language game.**

When a team of AI agents succeeds, who deserves the credit? A shared team reward can invite free-riding;
an individual reward can stop agents from helping each other. This repository studies the trade-off in a
controlled two-player game. The players must find a hidden word among 1000 nouns by asking yes/no
questions to a frozen LLM oracle (Qwen2.5-7B-Instruct). Each player sees only its own answers, and sharing
an answer with the partner costs tokens. The players read every question through a frozen
Qwen2.5-0.5B-Instruct encoder and learn *when to ask, share and guess* with MAPPO.

## Main findings

* **Learned teams beat a hand-written cooperative team** when the budget is tight (36% vs 23% success at
  7 questions per player; 82% vs 67% at 10), and they generalise to unseen hidden words (train-test gap
  at most 2.2 points).
* **Paying the win only to the guesser destroys cooperation.** The individual reward loses 11-27 points of
  success: each player races to guess first (76% rushed guesses vs 55%) and stops sharing (1.6 vs 9.9
  shares per game).
* **Paying each player for its own useful questions, with a shared win, works.** It matches the shared
  reward and is the only rule that survives expensive questions (94% success where the shared reward
  collapses to 0%).
* **The language model matters.** Frozen-LLM question embeddings beat learned question IDs in all 24
  reward-budget settings, and on questions never seen in training (44% vs 29%).
* **Free-riding needs two conditions:** a player who can win alone, and asking that is costly.

## The game

```
 offline, once                                      training (thousands of games in parallel)
┌─────────────────────────┐                        ┌─────────────────────────────────────────┐
│ question bank (322 q)   │  Qwen2.5-7B oracle     │ WordGameEnv (PyTorch, batched)          │
│ 1000-noun dictionary    │ ─────────────────────▶ │  answer table A[q, w] = ground truth    │
└─────────────────────────┘  yes/no for every pair │  2 players, alternating turns, budgets  │
┌─────────────────────────┐                        │  ASK / SHARE / GUESS / PASS (masked)    │
│ Qwen2.5-0.5B (frozen)   │  question embeddings   │  reward rules A, B, C, D, E, ...        │
│ encodes question text   │ ─────────────────────▶ ├─────────────────────────────────────────┤
└─────────────────────────┘                        │ MAPPO: 2 GRU actors + 2 critics         │
                                                   └─────────────────────────────────────────┘
```

* **Actions (39, masked):** ASK one of 8 offered questions, SHARE one of the player's own (question,
  answer) pairs, GUESS one of up to 10 remaining words (only when at most 10 are left), or PASS.
* **Budgets:** each player may ask B_q = 7, 10 or 14 questions and has 12 x B_q tokens. A game ends at a
  guess or after 3 x B_q steps (timeout = loss).
* **Reward:** R_i = alpha (nu K_i + T_i) + (1 - alpha) T - c_i, where K_i is player i's credit for its own
  questions (the fraction of the team's remaining words each answer removed), T is the outcome (+10 win,
  -2 loss) and c_i the player's private cost (0.05 per question + 0.002 per token).

| Reward | What it pays |
|---|---|
| **A** shared | everything shared (alpha = 0) |
| **B** individual | own question credit; the win goes to the guesser only (alpha = 1) |
| **C** hybrid | half A, half B (alpha = 0.5) |
| **D** dense shared | question credit and win paid to both players |
| **E** difference | end-of-game difference reward; the win goes to the guesser only |
| **B-ask** (`B_qonly`) | own question credit, shared win |
| **B-win** (`B_subonly`) | win to the guesser only, no question credit |
| **B+share** (`B_share`) | B plus credit for shares that shrink the partner's word list |

## The experiments, in order

| # | Study | What changes | Results | Tables and figures |
|---|---|---|---|---|
| 0 | Setup | oracle calibration, budget choice, oracle vs hand labels, sanity check | `results/setup/` | |
| 1 | **Main experiment** | no oracle hints, frozen-LLM question features; 8 rewards x 3 budgets x MAPPO/IPPO, ablations, cost sweep, robustness (246 runs, 3 seeds) | `results/study1_main/` | `analysis/study1_main/`, `analysis/final/` |
| 2 | Language check | the same 246 runs with learned question IDs instead of the LLM | `results/study2_question_ids/` | `analysis/study2_question_ids/` |
| 3 | More help: split hints | Study 1 plus, for each offered question, how many of the player's words would answer yes (5 seeds) | `results/study3_split_hints/` | `analysis/study3_split_hints/` |
| 4 | Less help | no word counts, no word list, unseen questions, LLM-written summaries, players' own LLM knowledge | `results/study4_less_help/` | `analysis/study4_less_help/` |
| 5 | Extension | a LoRA question writer trained with a GRPO-style policy gradient | `results/extension_lora/` | |

`results/README.md` lists every folder in detail. The final tables are in `analysis/final/tables/` (LaTeX)
and the cross-study figures in `analysis/final/figures/`.

## Installation

```bash
bash setup.sh
```

```bash
source .venv/bin/activate
```

This creates a virtual environment, installs PyTorch and `requirements.txt`, and runs the tests. A CUDA
GPU is needed for the full experiments; the smoke test below runs on a CPU.

## Quick start

A smoke test with a synthetic answer table (no LLM, CPU, about a minute):

```bash
python scripts/train.py --table synthetic --feature-mode id --device cpu --n-envs 128 --iterations 10 --eval-every 5 --eval-episodes 200 --out runs/smoke
```

One real run: the shared reward A at 10 questions per player (main game, GPU):

```bash
python scripts/train.py --table data/table_qwen7b.npz --embed data/qemb_qwen05b.npz --no-hints --reward A --budget 10 --seed 0 --out runs/A_b10_s0
```

Each run writes `config.json`, `train_log.csv`, `best.pt`, `results.json` (train, validation and test
metrics), `test_episodes.npz` (every test game) and `transcripts.txt` (example games).

## Reproducing the experiments

`scripts/reproduce.sh` runs one study at a time, in the order above. Every stage is resumable: finished
runs are skipped.

```bash
bash scripts/reproduce.sh study1 --gpus 0,1 --per-gpu 4
```

The stages are `study1`, `study2`, `study3`, `study4`, `lora` and `tables`. Study 1 took about 17 hours on
two RTX 4090 GPUs. To rebuild every table and figure in `analysis/` from the results in this repository
(no GPU needed):

```bash
bash scripts/reproduce.sh tables
```

The oracle answer tables and question embeddings are already in `data/`. `data/README.md` explains how
they were built and how to rebuild them.

## Code

| Path | What it does |
|---|---|
| `marl_wordgame/env.py` | the batched game: knowledge sets, question menu, observations, masks, budgets, every reward rule |
| `marl_wordgame/models.py` | GRU actor (frozen-LLM or ID question features, one head per action type) and critic |
| `marl_wordgame/mappo.py` | MAPPO / IPPO: rollouts, turn-based GAE, value normalisation, clipped PPO, evaluation |
| `marl_wordgame/config.py` | game, reward and training settings; the reward presets |
| `marl_wordgame/metrics.py` | success, free-riding, rushed guesses, shares, cost per win, bootstrap intervals |
| `marl_wordgame/baselines.py` | reference players: random, solo-greedy, rule-based team, oracle bound |
| `marl_wordgame/data.py` | dictionary, question bank, answer table, synthetic table, 70/10/20 word split |
| `marl_wordgame/llm.py`, `facts.py`, `summarizer.py` | LLM helpers for building the data and for Study 4 |
| `scripts/train.py` | one training run |
| `scripts/run_grid.py` | a grid of runs over several GPUs (the grids of every study) |
| `scripts/reproduce.sh` | every study, in order |
| `scripts/main_grid_figures.py`, `plot_training.py`, `study3_figures.py`, `study4_figures.py`, `final_tables.py` | tables and figures |
| `tests/` | unit tests of the game (`python -m pytest -q tests`) |

The code is commented step by step; `marl_wordgame/env.py` (the `step` function) and
`marl_wordgame/mappo.py` (`_gae` and `update`) are the best places to start.

`demo/game_replay.html` replays recorded games in the browser.

## Naming

Some names in the code come from the order in which the experiments were run: the `v2_*` grids are
Studies 1 and 2 (the game without oracle hints), "phase 1" is Study 3 (with hints), and "phase 2" or
"pure" mode is Study 4.

## License

The code is released under the MIT License (see `LICENSE`). The files in `data/` and `results/` contain
outputs of the Qwen2.5 models (Apache-2.0; the 3B model is under the Qwen Research License), and
`results/extension_lora/*/adapter` holds LoRA adapters for Qwen2.5-0.5B-Instruct. Please follow the
licenses of those models when you reuse them.

# Results

Every training run has its own folder with:

* `results.json`: the configuration and the metrics on the training, validation and test words (stochastic
  and greedy policy);
* `train_log.csv`: training and validation metrics per iteration;
* `test_episodes.npz`: every test game (2000 games: the 200 test words x 10), used for the paired bootstrap;
* `transcripts.txt`: a few example games.

Run names are `<reward>_b<budget>_s<seed>`, with extra parts for other settings, for example
`mappo_B_qonly_b10_s2` or `A_b14_kq0.5_kt0.01_s1` (question cost 0.5, token cost 0.01).

## `setup/`: before the experiments

| Path | What it is |
|---|---|
| `calibration_log.txt`, `calibration.json` | reference players at several budgets (used to choose 7 / 10 / 14) |
| `calibration_v2_log.txt` | the same for the 367-question bank of Study 4 |
| `labels*.csv` | oracle answers compared with hand labels (`scripts/label_check.py`) |
| `sanity/` | MAPPO on a simple communication task, with and without communication |
| `benchmark_log.txt` | training speed |
| `build_answer_table_log.txt` | building the oracle table |

## `study1_main/`: the main experiment (no oracle hints, frozen-LLM features)

| Path | Runs | What it is |
|---|---|---|
| `v2_main/` | 144 | 8 rewards x 3 budgets x MAPPO/IPPO x 3 seeds |
| `v2_abl/` | 48 | no communication, shared costs, bits credit, alpha 0.25/0.75, ID features |
| `v2_cost/` | 60 | cost sweep at B_q = 14: A, B, B-ask (36) and C, D (24) |
| `v2_robust/` | 18 | without the 13 spelling questions |
| `reference_players.json` | | random, solo-greedy, rule-based team, oracle bound |
| `pilot/` | 4 | short pilot runs |

## `study2_question_ids/`: the same grid with learned question IDs

Same layout as `study1_main/`.

## `study3_split_hints/`: with the oracle split hints

| Path | What it is |
|---|---|
| `pilot/` | pilot on 256 words (rewards A and B, budgets 7 and 14) |
| `core/`, `medium/` | A, B, C at budgets 7, 14 and 10 (5 seeds) |
| `controls/` | D and E, and IPPO for A and B (5 seeds) |
| `credit/` | B-ask, B-win, B+share (5 seeds) |
| `robust/`, `costsweep/`, `ablations/` | as in Study 1 (3 seeds) |
| `main/` | summary tables and figures of `core` and `medium` |

## `study4_less_help/`: less help from the game

| Path | What it is |
|---|---|
| `bank2/` | 367-question bank with a train/test question split, LLM vs ID features |
| `summary/` | sharing pairs, LLM summaries or both; numbers visible or hidden |
| `unseen14/`, `unseen7/`, `unseen7_nocurr/` | no counts, no list, unseen questions; budget 7 with and without the curriculum |
| `pure_feasibility*.json`, `pure_smoke/` | players that use their own LLM's knowledge |
| `llm_summaries*/`, `summ_writer_*/` | LLM-written summaries of a player's knowledge |
| `reasoning_test_*/` | live LLM reasoning from facts (accuracy and timing) |

## `extension_lora/`: a LoRA question writer

| Path | What it is |
|---|---|
| `lora/` | single-question training: adapter, training log, results, examples |
| `lora_multiturn/` | multi-turn training (three questions per episode) |

# Data

All LLM computation happens once, before training. The game then only looks answers up in a table.

## Studies 1-3 (322 hand-written questions)

| File | What it is |
|---|---|
| `words_raw.txt` | 1,052 concrete nouns, grouped by category |
| `words.txt` | the dictionary list (1,000 words are sampled from it with a fixed seed) |
| `questions.txt` | the 322 hand-written yes/no questions |
| `table_qwen7b.npz` | oracle answer table: Qwen2.5-7B-Instruct's yes/no for every question x word (322 x 1000), with token lengths and answer margins |
| `qemb_qwen05b.npz` | frozen question embeddings: mean-pooled last hidden state of Qwen2.5-0.5B-Instruct, PCA to 64 dimensions |

```bash
python scripts/build_answer_table.py --oracle Qwen/Qwen2.5-7B-Instruct --out data/table_qwen7b.npz
```

```bash
python scripts/embed_questions.py --table data/table_qwen7b.npz --out data/qemb_qwen05b.npz
```

```bash
python scripts/calibrate.py --table data/table_qwen7b.npz
```

`calibrate.py` plays the reference players at several budgets; the budgets 7, 10 and 14 were chosen from
its output (`results/setup/calibration_log.txt`).

## Study 4 (larger bank, unseen questions, summaries, the players' own LLM knowledge)

| File | What it is |
|---|---|
| `questions_llm.txt` | candidate questions proposed by Qwen2.5-7B-Instruct (`scripts/propose_questions.py`) |
| `questions_v2.txt` | the 367-question bank (hand-written + selected LLM questions) |
| `table_v2.npz` | oracle answer table for the 367-question bank |
| `question_split_v2.json` | train/test split of the questions (257 / 110), for the unseen-question test |
| `qemb_v2.npz`, `qemb_v2split.npz`, `qemb_v2all.npz` | question embeddings (PCA fitted on all questions, or on the training questions only) |
| `labels.txt`, `labels_v1.npz`, `labels_v2.npz` | summary labels ("animal", "mammal", ...) and their answer tables (`clean_labels.py` makes v2) |
| `label_split_v2.json` | train/test split of the labels |
| `lemb_v1.npz`, `lemb_v2split.npz` | label embeddings in the same space as the questions |
| `qemb_v2_05b.npz`, `qemb_v2_15b.npz`, `wemb_v2_05b.npz`, `wemb_v2_15b.npz` | question and word embeddings from the 0.5B and 1.5B player models ("pure" mode) |
| `am_05b_llm.npz`, `am_15b_llm.npz`, `am_id.npz` (+ `.fq.npz`) | the players' own answer models, trained on the embeddings (`train_answer_model.py`) |
| `am_15b_prompt.npz`, `am_3b_prompt.npz` | the players' own answers, from prompting Qwen2.5-1.5B / 3B directly (`player_answer_model.py`) |

```bash
python scripts/propose_questions.py --player Qwen/Qwen2.5-7B-Instruct --rounds 4000 --batch 128 --out data/questions_llm.txt
```

```bash
python scripts/build_answer_table.py --merge 2 --out data/table_v2_raw.npz
```

```bash
python scripts/finalize_bank.py --table data/table_v2_raw.npz --out data/table_v2.npz --split data/question_split_v2.json --target 1000
```

```bash
python scripts/embed_questions.py --table data/table_v2.npz --split data/question_split_v2.json --out data/qemb_v2.npz
```

```bash
python scripts/propose_labels.py --player Qwen/Qwen2.5-7B-Instruct --rounds 3000 --out data/labels.txt
```

```bash
python scripts/embed_questions.py --table data/table_v2.npz --split data/question_split_v2.json --out data/qemb_v2split.npz --labels data/labels_v2.npz --labels-out data/lemb_v2split.npz
```

The embeddings and answer models of the "pure" mode are built by `bash scripts/reproduce.sh study4`.

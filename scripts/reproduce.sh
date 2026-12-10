#!/usr/bin/env bash
# Re-run the experiments, study by study, in the order of the paper.
#
#   bash scripts/reproduce.sh <stage> [--gpus 0,1] [--per-gpu 4]
#
# Stages (each one is resumable: finished runs are skipped by run_grid.py):
#   study1   main experiment: no oracle hints, frozen-LLM question features      (246 runs)
#   study2   language check: the same grids with learned question IDs           (246 runs)
#   study3   with the oracle split hints                                         (pilot ... ablations)
#   study4   less help: larger bank, unseen questions, summaries, curriculum
#   lora     extension: LoRA question writer (needs 2 GPUs: player and oracle)
#   tables   rebuild every table and figure in analysis/ from results/
#
# Training runs are written to runs/<grid>/<run>/ (checkpoints, logs); the key files of each run are then
# copied to results/<study>/<grid>/<run>/ (results.json, train_log.csv, transcripts.txt, test episodes).
# The oracle answer tables and question embeddings are already in data/ (see data/README.md to rebuild them).
set -euo pipefail
SELF="$(readlink -f "$0")"
cd "$(dirname "$SELF")/.."

STAGE="${1:-}"; shift || true
GPUS="0,1"; PER_GPU=4
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2;;
    --per-gpu) PER_GPU="$2"; shift 2;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
GRID=(--seeds 3 --gpus "$GPUS" --per-gpu "$PER_GPU")

collect() {   # collect <runs dir> <results dir>: copy the key files of every finished run
  local src="$1" dst="$2"
  for d in "$src"/*/; do
    [ -f "$d/results.json" ] || continue
    local n; n=$(basename "$d"); mkdir -p "$dst/$n"
    for f in results.json train_log.csv transcripts.txt test_episodes.npz test_unseenq_episodes.npz; do
      [ -f "$d/$f" ] && cp "$d/$f" "$dst/$n/"
    done
  done
}

MAIN=(--table data/table_qwen7b.npz --embed data/qemb_qwen05b.npz)

case "$STAGE" in
study1)
  python scripts/v2_reference.py --table data/table_qwen7b.npz --out results/study1_main/reference_players.json
  for G in v2_main v2_abl v2_cost v2_cost_cd v2_robust; do
    python scripts/run_grid.py --grid "$G" "${GRID[@]}" --runs-dir runs_study1 "${MAIN[@]}" -- --no-hints --feature-mode llm
  done
  for G in v2_main v2_abl v2_robust; do collect "runs_study1/$G" "results/study1_main/$G"; done
  collect runs_study1/v2_cost results/study1_main/v2_cost; collect runs_study1/v2_cost_cd results/study1_main/v2_cost
  ;;
study2)
  # identical to Study 1 except that every question is a learned ID vector instead of its LLM embedding
  for G in v2_main v2_abl v2_cost v2_robust; do
    python scripts/run_grid.py --grid "$G" "${GRID[@]}" --runs-dir runs_study2 "${MAIN[@]}" -- --no-hints --feature-mode id
    collect "runs_study2/$G" "results/study2_question_ids/$G"
  done
  cp results/study1_main/reference_players.json results/study2_question_ids/ 2>/dev/null || true
  ;;
study3)
  # the same game, but the players also see the oracle's split hints (no --no-hints)
  python scripts/run_grid.py --grid pilot "${GRID[@]}" --runs-dir runs_study3 "${MAIN[@]}"
  for G in core medium controls credit; do
    python scripts/run_grid.py --grid "$G" --seeds 5 --gpus "$GPUS" --per-gpu "$PER_GPU" --runs-dir runs_study3 "${MAIN[@]}"
  done
  for G in robust costsweep costsweep_cd ablations; do
    python scripts/run_grid.py --grid "$G" "${GRID[@]}" --runs-dir runs_study3 "${MAIN[@]}"
  done
  for G in pilot core medium controls credit robust ablations; do collect "runs_study3/$G" "results/study3_split_hints/$G"; done
  collect runs_study3/costsweep results/study3_split_hints/costsweep
  collect runs_study3/costsweep_cd results/study3_split_hints/costsweep
  python scripts/analyze.py --runs runs_study3/core runs_study3/medium --out results/study3_split_hints/main
  ;;
study4)
  # (uses runs/ as runs dir: the budget-7 curriculum warm-starts from runs/unseen14/<run>/best.pt)
  R=results/study4_less_help
  # (a) larger bank (367 questions), train/test question split, LLM vs ID features
  python scripts/run_grid.py --grid bank2 --budgets 7,10,14 "${GRID[@]}" \
      --table data/table_v2.npz --embed data/qemb_v2.npz -- --question-split data/question_split_v2.json
  collect runs/bank2 "$R/bank2"
  # (b) summaries as messages, numbers visible or hidden
  python scripts/run_grid.py --grid summary "${GRID[@]}" \
      --table data/table_v2.npz --embed data/qemb_v2all.npz -- --labels data/labels_v1.npz --label-embed data/lemb_v1.npz
  collect runs/summary "$R/summary"
  # (c) no counts, no word list, unseen questions and labels; budget 7 with and without the curriculum
  U=(--table data/table_v2.npz --embed data/qemb_v2split.npz)
  UX=(-- --labels data/labels_v2.npz --label-embed data/lemb_v2split.npz
      --question-split data/question_split_v2.json --label-split data/label_split_v2.json)
  for G in unseen14 unseen7 unseen7_nocurr; do
    python scripts/run_grid.py --grid "$G" --seeds 3 --gpus "$GPUS" --per-gpu 3 "${U[@]}" "${UX[@]}"
    collect "runs/$G" "$R/$G"
  done
  # (d) players that use their own LLM's knowledge ('pure' mode): feasibility checks and smoke runs
  for M in 0.5B 1.5B; do
    TAG=$(echo "$M" | tr -d '.' | tr 'B' 'b')          # 05b / 15b
    python scripts/embed_questions.py --table data/table_v2.npz --player "Qwen/Qwen2.5-$M-Instruct" \
        --out "data/qemb_v2_$TAG.npz" --words-out "data/wemb_v2_$TAG.npz"
    python scripts/train_answer_model.py --table data/table_v2.npz --embed "data/qemb_v2_$TAG.npz" \
        --word-embed "data/wemb_v2_$TAG.npz" --feature llm --out "data/am_${TAG}_llm.npz"
  done
  python scripts/train_answer_model.py --table data/table_v2.npz --feature id --out data/am_id.npz
  python scripts/pure_feasibility.py --table data/table_v2.npz \
      --answer-models data/am_05b_llm.npz data/am_15b_llm.npz data/am_id.npz --out "$R/pure_feasibility.json"
  for NW in 256 1000; do
    python scripts/train.py --table data/table_v2.npz --embed data/qemb_v2_15b.npz --pure \
        --word-embed data/wemb_v2_15b.npz --answer-model data/am_15b_llm.npz --share-mode pairs --reward A \
        --budget 14 --n-words "$NW" --iterations 500 --out "$R/pure_smoke/A_b14_n$NW"
  done
  python scripts/pure_feasibility.py --table data/table_v2.npz --eps 0,0.1,0.2 \
      --answer-models data/am_15b_prompt.npz data/am_3b_prompt.npz --out "$R/pure_feasibility2.json"
  # (e) LLM-written summaries and live reasoning tests
  python scripts/llm_summaries.py --model Qwen/Qwen2.5-7B-Instruct --n-states 200 --out "$R/llm_summaries"
  python scripts/llm_reasoning_test.py --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct \
      --out "$R/reasoning_test_small"
  python scripts/llm_reasoning_test.py --models Qwen/Qwen2.5-7B-Instruct --out "$R/reasoning_test_7b"
  ;;
lora)
  python scripts/lora_questions.py --player-device cuda:0 --oracle-device cuda:1 --out results/extension_lora/lora
  python scripts/lora_questions.py --player-device cuda:0 --oracle-device cuda:1 --multi-turn \
      --out results/extension_lora/lora_multiturn
  ;;
tables)
  V2_RES=results/study2_question_ids V2_OUT=analysis/study2_question_ids python scripts/main_grid_figures.py
  V2_RES=results/study1_main V2_OUT=analysis/study1_main V2_IDRES=results/study2_question_ids \
      python scripts/main_grid_figures.py
  python scripts/plot_training.py results/study1_main analysis/study1_main/f0_training_curves
  python scripts/study3_figures.py
  python scripts/study4_figures.py
  python scripts/final_tables.py
  ;;
*)
  sed -n 2,16p "$SELF"; exit 1;;
esac
echo "stage $STAGE finished"

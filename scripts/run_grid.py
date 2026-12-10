#!/usr/bin/env python
"""Launch a grid of runs over both GPUs (several small runs share one GPU).

Each run writes runs/<grid>/<name>/results.json; finished runs are skipped, so the
script can be stopped and restarted at any time.

  python scripts/run_grid.py --grid pilot --table data/table_qwen7b.npz --embed data/qemb_qwen05b.npz
  python scripts/run_grid.py --grid core  ... --gpus 0,1 --per-gpu 4
  python scripts/run_grid.py --grid core --dry-run          # list the runs only

Grids, in the order of the studies (budgets LOW = 7, MID = 10, HIGH = 14 questions per player):

Study 1 (main: no oracle hints, frozen-LLM question features; pass --no-hints --feature-mode llm)
  v2_main      8 rewards x 3 budgets x {MAPPO, IPPO} x 3 seeds = 144 runs
  v2_abl       8 ablations (shared costs, alpha 0.25/0.75, bits credit, no communication A/B, ID features A/B)
               x LOW, HIGH x 3 seeds = 48 runs
  v2_cost      A, B, B_qonly at HIGH x 4 cost levels x 3 seeds = 36 runs   (v2_cost_cd: the same for C and D)
  v2_robust    A, B, B_qonly x LOW, HIGH without the 13 spelling questions x 3 seeds = 18 runs
Study 2 (learned question IDs): the same four grids with --feature-mode id
Study 3 (with the oracle split hints; no --no-hints)
  pilot, core, medium, controls, credit, robust, costsweep (costsweep_cd), ablations
Study 4 (less help)
  bank2        larger bank, train/test question split, LLM vs ID features
  summary      pairs/summaries/both x numbers visible/hidden x LLM/ID features (reward A)
  unseen14     hidden numbers, unseen questions and labels, LLM vs ID features, budget HIGH
  unseen7      the same at budget LOW, warm-started from unseen14 (curriculum); unseen7_nocurr = no warm start
"""
from __future__ import annotations

import argparse
import itertools
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Budgets chosen from calibration on the Qwen2.5-7B table (results/setup/calibration_log.txt):
#   LOW  = 7 : solo 10%, rule-based team 21%  (both players needed; 6 was nearly hopeless: team 6%)
#   MID  = 10: solo 38%, team 66%
#   HIGH = 14: solo 83%, team 97%             (one player can often win alone)
LOW, MID, HIGH = 7, 10, 14


def grid(name: str, seeds: int = 3) -> list[tuple[str, list[str]]]:
    runs = []
    S3 = tuple(range(seeds))
    if name == "pilot":
        for r, b in itertools.product("AB", (LOW, HIGH)):
            runs.append((f"{r}_b{b}_s0", ["--reward", r, "--budget", str(b), "--seed", "0", "--n-words", "256",
                                          "--iterations", "300"]))
    elif name in ("costsweep", "costsweep_cd"):
        # does the size of free-riding depend on the private costs? (default 0.05 / 0.002 is in core)
        # costsweep_cd: the same sweep for the hybrid C and the dense control D (added for the report)
        rews = ["A", "B", "B_qonly"] if name == "costsweep" else ["C", "D"]
        for (kq, kt), r, sd in itertools.product([(0.0, 0.0), (0.2, 0.005), (0.5, 0.01), (1.0, 0.02)],
                                                 rews, S3):
            runs.append((f"{r}_b{HIGH}_kq{kq}_kt{kt}_s{sd}", ["--reward", r, "--budget", str(HIGH), "--seed", str(sd),
                                                             "--kappa-q", str(kq), "--kappa-t", str(kt)]))
    elif name == "core":
        for r, b, s in itertools.product("ABC", (LOW, HIGH), S3):
            runs.append((f"{r}_b{b}_s{s}", ["--reward", r, "--budget", str(b), "--seed", str(s)]))
    elif name == "medium":
        for r, s in itertools.product("ABC", S3):
            runs.append((f"{r}_b{MID}_s{s}", ["--reward", r, "--budget", str(MID), "--seed", str(s)]))
    elif name == "controls":
        for r, b, s in itertools.product("DE", (LOW, HIGH), S3):
            runs.append((f"{r}_b{b}_s{s}", ["--reward", r, "--budget", str(b), "--seed", str(s)]))
        for r, s in itertools.product("AB", S3):
            runs.append((f"ippo_{r}_b14_s{s}", ["--reward", r, "--budget", "14", "--seed", str(s), "--algo", "ippo"]))
    elif name == "credit":
        # which part of the individual reward causes hoarding? (controls showed B and E behave alike)
        for r, b, s in itertools.product(["B_qonly", "B_subonly", "B_share"], (LOW, HIGH), S3):
            runs.append((f"{r}_b{b}_s{s}", ["--reward", r, "--budget", str(b), "--seed", str(s)]))
    elif name == "robust":
        # oracle-noise check: same core comparison without the unreliable spelling questions
        for r, b, s in itertools.product(["A", "B", "B_qonly"], (LOW, HIGH), S3):
            runs.append((f"{r}_b{b}_s{s}", ["--reward", r, "--budget", str(b), "--seed", str(s),
                                            "--drop-questions", "letter|the word"]))
    elif name == "bank2":
        # larger bank + unseen questions: frozen-LLM question features vs learned IDs (pass --question-split)
        for r, b, feat, sd in itertools.product(["A", "B", "B_qonly"], (LOW, HIGH), ["llm", "id"], S3):
            runs.append((f"{r}_b{b}_{feat}_s{sd}", ["--reward", r, "--budget", str(b), "--seed", str(sd),
                                                    "--feature-mode", feat]))
    elif name == "summary":
        # Phase 2: do agents use the LLM's language knowledge? (pass --labels/--label-embed via the extra args)
        # visible: the usual numbers;  hidden: no |C_i|, no split statistics, random candidates, guess-now
        for share, b, sd in itertools.product(["pairs", "summaries", "both"], (LOW, HIGH), S3):
            runs.append((f"vis_{share}_b{b}_s{sd}", ["--reward", "A", "--budget", str(b), "--seed", str(sd),
                                                     "--share-mode", share]))
        for share, feat, b, sd in itertools.product(["pairs", "summaries", "both"], ["llm", "id"], (LOW, HIGH), S3):
            runs.append((f"hid_{share}_{feat}_b{b}_s{sd}", ["--reward", "A", "--budget", str(b), "--seed", str(sd),
                                                            "--share-mode", share, "--feature-mode", feat, "--hide-split",
                                                            "--candidate-mode", "random", "--iterations", "1000"]))
    elif name in ("unseen14", "unseen7", "unseen7_nocurr"):
        # numbers hidden, pairs + summaries, unseen questions AND labels at test time (pass the split files);
        # budget 7 warm-starts from the matching budget-14 run (curriculum), unseen7_nocurr is the control
        for feat, sd in itertools.product(["llm", "id"], S3):
            base = ["--reward", "A", "--seed", str(sd), "--share-mode", "both", "--feature-mode", feat,
                    "--hide-split", "--candidate-mode", "random", "--iterations", "1000"]
            if name == "unseen14":
                runs.append((f"{feat}_b{HIGH}_s{sd}", base + ["--budget", str(HIGH)]))
            elif name == "unseen7":
                runs.append((f"{feat}_b{LOW}_s{sd}", base + ["--budget", str(LOW), "--init-from",
                                                             f"runs/unseen14/{feat}_b{HIGH}_s{sd}/best.pt"]))
            else:
                runs.append((f"{feat}_b{LOW}_s{sd}", base + ["--budget", str(LOW)]))
    elif name == "v2_main":
        # PHASE-1 v2 (no oracle split hints; pass --no-hints): all rewards x budgets x {MAPPO, IPPO}
        rewards = ["A", "B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"]
        for algo, r, b, sd in itertools.product(["mappo", "ippo"], rewards, (LOW, MID, HIGH), S3):
            runs.append((f"{algo}_{r}_b{b}_s{sd}", ["--reward", r, "--budget", str(b), "--seed", str(sd), "--algo", algo]))
    elif name == "v2_llm":
        # PHASE-1 v2 main grid again, MAPPO only, with the frozen-LLM question features (v2_main ran with IDs)
        rewards = ["A", "B", "C", "D", "E", "B_qonly", "B_subonly", "B_share"]
        for r, b, sd in itertools.product(rewards, (LOW, MID, HIGH), S3):
            runs.append((f"mappo_{r}_b{b}_s{sd}", ["--reward", r, "--budget", str(b), "--seed", str(sd), "--algo", "mappo",
                                                   "--feature-mode", "llm"]))
    elif name == "v2_abl":
        abl = [("sharedcost_A", ["--reward", "A_sharedcost"]), ("alpha0.25", ["--reward", "C@0.25"]),
               ("alpha0.75", ["--reward", "C@0.75"]), ("bits_B", ["--reward", "B_bits"]),
               ("noshare_A", ["--reward", "A", "--no-share"]), ("noshare_B", ["--reward", "B", "--no-share"]),
               ("idfeat_A", ["--reward", "A", "--feature-mode", "id"]), ("idfeat_B", ["--reward", "B", "--feature-mode", "id"])]
        for (n, args), b, sd in itertools.product(abl, (LOW, HIGH), S3):
            runs.append((f"{n}_b{b}_s{sd}", args + ["--budget", str(b), "--seed", str(sd)]))
    elif name in ("v2_cost", "v2_cost_cd"):
        rews = ["A", "B", "B_qonly"] if name == "v2_cost" else ["C", "D"]   # _cd: hybrid C and control D
        for (kq, kt), r, sd in itertools.product([(0.0, 0.0), (0.2, 0.005), (0.5, 0.01), (1.0, 0.02)],
                                                 rews, S3):
            runs.append((f"{r}_b{HIGH}_kq{kq}_kt{kt}_s{sd}", ["--reward", r, "--budget", str(HIGH), "--seed", str(sd),
                                                             "--kappa-q", str(kq), "--kappa-t", str(kt)]))
    elif name == "v2_robust":
        for r, b, sd in itertools.product(["A", "B", "B_qonly"], (LOW, HIGH), S3):
            runs.append((f"{r}_b{b}_s{sd}", ["--reward", r, "--budget", str(b), "--seed", str(sd),
                                             "--drop-questions", "letter|the word"]))
    elif name == "ablations":
        # ablations not covered by 'controls'/'credit' (those ran B_qonly, B_subonly, B_share)
        abl = [
            ("sharedcost_A", ["--reward", "A_sharedcost"]),                      # private vs shared costs
            ("alpha0.25", ["--reward", "C@0.25"]), ("alpha0.75", ["--reward", "C@0.75"]),   # alpha sweep
            ("bits_B", ["--reward", "B_bits"]),                                  # relative vs log-ratio credit
            ("noshare_A", ["--reward", "A", "--no-share"]), ("noshare_B", ["--reward", "B", "--no-share"]),
            ("idfeat_A", ["--reward", "A", "--feature-mode", "id"]),             # frozen-LLM vs ID features
            ("idfeat_B", ["--reward", "B", "--feature-mode", "id"]),
        ]
        for (n, args), b, sd in itertools.product(abl, (LOW, HIGH), S3):
            runs.append((f"{n}_b{b}_s{sd}", args + ["--budget", str(b), "--seed", str(sd)]))
    else:
        raise ValueError(name)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--table", default="synthetic")
    ap.add_argument("--embed", default=None)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--per-gpu", type=int, default=3, help="concurrent runs per GPU")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per setting for core/medium/controls")
    ap.add_argument("--budgets", default=None, help="override LOW,MID,HIGH, e.g. 6,9,12 (after re-calibration)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="passed to train.py, after --")
    a = ap.parse_args()
    if a.budgets:
        global LOW, MID, HIGH
        LOW, MID, HIGH = (int(x) for x in a.budgets.split(","))
    extra = [x for x in a.extra if x != "--"]
    # no question embeddings anywhere -> ID features (also when --embed is passed through to train.py after --)
    has_embed = a.embed or "--embed" in a.extra
    common = ["--table", a.table] + (["--embed", a.embed] if a.embed else []) + ([] if has_embed else ["--feature-mode", "id"])
    todo = []
    for name, args in grid(a.grid, a.seeds):
        out = Path(a.runs_dir) / a.grid / name
        if (out / "results.json").exists():
            continue
        # later flags win in argparse, so run-specific args come after the common ones
        todo.append((name, out, [sys.executable, str(ROOT / "scripts" / "train.py"), *common, *extra, *args,
                                 "--out", str(out)]))
    print(f"grid '{a.grid}': {len(todo)} runs to do")
    if a.dry_run:
        for _, _, cmd in todo:
            print(" ", " ".join(cmd[1:]))
        return
    slots: queue.Queue = queue.Queue()
    for g in a.gpus.split(","):
        for _ in range(a.per_gpu):
            slots.put(g)
    lock = threading.Lock()
    t0 = time.time()
    done = [0]

    def worker(item):
        name, out, cmd = item
        gpu = slots.get()
        try:
            out.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "2"}
            with open(out / "stdout.log", "w") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            with lock:
                done[0] += 1
                print(f"[{done[0]}/{len(todo)}] {name} on GPU {gpu}: {'ok' if rc == 0 else f'FAILED rc={rc}'} "
                      f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
        finally:
            slots.put(gpu)

    threads = []
    for item in todo:
        th = threading.Thread(target=worker, args=(item,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()


if __name__ == "__main__":
    main()

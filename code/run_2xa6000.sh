#!/usr/bin/env bash
# Week 8 extreme-case tests on two A6000s: one shard per GPU, then merge.
#   ./run_2xa6000.sh              full run (100,000 cities batched, 48 LP cities)
#   ./run_2xa6000.sh --quick      200 cities, 4 LP cities, about a minute
#   CITIES=400000 LP_CITIES=96 ./run_2xa6000.sh
# Without PyTorch/CUDA each shard runs on the CPU with NumPy; the answers are
# the same, only the city count you can afford changes.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-results}"
ARGS=(--out "$OUT" --lp-cities "${LP_CITIES:-48}")
[[ -n "${CITIES:-}" ]] && ARGS+=(--cities "$CITIES")
[[ "${1:-}" == "--quick" ]] && ARGS+=(--quick)
# keep NumPy from oversubscribing the cores the two shards share
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
CUDA_VISIBLE_DEVICES=0 python3 week8_extreme.py "${ARGS[@]}" --shard 0/2 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python3 week8_extreme.py "${ARGS[@]}" --shard 1/2 &
P1=$!
wait "$P0"; wait "$P1"
python3 week8_extreme.py --merge 2 --out "$OUT" | tee "$OUT/week8_extreme.log"

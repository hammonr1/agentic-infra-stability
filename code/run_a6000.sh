#!/usr/bin/env bash
# =============================================================================
# Week 7 calibration experiments on an A6000 (48 GB).
#
#   E7.1  exact finite-sample level          instant, arithmetic
#   E7.2  joint-marginal coverage            GPU, ~1 min at 10k cycles
#   E7.3  per-fit conditional coverage       GPU, seconds
#   E7.4  the (L3) counterexample            instant
#   E7.5  product-cell lifting audit         CPU, ~2 min
#   E7.6  conditional interior audit         CPU, ~3 min
#
# Only E7.2 and E7.3 use the GPU; they are batched tensor reductions over
# (cycles x replicates x cells). Everything else is NumPy.
#
#   ./run_a6000.sh                      # full, auto-detects GPU
#   ./run_a6000.sh --quick              # ~2 min smoke test
#   CYCLES=50000 ./run_a6000.sh         # tighter Monte Carlo on E7.2
#   ONLY="E7.2 E7.3" ./run_a6000.sh     # the GPU ones only
#   CUDA_VISIBLE_DEVICES=1 ./run_a6000.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
QUICK=""; [[ "${1:-}" == "--quick" ]] && QUICK="--quick"
ARGS=(--output "${OUT:-out/week7.json}" --cycles "${CYCLES:-10000}"
      --fits "${FITS:-400}" --holdout "${HOLDOUT:-4000}")
[[ -n "$QUICK" ]] && ARGS+=(--quick)
if [[ -n "${ONLY:-}" ]]; then ARGS+=(--only ${ONLY}); else ARGS+=(--all); fi
[[ -n "${CPU:-}" ]] && ARGS+=(--cpu)

python3 -c "
try:
    import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())
except Exception: print('torch not installed -- NumPy fallback, reduced sizes')
"
python3 week7_calibration.py "${ARGS[@]}"

echo
echo "Report every number you got, not the ones in week7.pdf."
echo "E7.5 and E7.6 are the two that caught real errors in our own work."

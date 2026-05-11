#!/usr/bin/env bash
# Launch the full architecture study.
# Order: cheapest first, heaviest last — so early results arrive quickly
# and Config C (~3h) runs unattended overnight.
# D (~3.4h) is actually the wall-time bottleneck (12 params, overhead-bound 4Q circuit).
# n_jobs=14: leaves 1 core free for monitoring; 15-worker contention probe measured 1.70×.
#
# Usage:
#   bash experiments/launch_study.sh
#
# Each experiment writes results to results/<name>_cv.json.
# Wall-times are printed by `time` at the end of each block.
# set -e: abort on any non-zero exit — no silent failures.
# set -u: abort on unset variable reference.

set -e
set -u

RESULTS_DIR="results"
RUNNER=".venv/bin/python3 experiments/run_experiment.py"

echo "====================================================================="
echo "Architecture study launch — $(date)"
echo "Results dir: ${RESULTS_DIR}"
echo "====================================================================="

echo ""
echo "--- [1/7] SVM baseline ---"
time ${RUNNER} --config configs/baseline_svm.yaml --results-dir ${RESULTS_DIR} --n-jobs 24

echo ""
echo "--- [2/7] NN baseline 4d ---"
time ${RUNNER} --config configs/baseline_nn_4d.yaml --results-dir ${RESULTS_DIR} --n-jobs 24

echo ""
echo "--- [3/7] NN baseline 7d ---"
time ${RUNNER} --config configs/baseline_nn_7d.yaml --results-dir ${RESULTS_DIR} --n-jobs 24

echo ""
echo "--- [4/7] Config A — 4Q Angle HEA ---"
time ${RUNNER} --config configs/vqc_4q_angle_hea.yaml --results-dir ${RESULTS_DIR} --n-jobs 14

echo ""
echo "--- [5/7] Config B — 4Q IQP HEA ---"
time ${RUNNER} --config configs/vqc_4q_iqp_hea.yaml --results-dir ${RESULTS_DIR} --n-jobs 14

echo ""
echo "--- [6/7] Config D — 4Q Angle SEL ---"
time ${RUNNER} --config configs/vqc_4q_angle_sel.yaml --results-dir ${RESULTS_DIR} --n-jobs 14

echo ""
echo "--- [7/7] Config C — 7Q Angle HEA (bottleneck, ~3h) ---"
time ${RUNNER} --config configs/vqc_7q_angle_hea.yaml --results-dir ${RESULTS_DIR} --n-jobs 14

echo ""
echo "====================================================================="
echo "All experiments complete — $(date)"
echo "Results written to: ${RESULTS_DIR}/"
ls -lh ${RESULTS_DIR}/
echo "====================================================================="

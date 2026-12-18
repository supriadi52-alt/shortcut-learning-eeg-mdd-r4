#!/usr/bin/env bash
# Runs the whole pipeline on a small synthetic dataset (CPU, a few minutes). Checks that every step runs end to end;
# the numbers it produces mean nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${1:-$(mktemp -d)}
python tests/make_synthetic_data.py "$ROOT"
CFG="$ROOT/config.yaml"
python scripts/01_prepare_data.py --config "$CFG"
python scripts/02_dataset_analyses.py --config "$CFG"
for M in SVM EEGNet EEGConformer GCTNet; do python scripts/03_benchmark.py --config "$CFG" --model "$M"; done
for M in EEGNet EEGConformer; do python scripts/03_benchmark.py --config "$CFG" --model "$M" --long-segment; done
python scripts/04_cross_dataset.py --config "$CFG"
echo "smoke test passed: outputs in $ROOT/outputs"

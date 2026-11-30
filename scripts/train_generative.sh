#!/usr/bin/env bash
# Train one class-conditional DDPM per (dataset, label fraction, seed). Not run.
# Usage: scripts/train_generative.sh <dataset> <fraction> <seed> <out_root>
# Each job holds the GPU lock and stops after 540 s (--time-limit-s); rerun the same command to resume.
set -euo pipefail
DATASET="${1:?dataset: retinamnist|dermamnist}"
FRACTION="${2:?fraction: 0.01|0.05|0.1|1}"
SEED="${3:?seed}"
OUT_ROOT="${4:?output root directory}"
OUT="${OUT_ROOT}/ddpm_${DATASET}_f${FRACTION}_s${SEED}"
PY="${PYTHON:-python}"
flock -w 1200 /tmp/s2_gpu.lock "$PY" -m src.generative.train \
  --dataset "$DATASET" --fraction "$FRACTION" --seed "$SEED" \
  --out "$OUT" --config configs/generative.yaml

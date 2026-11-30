#!/usr/bin/env bash
# Augmentation arms 1 to 4 (hypothesis H4) for one dataset and seed, both size-matched encoders. Not run.
# Usage: GEN=<generator root> scripts/run_augmentation.sh DATASET SEED --lr vits16_in21k=<rate> dinov2_vits14=<rate> [extra args]
#        scripts/run_augmentation.sh DATASET SEED --dry-run      (prints the planned runs and exits)
# GEN holds one directory per generator, as written by scripts/train_generative.sh: ddpm_<dataset>_f0.1_s<seed>/ddpm.pt.
# Arm 4 is skipped with a SKIP line when its generator checkpoint is missing; arms 1 to 3 still run.
# Estimated GPU time per seed (estimates from measured throughput on random tensors, not a run): RetinaMNIST about 4 min,
# DermaMNIST about 8 min plus about 1.5 min of bank sampling (sampling speed is not measured; derived from the training step).
# For DermaMNIST start the job with nohup and poll the log, so that no single command exceeds 10 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
DATASET="${1:?dataset: retinamnist|dermamnist}"; SEED="${2:?seed}"
shift 2
OUT="${OUT:-results/augmentation}"
CKPT="${CKPT:-checkpoints/augmentation}"
FRACTION="${FRACTION:-0.1}"
GEN_ARGS=()
if [ -n "${GEN:-}" ]; then GEN_ARGS=(--generator-dir "$GEN"); fi
flock -w 1200 /tmp/s2_gpu.lock choom -n 900 -- "$PY" -m src.train.run_augmentation \
  --datasets "$DATASET" --seeds "$SEED" --fraction "$FRACTION" "${GEN_ARGS[@]}" \
  --checkpoint-dir "$CKPT" --output-dir "$OUT" "$@"

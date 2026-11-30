#!/usr/bin/env bash
# Fine-tuning for one backbone, dataset, label fraction, seed and loss. Not run.
# Usage: scripts/run_finetune.sh BACKBONE DATASET FRACTION SEED [ce|class_balanced|focal_class_balanced] --lr 1e-4 [extra args]
#        scripts/run_finetune.sh BACKBONE DATASET 1.0 0 ce --lr-search     (learning-rate grid, fraction 1.0, seed 0)
# Each job should stay under 10 minutes on the shared GPU; see results/benchmarks/backbone_throughput_rtx4060.json for measured throughput.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
BACKBONE="$1"; DATASET="$2"; FRACTION="$3"; SEED="$4"; LOSS="${5:-ce}"
shift $(( $# < 5 ? $# : 5 ))
OUT="${OUT:-results/finetune}"
CKPT="${CKPT:-checkpoints/finetune}"
flock -w 1200 /tmp/s2_gpu.lock choom -n 900 -- "$PY" -m src.train.run_finetune \
  --backbone "$BACKBONE" --dataset "$DATASET" --fraction "$FRACTION" --seed "$SEED" --loss "$LOSS" \
  --checkpoint-dir "$CKPT" --output-dir "$OUT" "$@"

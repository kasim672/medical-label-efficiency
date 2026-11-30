#!/usr/bin/env bash
# Linear probes for all backbones, datasets, label fractions and seeds. Not run.
# Feature extraction needs the GPU and more than 1.5 GB of RAM, so it takes both shared locks.
# Usage: scripts/run_linear_probe.sh [extra args for src.train.run_probe]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
OUT="${OUT:-results/linear_probe}"
CKPT="${CKPT:-checkpoints/linear_probe}"
flock -w 1800 /tmp/s2_heavy.lock flock -w 1200 /tmp/s2_gpu.lock \
  choom -n 900 -- "$PY" -m src.train.run_probe --checkpoint-dir "$CKPT" --output-dir "$OUT" "$@"

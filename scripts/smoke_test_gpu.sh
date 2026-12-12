#!/usr/bin/env bash
# Remote 30-second, 4-environment GPU smoke test.
# Must run on the GPU image with PyTorch + CUDA available.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"
SKILL="${SKILL:-S1-1:grasp_carry_cup}"
NUM_ENVS="${NUM_ENVS:-4}"
GPU="${GPU:-0}"
OUT="${OUT:-artifacts/smoke}"
mkdir -p "$OUT"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found; this script is for the remote GPU host" >&2
  exit 2
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$OUT/nvidia_smi.txt"

echo "[smoke] zero-policy physics health"
"$PYTHON" train/env_health_check.py --steps 8 --json-out "$OUT/env_health.json" | tee "$OUT/env_health.log"

echo "[smoke] 30s / 4-env / CUDA:${GPU} / ${SKILL}"
cmd=(
  "$PYTHON" -m train.train_skill
  --skill "$SKILL"
  --output-dir "$OUT/policies"
  --total-steps 32
  --num-envs "$NUM_ENVS"
  --rollout-steps 8
  --update-epochs 1
  --minibatch-size 16
  --seed 7
)
started=$(date +%s)
set +e
if command -v timeout >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="$GPU" timeout 30s "${cmd[@]}" 2>&1 | tee "$OUT/train_smoke.log"
  rc=${PIPESTATUS[0]}
else
  echo "WARN: timeout binary unavailable; running without hard 30s guard" >&2
  CUDA_VISIBLE_DEVICES="$GPU" "${cmd[@]}" 2>&1 | tee "$OUT/train_smoke.log"
  rc=${PIPESTATUS[0]}
fi
set -e
elapsed=$(( $(date +%s) - started ))
if [[ "$rc" -ne 0 ]]; then
  echo "GPU SMOKE FAILED (exit $rc) after ${elapsed}s" >&2
  exit "$rc"
fi
if [[ "$elapsed" -gt 30 ]]; then
  echo "GPU SMOKE exceeded 30s budget (${elapsed}s)" >&2
  exit 3
fi
echo "GPU SMOKE PASS in ${elapsed}s -> $OUT"

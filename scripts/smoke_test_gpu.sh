#!/usr/bin/env bash
# Strict 30-second GPU smoke for Unitree G1-D + Isaac Lab.
# Missing CUDA, Isaac Lab, GPU count or clean-reset force => non-zero exit.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"
SKILL="${SKILL:-S1-1:grasp_carry_cup}"
NUM_ENVS="${NUM_ENVS:-4}"
GPU="${GPU:-0}"
GPUS="${GPUS:-1}"
OUT="${OUT:-artifacts/smoke}"
mkdir -p "$OUT"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --skill) SKILL="$2"; shift 2 ;;
    --num-envs) NUM_ENVS="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found" >&2
  exit 2
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$OUT/nvidia_smi.txt"
available=$(nvidia-smi -L | wc -l | tr -d ' ')
if (( available < GPUS )); then
  echo "ERROR: ${available} GPUs visible, ${GPUS} required" >&2
  exit 2
fi

echo "[preflight] CUDA + Isaac Lab + G1-D task configuration"
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
import isaaclab  # noqa: F401
print("torch_cuda=", torch.version.cuda, "isaaclab=ok")
PY

echo "[smoke] Isaac 4-env reset + Clean Reset + 10 physics steps"
set +e
if command -v timeout >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="$GPU" timeout 30s "$PYTHON" train/isaac_smoke.py \
    --skill "$SKILL" --num-envs "$NUM_ENVS" --headless --no-video 2>&1 | tee "$OUT/isaac_smoke.log"
  rc=${PIPESTATUS[0]}
else
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" train/isaac_smoke.py \
    --skill "$SKILL" --num-envs "$NUM_ENVS" --headless --no-video 2>&1 | tee "$OUT/isaac_smoke.log"
  rc=${PIPESTATUS[0]}
fi
set -e
if [[ "$rc" -ne 0 ]]; then
  echo "ISAAC SMOKE FAILED (exit $rc)" >&2
  exit 2
fi

echo "[smoke] 30s strict training step (Isaac backend, 4 envs)"
cmd=(
  "$PYTHON" -m train.train_skill
  --skill "$SKILL"
  --env-backend isaac
  --headless
  --no-video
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
  CUDA_VISIBLE_DEVICES="$GPU" "${cmd[@]}" 2>&1 | tee "$OUT/train_smoke.log"
  rc=${PIPESTATUS[0]}
fi
set -e
elapsed=$(( $(date +%s) - started ))
if [[ "$rc" -ne 0 ]]; then
  echo "GPU SMOKE FAILED (exit $rc) after ${elapsed}s" >&2
  exit 2
fi
if [[ "$elapsed" -gt 30 ]]; then
  echo "GPU SMOKE exceeded 30s budget (${elapsed}s)" >&2
  exit 3
fi
echo "GPU SMOKE PASS in ${elapsed}s -> $OUT"

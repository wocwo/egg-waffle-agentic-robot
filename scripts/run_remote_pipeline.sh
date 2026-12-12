#!/usr/bin/env bash
# One-click remote pipeline:
#   strict GPU smoke -> 5 skill trainings -> Phase-2 chained BC -> GPU gates
#   -> offline 3D render -> release_bundle.tar.gz only if the GPU gates pass.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"
TOTAL_STEPS="${TOTAL_STEPS:-2000000}"
NUM_ENVS="${NUM_ENVS:-64}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-128}"
FINETUNE_STEPS="${FINETUNE_STEPS:-500}"
GPU_SPEC="${GPUS:-0,1,2,3,4}"
OUT="${OUT:-artifacts}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
ISAAC_RUNTIME="${ISAAC_RUNTIME:-runtime.isaac_runtime:build_runtime}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPU_SPEC="$2"; shift 2 ;;
    --total-steps) TOTAL_STEPS="$2"; shift 2 ;;
    --num-envs) NUM_ENVS="$2"; shift 2 ;;
    --isaac-runtime) ISAAC_RUNTIME="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# --gpus accepts a comma-separated physical GPU ID list, e.g. 0,1,2,3,4
# (single card: --gpus 0). The legacy GPU count is not used here because a
# visible ID list must be passed through to CUDA_VISIBLE_DEVICES unchanged.
IFS=',' read -r -a GPU_IDS <<< "$GPU_SPEC"
GPUS=${#GPU_IDS[@]}
if (( GPUS < 1 )); then
  echo "--gpus must name at least one GPU" >&2
  exit 2
fi
for gpu_id in "${GPU_IDS[@]}"; do
  if ! [[ "$gpu_id" =~ ^[0-9]+$ ]]; then
    echo "invalid GPU id: $gpu_id" >&2
    exit 2
  fi
done
if [[ -z "$ISAAC_RUNTIME" ]]; then
  echo "ERROR: gpu_isaac Gate 2/3 requires --isaac-runtime module:factory" >&2
  echo "Set ISAAC_RUNTIME or pass --isaac-runtime; refusing fake release gate." >&2
  exit 5
fi
if [[ "$ISAAC_RUNTIME" == "runtime.isaac_runtime:build_runtime" ]]; then
  for var in EGG_WAFFLE_ENV_FACTORY EGG_WAFFLE_ANNOUNCE_CALLBACK EGG_WAFFLE_COMPLETE_CALLBACK \
           EGG_WAFFLE_DISPOSE_CALLBACK EGG_WAFFLE_IMAGE_PROVIDER EGG_WAFFLE_FORCE_INJECTOR \
           EGG_WAFFLE_FAULT_INJECTOR; do
    if [[ -z "${!var:-}" ]]; then
      echo "ERROR: built-in Isaac runtime missing $var" >&2
      exit 5
    fi
  done
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi missing; remote pipeline is GPU-only" >&2
  exit 2
fi
available=$(nvidia-smi -L | wc -l | tr -d ' ')
if (( available < GPUS )); then
  echo "ERROR: ${available} GPUs visible, ${GPUS} requested" >&2
  exit 2
fi
for gpu_id in "${GPU_IDS[@]}"; do
  if (( gpu_id >= available )); then
    echo "ERROR: GPU id ${gpu_id} is outside visible range 0..$((available - 1))" >&2
    exit 2
  fi
done
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
import isaaclab  # noqa: F401
print("preflight: CUDA + isaaclab OK")
PY

SKILLS=(
  "S1-1:grasp_carry_cup"
  "S1-2:pour_and_return"
  "S1-3:bimanual_flip"
  "S1-4:demold_waffle"
  "S1-5:bimanual_box_pack"
)
DIRS=(
  "S1-1_grasp_carry_cup"
  "S1-2_pour_and_return"
  "S1-3_bimanual_flip"
  "S1-4_demold_waffle"
  "S1-5_bimanual_box_pack"
)
mkdir -p "$OUT/logs" "$OUT/policies" "$OUT/chained" "$OUT/acceptance"

on_error() {
  local code=$?
  echo "REMOTE PIPELINE FAILED (exit $code) at line ${BASH_LINENO[0]}" >&2
  find "$OUT/logs" -maxdepth 1 -type f -print -exec tail -n 30 {} \; >&2 || true
  exit "$code"
}
trap on_error ERR

echo "=============================================================="
echo " G1-D remote pipeline"
echo " steps/skill: $TOTAL_STEPS | envs: $NUM_ENVS | GPU IDs: ${GPU_IDS[*]}"
echo " isaac runtime: $ISAAC_RUNTIME"
echo "=============================================================="

if [[ "$SKIP_SMOKE" != "1" ]]; then
  echo "[0/5] strict 30s GPU smoke"
  GPU="${GPU_IDS[0]}" bash scripts/smoke_test_gpu.sh --gpus "$GPUS" --skill "${SKILLS[0]}" --num-envs 4 \
    2>&1 | tee "$OUT/logs/smoke.log"
else
  echo "[0/5] smoke skipped by SKIP_SMOKE=1 (not release-safe)"
fi

echo "[1/5] training 5 skills"
if (( GPUS >= 5 )); then
  pids=()
  for i in "${!SKILLS[@]}"; do
    skill="${SKILLS[$i]}"
    gpu="${GPU_IDS[$i]}"
    log="$OUT/logs/train_${DIRS[$i]}.log"
    echo "  skill ${SKILLS[$i]} -> CUDA_VISIBLE_DEVICES=$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -m train.train_skill \
      --skill "$skill" \
      --env-backend isaac \
      --headless \
      --no-video \
      --output-dir "$OUT/policies" \
      --total-steps "$TOTAL_STEPS" \
      --num-envs "$NUM_ENVS" \
      --rollout-steps "$ROLLOUT_STEPS" \
      >"$log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "training failed: ${SKILLS[$i]}; see $OUT/logs/train_${DIRS[$i]}.log" >&2
      failed=1
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    exit 4
  fi
else
  # Single-card / few-card fallback: sequential skills, no OOM race.
  for i in "${!SKILLS[@]}"; do
    skill="${SKILLS[$i]}"
    gpu="${GPU_IDS[$(( i % GPUS ))]}"
    log="$OUT/logs/train_${DIRS[$i]}.log"
    echo "  skill ${SKILLS[$i]} -> CUDA_VISIBLE_DEVICES=$gpu (sequential, ${GPUS} GPU(s))"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -m train.train_skill \
      --skill "$skill" \
      --env-backend isaac \
      --headless \
      --no-video \
      --output-dir "$OUT/policies" \
      --total-steps "$TOTAL_STEPS" \
      --num-envs "$NUM_ENVS" \
      --rollout-steps "$ROLLOUT_STEPS" \
      >"$log" 2>&1 || {
        echo "training failed: ${SKILLS[$i]}; see $log" >&2
        exit 4
      }
  done
fi

echo "[2/5] Phase-2 chained fine-tuning"
for ((i = 1; i < ${#SKILLS[@]}; i++)); do
  upstream="${DIRS[$((i - 1))]}"
  downstream="${DIRS[$i]}"
  "$PYTHON" -m train.finetune_chained \
    --handoff "$OUT/policies/$upstream/handoff_buffer.npz" \
    --skill "${SKILLS[$i]}" \
    --init-from "$OUT/policies/$upstream/policy_state.pt" \
    --output-dir "$OUT/chained" \
    --env-backend isaac --headless --no-video \
    --steps "$FINETUNE_STEPS" \
    --only-success \
    2>&1 | tee "$OUT/logs/finetune_${downstream}.log"
done

echo "[3/5] GPU Gate 1/2/3 (release-eligible only)"
"$PYTHON" eval/eval_gates.py \
  --mode gpu_isaac \
  --policy-root "$OUT/policies" \
  --output-dir "$OUT/acceptance" \
  --isaac-runtime "$ISAAC_RUNTIME" \
  2>&1 | tee "$OUT/logs/eval_gates.log"
"$PYTHON" - "$OUT/acceptance/gate_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
if not r.get("passed") or not r.get("release_eligible"):
    raise SystemExit("gate report is not release-eligible")
print("GPU GATES: PASS")
PY

echo "[4/5] offline 3D render + package release bundle"
mkdir -p "$OUT/offline"
"$PYTHON" eval/render_offline_mp4.py --output "$OUT/offline/preview.mp4" --frames 96 --fps 24 \
  2>&1 | tee "$OUT/logs/render_offline.log"
BUNDLE="$ROOT/release_bundle.tar.gz"
rm -f "$BUNDLE"
"$PYTHON" - "$OUT" "$BUNDLE" <<'PY'
import json
import subprocess
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
bundle = Path(sys.argv[2])
commit = "unknown"
try:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
except Exception:
    pass
manifest = {
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "git_commit": commit,
    "mode": "gpu_isaac",
    "skills": [
        "S1-1:grasp_carry_cup",
        "S1-2:pour_and_return",
        "S1-3:bimanual_flip",
        "S1-4:demold_waffle",
        "S1-5:bimanual_box_pack",
    ],
    "gates": str(out / "acceptance" / "gate_report.json"),
    "bundle": str(bundle),
}
(out / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
tar -czf "$BUNDLE" \
  README.md requirements.txt requirements-gpu.txt pyproject.toml \
  configs hal runtime stages train eval scripts docker \
  "$OUT/policies" "$OUT/chained" "$OUT/acceptance" "$OUT/offline" "$OUT/release_manifest.json"
echo "RELEASE BUNDLE: $BUNDLE ($(du -h "$BUNDLE" | cut -f1))"
echo "REMOTE PIPELINE: PASS"

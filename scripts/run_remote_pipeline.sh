#!/usr/bin/env bash
# One-click remote pipeline:
#   GPU smoke -> 5 parallel skill trainings (one GPU per skill)
#   -> chained Phase-2 fine-tunes -> Gate 1-3 -> release_bundle.tar.gz
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python3}"
TOTAL_STEPS="${TOTAL_STEPS:-2000000}"
NUM_ENVS="${NUM_ENVS:-64}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-128}"
OUT="${OUT:-artifacts}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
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
  find "$OUT/logs" -type f -maxdepth 1 -print -exec tail -n 30 {} \; >&2 || true
  exit "$code"
}
trap on_error ERR

echo "=============================================================="
echo " remote pipeline"
echo " total_steps/skill: $TOTAL_STEPS | envs: $NUM_ENVS | rollout: $ROLLOUT_STEPS"
echo "=============================================================="

if [[ "$SKIP_SMOKE" != "1" ]]; then
  echo "[0/4] 30s GPU smoke (4 envs)"
  bash scripts/smoke_test_gpu.sh 2>&1 | tee "$OUT/logs/smoke.log"
else
  echo "[0/4] smoke skipped by SKIP_SMOKE=1"
fi

echo "[1/4] 5 cards in parallel: one skill per GPU"
pids=()
for i in "${!SKILLS[@]}"; do
  skill="${SKILLS[$i]}"
  log="$OUT/logs/train_${DIRS[$i]}.log"
  echo "  GPU $i -> $skill"
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" -m train.train_skill \
    --skill "$skill" \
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

echo "[2/4] chained Phase-2 fine-tuning"
for ((i = 1; i < ${#SKILLS[@]}; i++)); do
  upstream="${DIRS[$((i - 1))]}"
  downstream="${DIRS[$i]}"
  echo "  $upstream -> ${SKILLS[$i]}"
  "$PYTHON" -m train.finetune_chained \
    --handoff "$OUT/policies/$upstream/handoff_buffer.npz" \
    --skill "${SKILLS[$i]}" \
    --init-from "$OUT/policies/$upstream/policy_state.pt" \
    --output-dir "$OUT/chained" \
    --steps "${FINETUNE_STEPS:-500}" \
    --only-success \
    2>&1 | tee "$OUT/logs/finetune_${downstream}.log"
done

echo "[3/4] Gate 1/2/3 acceptance"
"$PYTHON" eval/eval_gates.py --output-dir "$OUT/acceptance" \
  2>&1 | tee "$OUT/logs/eval_gates.log"

echo "[4/4] package release bundle"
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
  "$OUT/policies" "$OUT/chained" "$OUT/acceptance" "$OUT/release_manifest.json"
echo "RELEASE BUNDLE: $BUNDLE ($(du -h "$BUNDLE" | cut -f1))"
echo "REMOTE PIPELINE: PASS"

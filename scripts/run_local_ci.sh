#!/usr/bin/env bash
# Local CPU acceptance lane. No GPU, no Isaac Lab, no network at test time.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi

need_bootstrap=0
if ! "$PYTHON" - <<'PY' >/dev/null 2>&1
import numpy, onnx, onnxruntime, pytest, yaml, PIL
PY
then
  need_bootstrap=1
fi

if [[ "$need_bootstrap" == "1" ]]; then
  if [[ "${EGG_WAFFLE_NO_BOOTSTRAP:-0}" == "1" ]]; then
    echo "ERROR: dependencies missing and EGG_WAFFLE_NO_BOOTSTRAP=1" >&2
    exit 2
  fi
  echo "[bootstrap] creating .venv and installing requirements.txt"
  python3 -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/python" -m pip install --upgrade pip
  "$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"
  PYTHON="$ROOT/.venv/bin/python"
fi

ART="$ROOT/artifacts/ci"
case "$ART" in
  "$ROOT"/artifacts/*) rm -rf -- "$ART" ;;
  *) echo "Refusing to clean unexpected artifact path: $ART" >&2; exit 2 ;;
esac
mkdir -p "$ART"

echo "=============================================================="
echo " egg-waffle-agentic-robot | local CPU CI"
echo " python:   $($PYTHON --version 2>&1)"
echo " root:     $ROOT"
echo " artifacts:$ART"
echo "=============================================================="
"$PYTHON" - <<'PY' | tee "$ART/contract.txt"
from hal import spec
import json
print(json.dumps(spec.contract_dict(), indent=2, ensure_ascii=False))
PY

echo
echo "[1/3] zero-policy physics health check (5 skills, gravity ON, clean reset)"
"$PYTHON" train/env_health_check.py --steps 12 --json-out "$ART/env_health.json" \
  | tee "$ART/env_health.log"

echo
echo "[2/3] pytest: ONNX + SafetyReflex/FSM + full mock order + VLM guardrails"
set +e
"$PYTHON" -m pytest -v \
  tests/test_onnx_pipeline.py \
  tests/test_reflex_and_fsm.py \
  tests/test_full_mock_order.py \
  tests/test_vlm_guardrails.py \
  tests/test_contract_and_backend.py \
  tests/test_gate1_trained_onnx.py \
  tests/test_isaac_defaults.py \
  --junitxml="$ART/pytest.xml" \
  --durations=10 \
  2>&1 | tee "$ART/pytest.log"
pytest_status=${PIPESTATUS[0]}
set -e
if [[ "$pytest_status" -ne 0 ]]; then
  echo "PYTEST FAILED (exit $pytest_status); see $ART/pytest.log" >&2
  exit "$pytest_status"
fi

echo
echo "[3/3] summarize JUnit"
"$PYTHON" - "$ART/pytest.xml" <<'PY' | tee "$ART/summary.txt"
import sys
import xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
suite = root.find("testsuite") if root.tag == "testsuites" else root
tests = int(suite.attrib.get("tests", 0))
failures = int(suite.attrib.get("failures", 0))
errors = int(suite.attrib.get("errors", 0))
skipped = int(suite.attrib.get("skipped", 0))
time_s = float(suite.attrib.get("time", 0.0))
print(f"tests={tests} passed={tests - failures - errors - skipped} failures={failures} errors={errors} skipped={skipped} time={time_s:.2f}s")
print("result=PASS" if failures == 0 and errors == 0 else "result=FAIL")
PY

printf '\nLOCAL CPU CI: 100%% PASS\n'
printf 'report: %s\n' "$ART"

#!/usr/bin/env python3
"""Automated Gate 1/2/3 acceptance for local CPU and release bundles."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hal import spec
from hal.mock_robot import MockRobot
from runtime.order_service import OrderRequest, OrderService
from runtime.policy_runner import PolicyRunner
from runtime.recovery_memory import RecoveryMemory
from runtime.safety_reflex import SafetyReflex
from runtime.supervisor import Supervisor
from runtime.types import SafetyMode
from train.rma_policy import build_policy


@dataclass
class GateResult:
    name: str
    passed: bool
    checks: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def gate1_onnx(out_dir: Path) -> GateResult:
    started = time.monotonic()
    result = GateResult("gate1_contract_and_onnx", True)
    rng = np.random.default_rng(0)
    obs = rng.normal(0, 0.1, spec.OBS_DIM).astype(np.float32)
    hist = rng.normal(0, 0.05, spec.HISTORY_SHAPE).astype(np.float32)
    try:
        for skill in spec.SKILL_IDS:
            policy = build_policy(skill)
            action = policy.forward(obs, hist)
            if action.shape != (spec.ACTION_DIM,) or not np.isfinite(action).all():
                raise AssertionError(f"{skill}: bad actor output")
            model_dir = out_dir / skill.split(":")[0]
            onnx_path = policy.export_onnx(model_dir / "policy.onnx")
            runner = PolicyRunner(onnx_path)
            onnx_action = runner.run(obs, hist)
            if not np.isfinite(onnx_action).all():
                raise AssertionError(f"{skill}: NaN from ONNX")
            if float(np.max(np.abs(action - onnx_action))) > 1e-5:
                raise AssertionError(f"{skill}: numpy/ONNX mismatch")
            meta_path = model_dir / "policy_meta.json"
            if not meta_path.exists():
                raise AssertionError(f"{skill}: missing policy_meta.json")
            result.checks[skill] = {
                "onnx": str(onnx_path),
                "max_abs_delta": float(np.max(np.abs(action - onnx_action))),
                "providers": runner.providers,
                "contract": runner.contract_fingerprint,
            }
        dummy = out_dir / "dummy.onnx"
        shutil.copyfile(out_dir / "S1-1" / "policy.onnx", dummy)
        runner = PolicyRunner(dummy)
        result.checks["dummy_onnx"] = {
            "path": str(dummy),
            "action": runner.run(obs, hist).round(5).tolist(),
        }
    except Exception as exc:
        result.passed = False
        result.errors.append(f"{type(exc).__name__}: {exc}")
    result.elapsed_s = round(time.monotonic() - started, 3)
    return result


def gate2_safety(tmp: Path) -> GateResult:
    started = time.monotonic()
    result = GateResult("gate2_safety_and_fsm", True)
    checks: dict[str, Any] = {}
    try:
        reflex = SafetyReflex(SafetyMode.FREE_MOVE)
        decisions = []
        for _ in range(8):
            decision = reflex.process([20.0, 0.0, 15.0])
            decisions.append(decision.to_dict())
            if decision.effective_force_norm < 2.0:
                break
        final = decisions[-1]
        if final["effective_force_norm"] >= 2.0:
            raise AssertionError("25 N compliant retreat did not clear below 2 N")
        if not (0.03 <= final["retreat_distance_m"] <= 0.05):
            raise AssertionError("retreat envelope outside 3-5 cm")
        if final["motion_vector"][2] <= 0:
            raise AssertionError("compliant retreat missing +Z component")
        hard = SafetyReflex(SafetyMode.FREE_MOVE).process([0.0, 0.0, 100.0])
        if hard.status != "HARD_FAULT" or hard.recoverable or not hard.emergency_stop:
            raise AssertionError("100 N did not latch HARD_FAULT")
        checks["reflex"] = {"retreat": decisions, "hard_fault": hard.to_dict()}

        orders = OrderService()
        first = orders.submit(OrderRequest("O-1"), now=100.0)
        dup = orders.submit(OrderRequest("O-1"), now=102.0)
        accepted_after = orders.submit(OrderRequest("O-1"), now=105.1)
        if not (first.accepted and dup.debounced and not dup.accepted and accepted_after.accepted):
            raise AssertionError("5 s debounce did not filter duplicate order")
        checks["debounce"] = {
            "first": first.accepted,
            "duplicate": dup.accepted,
            "accepted_after_5s": accepted_after.accepted,
        }

        robot = MockRobot()
        memory = RecoveryMemory(tmp / "gate2_rollback.jsonl")
        supervisor = Supervisor(robot, memory=memory)
        robot.inject_fault("product_dropped", count=1)
        rolled = supervisor.process_order(OrderRequest("G2-DROP"), now=0.0)
        if rolled is None or not rolled.success or robot.stats.disposed_waste != 1 or rolled.rollbacks != 1:
            raise AssertionError("product drop was not disposed and retried from Stage 2")
        checks["rollback"] = rolled.to_dict()

        robot2 = MockRobot()
        supervisor2 = Supervisor(robot2, memory=RecoveryMemory(tmp / "gate2_pause.jsonl"))
        robot2.inject_fault("product_dropped", count=2)
        paused = supervisor2.process_order(OrderRequest("G2-PAUSE"), now=0.0)
        if paused is None or not paused.paused or not supervisor2.paused:
            raise AssertionError("two consecutive failures did not pause the station")
        if not supervisor2.human_alert:
            raise AssertionError("missing human alert after circuit breaker")
        checks["circuit_breaker"] = {
            "result": paused.to_dict(),
            "alert": supervisor2.human_alert,
        }
        result.checks = checks
    except Exception as exc:
        result.passed = False
        result.errors.append(f"{type(exc).__name__}: {exc}")
    result.elapsed_s = round(time.monotonic() - started, 3)
    return result


def gate3_e2e(tmp: Path) -> GateResult:
    started = time.monotonic()
    result = GateResult("gate3_end_to_end", True)
    try:
        robot = MockRobot()
        trace = tmp / "gate3_paeb.jsonl"
        supervisor = Supervisor(robot, memory=RecoveryMemory(trace))
        run = supervisor.process_order(OrderRequest("G3-1", customer_name="gate"), now=0.0)
        if run is None or not run.success or run.stages_visited[:5] != [1, 2, 3, 4, 5]:
            raise AssertionError(f"full order did not complete: {run}")
        entries = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
        stages = {int(e["stage"]) for e in entries if e.get("stage") is not None}
        if not {1, 2, 3, 4, 5}.issubset(stages):
            raise AssertionError(f"PAEB trace missing stages: {stages}")
        if robot.completed_orders != ["G3-1"] or robot.get_state().stage != 1:
            raise AssertionError("robot did not reset after pickup")
        result.checks = {
            "run": run.to_dict(),
            "trace_entries": len(entries),
            "trace_stages": sorted(stages),
            "robot_reset_stage": robot.get_state().stage,
            "completed_orders": robot.completed_orders,
        }
    except Exception as exc:
        result.passed = False
        result.errors.append(f"{type(exc).__name__}: {exc}")
    result.elapsed_s = round(time.monotonic() - started, 3)
    return result


def run_all(output_dir: str | Path = "artifacts/acceptance") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="egg-waffle-gates-") as raw:
        tmp = Path(raw)
        gates = [gate1_onnx(out / "gate1"), gate2_safety(tmp), gate3_e2e(tmp)]
    report = {
        "schema_version": "1.0",
        "contract_version": spec.CONTRACT_VERSION,
        "contract_fingerprint": spec.contract_fingerprint(),
        "passed": all(g.passed for g in gates),
        "gates": [g.to_dict() for g in gates],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=["all", "1", "2", "3"], default="all")
    parser.add_argument("--output-dir", default="artifacts/acceptance")
    args = parser.parse_args()
    if args.gate == "all":
        report = run_all(args.output_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        sys.exit(0 if report["passed"] else 1)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="egg-waffle-gate-") as raw:
        gate = {
            "1": lambda: gate1_onnx(out / "gate1"),
            "2": lambda: gate2_safety(Path(raw)),
            "3": lambda: gate3_e2e(Path(raw)),
        }[args.gate]()
    print(json.dumps(gate.to_dict(), indent=2, ensure_ascii=False))
    sys.exit(0 if gate.passed else 1)


if __name__ == "__main__":
    main()

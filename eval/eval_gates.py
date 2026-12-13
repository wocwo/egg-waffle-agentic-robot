#!/usr/bin/env python3
"""Gate 1/2/3 release acceptance.

``--mode cpu_mock`` is for local CPU CI only and must never package a release.
``--mode gpu_isaac`` is the only release-acceptable gate. It requires real
trained ONNX artifacts and, for Gate 2/3, an Isaac runtime factory; missing
infrastructure fails closed instead of fabricating a result.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hal import spec
from hal.mock_robot import MockRobot
from runtime.order_service import OrderRequest, OrderService
from runtime.policy_runner import PolicyRunner
from runtime.recovery_memory import RecoveryMemory
from runtime.safety_reflex import SafetyReflex
from runtime.station_services import MockQualityOracle, MockStationServices
from runtime.supervisor import Supervisor
from runtime.types import SafetyMode


class GateConfigurationError(RuntimeError):
    pass


@dataclass
class GateResult:
    name: str
    passed: bool
    checks: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateConfig:
    mode: str = "cpu_mock"
    policy_root: Path = Path("artifacts/policies")
    output_dir: Path = Path("artifacts/acceptance")
    isaac_runtime: str | None = "runtime.isaac_runtime:build_runtime"
    acceptance_path: Path = Path("configs/acceptance_criteria.yaml")


def _load_acceptance(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise GateConfigurationError(f"acceptance config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not data.get("gates"):
        raise GateConfigurationError("acceptance config missing gates")
    return data


def _load_runtime_factory(path: str) -> Any:
    module_name, _, attr = path.partition(":")
    if not module_name or not attr:
        raise GateConfigurationError("--isaac-runtime must be 'module:callable'")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise GateConfigurationError(f"runtime factory not callable: {path}")
    return factory


def discover_policies(policy_root: Path) -> dict[str, Path]:
    """Find five trained policy.onnx files by their policy_meta skill_id."""
    found: dict[str, Path] = {}
    if not policy_root.exists():
        raise GateConfigurationError(f"policy root not found: {policy_root}")
    for model in policy_root.rglob("policy.onnx"):
        meta_path = model.with_name("policy_meta.json")
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        skill = str(meta.get("skill_id", ""))
        if skill in spec.SKILL_IDS:
            found[skill] = model
    missing = [skill for skill in spec.SKILL_IDS if skill not in found]
    if missing:
        raise GateConfigurationError(
            f"no trained ONNX for skills {missing} under {policy_root}; "
            "Gate 1 refuses to create a random NumPy policy"
        )
    return found


def gate1_onnx(config: GateConfig) -> GateResult:
    started = time.monotonic()
    result = GateResult("gate1_trained_onnx_contract", True)
    try:
        acceptance = _load_acceptance(config.acceptance_path)["gates"]["gate1_contract_and_onnx"]
        if int(acceptance["obs_dim"]) != spec.OBS_DIM:
            raise AssertionError("acceptance obs_dim != hal.spec.OBS_DIM")
        if list(acceptance["history_shape"]) != list(spec.HISTORY_SHAPE):
            raise AssertionError("acceptance history_shape != hal.spec.HISTORY_SHAPE")
        if int(acceptance["action_dim"]) != spec.ACTION_DIM:
            raise AssertionError("acceptance action_dim != hal.spec.ACTION_DIM")
        models = discover_policies(config.policy_root)
        rng = np.random.default_rng(0)
        obs = rng.normal(0, 0.1, spec.OBS_DIM).astype(np.float32)
        hist = rng.normal(0, 0.05, spec.HISTORY_SHAPE).astype(np.float32)
        for skill, model_path in models.items():
            runner = PolicyRunner(model_path)
            action = runner.run(obs, hist)
            if action.shape != (spec.ACTION_DIM,) or not np.isfinite(action).all():
                raise AssertionError(f"{skill}: invalid action from trained ONNX")
            if runner.meta.get("contract_fingerprint") not in (None, "", spec.contract_fingerprint()):
                raise AssertionError(f"{skill}: contract fingerprint mismatch")
            result.checks[skill] = {
                "onnx": str(model_path),
                "meta": str(model_path.with_name("policy_meta.json")),
                "backend": runner.meta.get("backend", "unknown"),
                "contract": runner.contract_fingerprint,
                "action_shape": list(action.shape),
            }
    except Exception as exc:
        result.passed = False
        result.errors.append(f"{type(exc).__name__}: {exc}")
    result.elapsed_s = round(time.monotonic() - started, 3)
    return result


def _make_mock_supervisor(tmp: Path, name: str) -> tuple[Supervisor, MockRobot, MockStationServices, MockQualityOracle]:
    robot = MockRobot()
    station = MockStationServices()
    quality = MockQualityOracle()
    supervisor = Supervisor(
        robot,
        station_services=station,
        quality_oracle=quality,
        memory=RecoveryMemory(tmp / f"{name}.jsonl"),
    )
    return supervisor, robot, station, quality


def _isaac_supervisor(config: GateConfig) -> tuple[Supervisor, Any, Any, Any, Any, Any]:
    if config.mode != "gpu_isaac":
        raise GateConfigurationError("Isaac runtime requested outside gpu_isaac mode")
    if not config.isaac_runtime:
        raise GateConfigurationError(
            "gpu_isaac Gate 2/3 requires --isaac-runtime module:factory returning "
            "(supervisor, robot, station_services, quality_oracle[, force_injector, fault_injector])"
        )
    factory = _load_runtime_factory(config.isaac_runtime)
    obj = factory()
    if not isinstance(obj, (tuple, list)) or len(obj) < 4:
        raise GateConfigurationError("Isaac runtime factory must return at least 4 objects")
    supervisor, robot, station, quality = obj[:4]
    force_injector = obj[4] if len(obj) > 4 else None
    fault_injector = obj[5] if len(obj) > 5 else None
    if not isinstance(supervisor, Supervisor):
        raise GateConfigurationError("Isaac runtime factory did not return a Supervisor")
    return supervisor, robot, station, quality, force_injector, fault_injector


def _decision_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    if isinstance(value, dict):
        return value
    raise GateConfigurationError(f"force injector returned unsupported value: {type(value).__name__}")


def gate2_safety(config: GateConfig) -> GateResult:
    started = time.monotonic()
    result = GateResult("gate2_safety_and_fsm", True)
    try:
        acceptance = _load_acceptance(config.acceptance_path)["gates"]["gate2_safety_and_fsm"]
        free_trigger = float(acceptance["free_move_trigger_n"])
        hard_trigger = float(acceptance["hard_fault_trigger_n"])
        if abs(free_trigger - spec.FREE_MOVE_CONTACT_N) > 1e-6:
            raise AssertionError("acceptance free_move_trigger_n != hal.spec.FREE_MOVE_CONTACT_N")
        if abs(hard_trigger - spec.HARD_LIMIT_N) > 1e-6:
            raise AssertionError("acceptance hard_fault_trigger_n != hal.spec.HARD_LIMIT_N")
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
        hard = SafetyReflex(SafetyMode.FREE_MOVE).process([0.0, 0.0, hard_trigger + 5.0])
        if hard.status != "HARD_FAULT" or hard.recoverable or not hard.emergency_stop:
            raise AssertionError("100 N did not latch HARD_FAULT")

        orders = OrderService()
        first = orders.submit(OrderRequest("O-1"), now=100.0)
        dup = orders.submit(OrderRequest("O-1"), now=102.0)
        after = orders.submit(OrderRequest("O-1"), now=105.1)
        if not (first.accepted and dup.debounced and not dup.accepted and after.accepted):
            raise AssertionError("5 s debounce did not filter duplicate order")

        with tempfile.TemporaryDirectory(prefix="egg-gate2-") as raw:
            tmp = Path(raw)
            if config.mode == "gpu_isaac":
                supervisor, robot, station, quality, force_injector, fault_injector = _isaac_supervisor(config)
                if force_injector is None or fault_injector is None:
                    raise GateConfigurationError(
                        "gpu_isaac Gate 2 requires force_injector and fault_injector from the runtime factory"
                    )
                robot.reset()
                real25 = _decision_dict(force_injector(25.0))
                real100 = _decision_dict(force_injector(100.0))
                if real25.get("status") != "BLOCKED_BY_CONTACT" or not real25.get("recoverable", False):
                    raise AssertionError(f"real Isaac 25 N did not trigger compliant block: {real25}")
                if real100.get("status") != "HARD_FAULT" or real100.get("recoverable", True):
                    raise AssertionError(f"real Isaac 100 N did not latch HARD_FAULT: {real100}")
                # The 100 N probe latches the e-stop; test reset is explicit.
                robot.reset()
                fault_injector("product_dropped", 1)
            else:
                supervisor, robot, station, quality = _make_mock_supervisor(tmp, "rollback")
                if hasattr(robot, "inject_fault"):
                    robot.inject_fault("product_dropped", count=1)
            rolled = supervisor.process_order(OrderRequest("G2-DROP"), now=0.0)
            if rolled is None or not rolled.success:
                raise AssertionError("drop recovery order did not succeed")
            disposed = getattr(station, "disposed_waste", 0)
            if disposed < 1:
                raise AssertionError("product drop did not dispose waste")

            if config.mode == "cpu_mock":
                supervisor2, robot2, _, _ = _make_mock_supervisor(tmp, "pause")
                robot2.inject_fault("product_dropped", count=2)
                paused = supervisor2.process_order(OrderRequest("G2-PAUSE"), now=0.0)
                if paused is None or not paused.paused or not supervisor2.paused:
                    raise AssertionError("two consecutive failures did not pause")
                if not supervisor2.human_alert:
                    raise AssertionError("missing human alert")
            else:
                # Fresh runtime instance for the circuit-breaker test.
                supervisor2, robot2, station2, quality2, force2, fault2 = _isaac_supervisor(config)
                robot2.reset()
                fault2("product_dropped", 2)
                paused = supervisor2.process_order(OrderRequest("G2-PAUSE-2"), now=0.0)
                if paused is None or not paused.paused or not supervisor2.paused:
                    raise AssertionError("Isaac two consecutive failures did not pause")
                if not supervisor2.human_alert:
                    raise AssertionError("Isaac missing human alert")
        result.checks = {
            "reflex": {"final": final, "hard_fault": hard.to_dict()},
            "debounce": {"first": first.accepted, "duplicate": dup.accepted, "after": after.accepted},
            "drop_recovery": rolled.to_dict(),
            "paused": None if config.mode == "cpu_mock" else "checked_by_isaac_runtime",
        }
    except Exception as exc:
        result.passed = False
        result.errors.append(f"{type(exc).__name__}: {exc}")
    result.elapsed_s = round(time.monotonic() - started, 3)
    return result


def gate3_e2e(config: GateConfig) -> GateResult:
    started = time.monotonic()
    result = GateResult("gate3_end_to_end", True)
    try:
        required_stages = list(_load_acceptance(config.acceptance_path)["gates"]["gate3_end_to_end"]["required_stages"])
        with tempfile.TemporaryDirectory(prefix="egg-gate3-") as raw:
            tmp = Path(raw)
            if config.mode == "gpu_isaac":
                supervisor, robot, station, quality, _, _ = _isaac_supervisor(config)
            else:
                supervisor, robot, station, quality = _make_mock_supervisor(tmp, "e2e")
            run = supervisor.process_order(OrderRequest("G3-1", customer_name="gate"), now=0.0)
            if run is None or not run.success or run.stages_visited[:len(required_stages)] != required_stages:
                raise AssertionError(f"full order did not complete: {run}")
            entries = [json.loads(line) for line in supervisor.memory.path.read_text(encoding="utf-8").splitlines() if line.strip()]
            stages = {int(e["stage"]) for e in entries if e.get("stage") is not None}
            if not {1, 2, 3, 4, 5}.issubset(stages):
                raise AssertionError(f"PAEB trace missing stages: {stages}")
            if hasattr(robot, "get_state") and getattr(robot.get_state(), "estop", False):
                raise AssertionError("robot is in emergency stop after order")
            result.checks = {
                "run": run.to_dict(),
                "trace_entries": len(entries),
                "trace_stages": sorted(stages),
                "completed_orders": list(getattr(station, "completed_orders", [])),
            }
    except Exception as exc:
        result.passed = False
        result.errors.append(f"{type(exc).__name__}: {exc}")
    result.elapsed_s = round(time.monotonic() - started, 3)
    return result


def run_all(config: GateConfig) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    acceptance = _load_acceptance(config.acceptance_path)
    if config.mode == "gpu_isaac":
        gates = [gate1_onnx(config), gate2_safety(config), gate3_e2e(config)]
    else:
        gates = [gate1_onnx(config), gate2_safety(config), gate3_e2e(config)]
    report = {
        "schema_version": "2.0",
        "mode": config.mode,
        "release_eligible": config.mode == "gpu_isaac",
        "contract_version": spec.CONTRACT_VERSION,
        "contract_fingerprint": spec.contract_fingerprint(),
        "acceptance_keys": sorted(acceptance.get("gates", {}).keys()),
        "passed": all(g.passed for g in gates),
        "gates": [g.to_dict() for g in gates],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (config.output_dir / "gate_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["cpu_mock", "gpu_isaac"], required=True)
    parser.add_argument("--policy-root", default="artifacts/policies")
    parser.add_argument("--output-dir", default="artifacts/acceptance")
    parser.add_argument("--isaac-runtime", default="runtime.isaac_runtime:build_runtime")
    parser.add_argument("--acceptance-config", default="configs/acceptance_criteria.yaml")
    args = parser.parse_args()
    config = GateConfig(
        mode=args.mode,
        policy_root=Path(args.policy_root),
        output_dir=Path(args.output_dir),
        isaac_runtime=args.isaac_runtime,
        acceptance_path=Path(args.acceptance_config),
    )
    report = run_all(config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

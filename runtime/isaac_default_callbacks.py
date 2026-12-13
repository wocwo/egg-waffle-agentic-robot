"""Default simulation callbacks for zero-environment-variable G1-D runs.

These are simulation-side defaults, not MockRobot substitutes:
* station announcements/completion/waste are event records for the lab_shop sim;
* quality uses simulator ground truth, not a fake camera/VLM result;
* force/fault injection delegates to the existing Isaac task's test hooks and
  raises if the task does not expose them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hal import spec
from runtime.safety_reflex import SafetyReflex
from runtime.station_services import IsaacStationServices, SimulationQualityOracle
from runtime.types import SafetyMode


class DefaultCallbackError(RuntimeError):
    pass


def default_announce(order_number: str) -> dict[str, Any]:
    return {"event": "customer_announcement", "order_number": str(order_number), "simulated": True}


def default_complete(order_id: str) -> dict[str, Any]:
    return {"event": "order_complete", "order_id": str(order_id), "simulated": True}


def default_dispose(order_id: str) -> dict[str, Any]:
    return {"event": "waste_dispose", "order_id": str(order_id), "simulated": True}


def no_video_image_provider(world: Any) -> dict[str, Any]:
    """No RTX camera / no Replicator when --no-video is active."""
    return {}


def make_default_station_services(env: Any = None) -> IsaacStationServices:
    def dispose(order_id: str) -> dict[str, Any]:
        # Prefer the existing task's waste/reset hook, then fall back to a
        # simulation event record. This never pretends to be a real robot.
        targets = (env, getattr(env, "unwrapped", None)) if env is not None else ()
        for target in targets:
            for name in ("dispose_waste", "reset_waste"):
                fn = getattr(target, name, None)
                if callable(fn):
                    result = fn(str(order_id))
                    return {"event": "waste_dispose", "order_id": str(order_id), "result": result, "simulated": True}
        return default_dispose(order_id)

    return IsaacStationServices(
        env=env,
        announce_callback=default_announce,
        complete_callback=default_complete,
        dispose_callback=dispose,
    )


def make_default_quality_oracle() -> SimulationQualityOracle:
    return SimulationQualityOracle()


class DefaultForceInjector:
    """Call the task's real force hook, then run SafetyReflex on the result."""

    def __init__(self, env: Any, robot: Any) -> None:
        self.env = env
        self.robot = robot

    def __call__(self, force_n: float) -> Any:
        for target in (self.env, getattr(self.env, "unwrapped", None)):
            fn = getattr(target, "inject_contact_force", None)
            if callable(fn):
                raw = fn(float(force_n))
                if hasattr(raw, "status") and hasattr(raw, "recoverable"):
                    return raw
                if isinstance(raw, dict) and "status" in raw:
                    return raw
                if raw is not None:
                    vec = np.asarray(raw, dtype=np.float64).reshape(-1)
                    if vec.size >= 3:
                        return SafetyReflex(SafetyMode.FREE_MOVE).process(vec[:3])
        # The task may expose only the measured F/T after applying force.
        get_force = getattr(self.robot, "get_contact_force", None)
        if callable(get_force):
            vec = np.asarray(get_force("right"), dtype=np.float64).reshape(-1)
            if vec.size >= 3 and np.linalg.norm(vec) > spec.CONTACT_CLEAR_N:
                return SafetyReflex(SafetyMode.FREE_MOVE).process(vec[:3])
        raise DefaultCallbackError("default force injector: task has no inject_contact_force hook")


class DefaultFaultInjector:
    def __init__(self, env: Any, robot: Any) -> None:
        self.env = env
        self.robot = robot

    def __call__(self, kind: str, count: int = 1) -> Any:
        for target in (self.env, getattr(self.env, "unwrapped", None)):
            fn = getattr(target, "inject_fault", None)
            if callable(fn):
                return fn(str(kind), int(count))
        raise DefaultCallbackError(f"default fault injector: task has no inject_fault for {kind!r}")


def make_default_force_injector(env: Any, robot: Any) -> DefaultForceInjector:
    return DefaultForceInjector(env, robot)


def make_default_fault_injector(env: Any, robot: Any) -> DefaultFaultInjector:
    return DefaultFaultInjector(env, robot)

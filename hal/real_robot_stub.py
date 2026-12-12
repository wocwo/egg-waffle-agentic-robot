"""Fail-closed scaffold for the real robot integration.

This file is intentionally NOT a fake working driver. It validates that all
hardware-specific TODO fields have been filled, then requires the integrator to
implement the vendor SDK calls. Shipping a silent stub to hardware is unsafe.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hal import spec
from hal.base_robot import BaseRobot, HALActionResult, RobotState, StepResult


class RealRobotNotConfiguredError(RuntimeError):
    pass


class RealRobotStub(BaseRobot):
    def __init__(self, config_path: str | Path = "configs/robot_and_station.yaml") -> None:
        self.config_path = Path(config_path)
        self.config: dict[str, Any] = {}
        self._connected = False

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            raise RealRobotNotConfiguredError(f"hardware config not found: {self.config_path}")
        with self.config_path.open("r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh) or {}
        todos: list[str] = []

        def walk(node: Any, prefix: str = "") -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    walk(value, f"{prefix}.{key}" if prefix else str(key))
            elif isinstance(node, str) and "TODO" in node:
                todos.append(prefix)
            elif isinstance(node, list):
                for idx, value in enumerate(node):
                    walk(value, f"{prefix}[{idx}]")

        walk(config)
        if todos:
            raise RealRobotNotConfiguredError(
                "hardware config still contains TODO values: " + ", ".join(todos)
            )
        return config

    def connect(self) -> None:
        self.config = self._load_config()
        raise RealRobotNotConfiguredError(
            "RealRobotStub is intentionally fail-closed: implement the vendor SDK "
            "connect handshake, watchdog and hardware safety relay before use."
        )

    def close(self) -> None:
        self._connected = False

    def reset(self) -> RobotState:
        raise RealRobotNotConfiguredError("real robot reset is not implemented")

    def get_state(self) -> RobotState:
        raise RealRobotNotConfiguredError("real robot state is not implemented")

    def get_observation(self, stage: int = 1) -> np.ndarray:
        spec.validate_observation(np.zeros(spec.OBS_DIM))
        raise RealRobotNotConfiguredError("real robot observation is not implemented")

    def command_action(self, action: np.ndarray) -> StepResult:
        spec.clip_action(action)
        raise RealRobotNotConfiguredError(
            "refusing to command real hardware: watchdog and F/T verification missing"
        )

    def get_contact_force(self, arm: str = "right") -> np.ndarray:
        raise RealRobotNotConfiguredError("real robot F/T sensor is not implemented")

    def get_tilt_deg(self) -> float:
        raise RealRobotNotConfiguredError("real robot IMU is not implemented")

    def emergency_stop(self, reason: str = "") -> None:
        raise RealRobotNotConfiguredError(
            "hardware e-stop relay not wired: do not release this adapter to production"
        )

    def inject_fault(self, kind: str, value: Any = None, count: int = 1) -> None:
        raise RealRobotNotConfiguredError("fault injection is forbidden on real hardware")

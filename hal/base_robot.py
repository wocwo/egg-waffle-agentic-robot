"""HAL abstract interfaces shared by mock, Isaac and real-robot adapters.

The runtime is only allowed to depend on this interface and ``hal.spec``. Any
hardware-specific detail belongs behind a concrete adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hal import spec


@dataclass
class RobotState:
    """Raw sensor truth reported by the HAL (not a policy observation)."""

    q: np.ndarray
    dq: np.ndarray
    gripper_opening: np.ndarray
    ee_pose_left: np.ndarray
    ee_pose_right: np.ndarray
    torso_yaw: float = 0.0
    held_items: dict[str, str] = field(default_factory=dict)
    estop: bool = False
    stage: int = 1
    battery_pct: float = 100.0
    timestamp_s: float = 0.0

    def copy(self) -> "RobotState":
        return RobotState(
            q=self.q.copy(),
            dq=self.dq.copy(),
            gripper_opening=self.gripper_opening.copy(),
            ee_pose_left=self.ee_pose_left.copy(),
            ee_pose_right=self.ee_pose_right.copy(),
            torso_yaw=float(self.torso_yaw),
            held_items=dict(self.held_items),
            estop=bool(self.estop),
            stage=int(self.stage),
            battery_pct=float(self.battery_pct),
            timestamp_s=float(self.timestamp_s),
        )


@dataclass
class StepResult:
    observation: np.ndarray
    force_vec: np.ndarray
    tilt_deg: float
    contact: bool
    events: list[str] = field(default_factory=list)
    estop: bool = False


@dataclass
class HALActionResult:
    name: str
    success: bool
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class BaseRobot(ABC):
    """Minimal HAL contract consumed by ``runtime`` and ``stages``."""

    @abstractmethod
    def connect(self) -> None:
        """Open the transport and verify the safety relay."""

    @abstractmethod
    def close(self) -> None:
        """Release hardware/transport resources."""

    @abstractmethod
    def reset(self) -> RobotState:
        """Return to a clean, stationary home pose."""

    @abstractmethod
    def get_state(self) -> RobotState:
        """Return a coherent snapshot of sensor truth."""

    @abstractmethod
    def get_observation(self, stage: int = 1) -> np.ndarray:
        """Return the unified flattened observation from :mod:`hal.spec`."""

    @abstractmethod
    def command_action(self, action: np.ndarray) -> StepResult:
        """Execute one normalized action with a hard watchdog."""

    @abstractmethod
    def get_contact_force(self, arm: str = "right") -> np.ndarray:
        """Return the reaction force at the tool in robot-local N."""

    @abstractmethod
    def get_tilt_deg(self) -> float:
        """Return absolute tool/body tilt in degrees."""

    @abstractmethod
    def emergency_stop(self, reason: str = "") -> None:
        """Latch a hardware stop; requires explicit reset/recovery."""

    # High-level primitives used by deterministic stage scripts. They must be
    # idempotent and must themselves respect SafetyReflex limits.
    def move_to(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        return HALActionResult("move_to", False, "not implemented by adapter")

    def grasp(self, object_id: str, arm: str = "left") -> HALActionResult:
        return HALActionResult("grasp", False, "not implemented by adapter")

    def release(self, arm: str = "left") -> HALActionResult:
        return HALActionResult("release", False, "not implemented by adapter")

    def pour(self) -> HALActionResult:
        return HALActionResult("pour", False, "not implemented by adapter")

    def flip(self) -> HALActionResult:
        return HALActionResult("flip", False, "not implemented by adapter")

    def demold(self) -> HALActionResult:
        return HALActionResult("demold", False, "not implemented by adapter")

    def place(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        return HALActionResult("place", False, "not implemented by adapter")

    def dispose_waste(self) -> HALActionResult:
        return HALActionResult("dispose_waste", False, "not implemented by adapter")

    def call_customer(self, order_number: str) -> HALActionResult:
        return HALActionResult("call_customer", False, "not implemented by adapter")

    def home(self) -> HALActionResult:
        return HALActionResult("home", False, "not implemented by adapter")

    def inject_fault(self, kind: str, value: Any = None, count: int = 1) -> None:
        """Mock/Isaac-only test hook. Real adapters must reject this."""

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "obs_dim": spec.OBS_DIM,
            "history_shape": spec.HISTORY_SHAPE,
            "action_dim": spec.ACTION_DIM,
            "contract_version": spec.CONTRACT_VERSION,
        }

    def __enter__(self) -> "BaseRobot":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

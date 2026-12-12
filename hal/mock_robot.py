"""Deterministic CPU mock robot with explicit fault injection.

The mock is intentionally small but obeys the same HAL contract as the real
robot. It is the workhorse of local CI: every failure path (over-force, tilt,
empty grasp, dropped product, undercooked/burnt waffle) is injectable and
observable.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from hal import spec
from hal.base_robot import BaseRobot, HALActionResult, RobotState, StepResult


@dataclass
class MockStats:
    steps: int = 0
    actions: int = 0
    grasps: int = 0
    drops: int = 0
    disposed_waste: int = 0
    announcements: int = 0
    empty_grasps: int = 0
    overforce_events: int = 0
    hard_faults: int = 0
    resets: int = 0


class MockRobot(BaseRobot):
    """A deterministic 14-DoF dual-arm mock with a 6-axis F/T surrogate."""

    def __init__(self, seed: int = 0, stage: int = 1) -> None:
        self._rng = np.random.default_rng(seed)
        self._connected = False
        self._stage = int(stage)
        self._clock = 0.0
        self._q = np.zeros(14, dtype=np.float64)
        self._dq = np.zeros(14, dtype=np.float64)
        self._gripper = np.array([1.0, 1.0], dtype=np.float64)  # open
        self._ee_left = np.array([0.32, -0.30, 1.02, 0.0, 0.0, 0.0, 1.0])
        self._ee_right = np.array([0.38, 0.28, 1.05, 0.0, 0.0, 0.0, 1.0])
        self._torso_yaw = 0.0
        self._force = np.zeros(6, dtype=np.float64)  # left xyz, right xyz
        self._tilt_deg = 0.0
        self._held: dict[str, str] = {}
        self._estop = False
        self._faults: dict[str, deque[Any]] = defaultdict(deque)
        self._fault_log: list[dict[str, Any]] = []
        self.stats = MockStats()
        self.completed_orders: list[str] = []
        self.quality_events: list[dict[str, Any]] = []
        self.last_error: str = ""

    # ------------------------------------------------------------------
    # Connections / lifecycle
    # ------------------------------------------------------------------
    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def reset(self) -> RobotState:
        self._q[:] = 0.0
        self._dq[:] = 0.0
        self._gripper[:] = 1.0
        self._ee_left[:] = [0.32, -0.30, 1.02, 0.0, 0.0, 0.0, 1.0]
        self._ee_right[:] = [0.38, 0.28, 1.05, 0.0, 0.0, 0.0, 1.0]
        self._torso_yaw = 0.0
        self._force[:] = 0.0
        self._tilt_deg = 0.0
        self._held.clear()
        self._estop = False
        self._faults.clear()
        self.stats.resets += 1
        self._stage = 1
        self._clock += 0.001
        return self.get_state()

    def emergency_stop(self, reason: str = "") -> None:
        self._estop = True
        self.last_error = reason or "emergency stop"
        self.stats.hard_faults += 1

    # ------------------------------------------------------------------
    # Fault injection
    # ------------------------------------------------------------------
    def inject_fault(self, kind: str, value: Any = None, count: int = 1) -> None:
        """Queue a deterministic fault.

        Supported kinds
        ---------------
        ``overforce``: float newtons (or dict with ``force_n``/``vec``).
        ``tilt``: degrees, applied immediately and persistently.
        ``empty_grasp``: next grasp closes on air.
        ``quality``: one of undercooked/burnt/damaged, consumed by Stage 3.
        ``product_dropped``: next Stage 4 place drops the box.
        """
        if count < 1:
            raise ValueError("count must be >= 1")
        if kind == "tilt":
            self._tilt_deg = float(value if value is not None else 7.0)
            self._fault_log.append({"kind": kind, "value": self._tilt_deg})
            return
        for _ in range(count):
            self._faults[kind].append(value)
        self._fault_log.append({"kind": kind, "value": value, "count": count})

    def has_fault(self, kind: str) -> bool:
        return bool(self._faults.get(kind))

    def consume_fault(self, kind: str) -> Any:
        queue = self._faults.get(kind)
        if not queue:
            return None
        value = queue.popleft()
        return True if value is None else value

    def clear_faults(self) -> None:
        self._faults.clear()
        self._tilt_deg = 0.0
        self._force[:] = 0.0

    def get_fault_log(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._fault_log]

    # ------------------------------------------------------------------
    # Sensor truth
    # ------------------------------------------------------------------
    def set_contact_force(
        self,
        force_vec: Any,
        arm: str = "right",
    ) -> None:
        vec = np.asarray(force_vec, dtype=np.float64).reshape(-1)
        if vec.size == 3:
            norm = float(np.linalg.norm(vec))
            vec = vec / max(norm, 1e-9) * norm
            if arm == "left":
                self._force[0:3] = vec
            else:
                self._force[3:6] = vec
        elif vec.size == 6:
            self._force[:] = vec
        else:
            raise ValueError("force_vec must have 3 or 6 values")
        if np.linalg.norm(vec) > spec.HARD_LIMIT_N:
            self.emergency_stop("contact force above hardware hard limit")

    def get_contact_force(self, arm: str = "right") -> np.ndarray:
        if arm == "left":
            return self._force[0:3].copy()
        if arm == "both":
            return self._force.copy()
        return self._force[3:6].copy()

    def get_tilt_deg(self) -> float:
        return float(self._tilt_deg)

    def get_state(self) -> RobotState:
        return RobotState(
            q=self._q.copy(),
            dq=self._dq.copy(),
            gripper_opening=self._gripper.copy(),
            ee_pose_left=self._ee_left.copy(),
            ee_pose_right=self._ee_right.copy(),
            torso_yaw=float(self._torso_yaw),
            held_items=dict(self._held),
            estop=bool(self._estop),
            stage=int(self._stage),
            timestamp_s=float(self._clock),
        )

    def get_observation(self, stage: int | None = None) -> np.ndarray:
        stage = self._stage if stage is None else int(stage)
        base = np.zeros(3)
        target_left = np.array([0.32, -0.28, 1.04])  # cup dispenser
        target_right = np.array([0.55, 0.0, 1.02])   # waffle iron
        return spec.make_observation(
            joint_pos=self._q,
            joint_vel=self._dq,
            ee_pose_left=self._ee_left,
            ee_pose_right=self._ee_right,
            ee_force_left=self._force[0:3],
            ee_force_right=self._force[3:6],
            torso_yaw=self._torso_yaw,
            target_rel_left=spec.relative_target_local(target_left, self._ee_left[:3], base, self._torso_yaw),
            target_rel_right=spec.relative_target_local(target_right, self._ee_right[:3], base, self._torso_yaw),
            stage=stage,
            gripper_state=self._gripper,
        )

    @property
    def stage(self) -> int:
        return self._stage

    def set_stage(self, stage: int) -> None:
        if not 1 <= int(stage) <= 5:
            raise ValueError("stage must be 1..5")
        self._stage = int(stage)

    # ------------------------------------------------------------------
    # Low-level action path
    # ------------------------------------------------------------------
    def command_action(self, action: np.ndarray) -> StepResult:
        if self._estop:
            return StepResult(
                observation=self.get_observation(),
                force_vec=self.get_contact_force("right"),
                tilt_deg=self.get_tilt_deg(),
                contact=False,
                events=["estop_latched"],
                estop=True,
            )
        a = spec.clip_action(action)
        self.stats.steps += 1
        self.stats.actions += 1
        self._clock += 1.0 / 100.0

        over = self.consume_fault("overforce")
        if over is not None:
            if isinstance(over, dict):
                vec = over.get("vec", [0.0, 0.0, float(over.get("force_n", 25.0))])
            else:
                vec = [0.0, 0.0, float(over)]
            self.set_contact_force(vec, "right")
            self.stats.overforce_events += 1

        self._q += 0.015 * a[:14]
        self._dq = 0.7 * self._dq + 0.3 * a[:14]
        self._gripper = np.clip((a[14:16] + 1.0) / 2.0, 0.0, 1.0)
        self._ee_left[:3] += 0.002 * a[0:3]
        self._ee_right[:3] += 0.002 * a[7:10]
        self._torso_yaw = float(np.clip(self._torso_yaw + 0.001 * a[13], -1.65, 1.65))
        if self._tilt_deg > spec.MAX_TILT_DEG:
            self.last_error = "tilt_limit_exceeded"
        self._force *= 0.7
        events = []
        if self._force[3:6].any():
            events.append("contact")
        return StepResult(
            observation=self.get_observation(),
            force_vec=self.get_contact_force("right"),
            tilt_deg=self.get_tilt_deg(),
            contact=bool(np.linalg.norm(self._force[3:6]) > 0.2),
            events=events,
            estop=self._estop,
        )

    # ------------------------------------------------------------------
    # Deterministic primitives
    # ------------------------------------------------------------------
    def _finish(
        self,
        name: str,
        success: bool,
        message: str = "",
        data: dict[str, Any] | None = None,
    ) -> HALActionResult:
        self._clock += 0.02
        if not success:
            self.last_error = message
        if success and name in {"pour", "flip", "demold", "place", "home", "dispose_waste"}:
            # At rest the wrist F/T reads unloaded after the primitive completes.
            self._force[:] = 0.0
        return HALActionResult(name, success, message, data or {})

    def move_to(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        if self._estop:
            return self._finish("move_to", False, "estop_latched")
        if self._tilt_deg > spec.MAX_TILT_DEG:
            return self._finish("move_to", False, f"tilt_limit_exceeded:{self._tilt_deg:.1f}deg")
        xyz = np.asarray(target_xyz, dtype=np.float64).reshape(-1)
        if xyz.size != 3 or not np.isfinite(xyz).all():
            return self._finish("move_to", False, "invalid_target")
        if arm == "left":
            self._ee_left[:3] = xyz
            self._force[0:3] = [0.0, 0.0, 2.0]
        else:
            self._ee_right[:3] = xyz
            self._force[3:6] = [0.0, 0.0, 3.0]
        return self._finish("move_to", True, "reached", {"arm": arm, "xyz": xyz.tolist()})

    def grasp(self, object_id: str, arm: str = "left") -> HALActionResult:
        if self._estop:
            return self._finish("grasp", False, "estop_latched")
        if self.consume_fault("empty_grasp") is not None:
            self.stats.empty_grasps += 1
            self._gripper[0 if arm == "left" else 1] = 0.05
            return self._finish("grasp", False, "empty_grasp", {"object_id": object_id})
        self._held[arm] = str(object_id)
        self._gripper[0 if arm == "left" else 1] = 0.0
        self.stats.grasps += 1
        return self._finish("grasp", True, "grasped", {"object_id": object_id, "arm": arm})

    def release(self, arm: str = "left") -> HALActionResult:
        held = self._held.pop(arm, None)
        self._gripper[0 if arm == "left" else 1] = 1.0
        return self._finish("release", True, "released", {"object_id": held, "arm": arm})

    def pour(self) -> HALActionResult:
        if "cup" not in self._held.values() and "batter_cup" not in self._held.values():
            return self._finish("pour", False, "no_batter_cup")
        self._force[3:6] = [0.0, 0.0, 30.0]
        self._torso_yaw = 0.35
        return self._finish("pour", True, "poured")

    def flip(self) -> HALActionResult:
        if self._tilt_deg > spec.MAX_TILT_DEG:
            return self._finish("flip", False, "tilt_limit_exceeded")
        if "cup" not in self._held.values() and "batter_cup" not in self._held.values():
            return self._finish("flip", False, "cup_not_held")
        self._force[3:6] = [0.0, 0.0, 28.0]
        return self._finish("flip", True, "flipped")

    def demold(self) -> HALActionResult:
        if self._tilt_deg > spec.MAX_TILT_DEG:
            return self._finish("demold", False, "tilt_limit_exceeded")
        self._force[3:6] = [0.0, 0.0, 32.0]
        return self._finish("demold", True, "demolded")

    def place(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        if self._estop:
            return self._finish("place", False, "estop_latched")
        if self.consume_fault("product_dropped") is not None:
            self.stats.drops += 1
            self._force[3:6] = [0.0, 0.0, 8.0]
            self._held.clear()
            return self._finish("place", False, "product_dropped", {"target": list(target_xyz)})
        xyz = np.asarray(target_xyz, dtype=np.float64).reshape(-1)
        if xyz.size != 3:
            return self._finish("place", False, "invalid_target")
        self._ee_right[:3] = xyz
        self._held["packed_box"] = "packed_box"
        self._force[3:6] = [0.0, 0.0, 2.0]
        return self._finish("place", True, "placed", {"target": xyz.tolist()})

    def dispose_waste(self) -> HALActionResult:
        self._held.clear()
        self._force[3:6] = [0.0, 0.0, 0.0]
        self.stats.disposed_waste += 1
        return self._finish("dispose_waste", True, "waste_disposed")

    def call_customer(self, order_number: str) -> HALActionResult:
        self.stats.announcements += 1
        return self._finish("call_customer", True, "announced", {"order_number": order_number})

    def home(self) -> HALActionResult:
        self._q[:] = 0.0
        self._dq[:] = 0.0
        self._gripper[:] = 1.0
        self._ee_left[:3] = [0.32, -0.30, 1.02]
        self._ee_right[:3] = [0.38, 0.28, 1.05]
        self._torso_yaw = 0.0
        self._force[:] = 0.0
        self._held.clear()
        self._stage = 1
        return self._finish("home", True, "at_home")

    def complete_order(self, order_id: str) -> None:
        self.completed_orders.append(order_id)

    def query_quality(self) -> str | None:
        value = self.consume_fault("quality")
        if value is not None:
            self.quality_events.append({"quality": str(value)})
            return str(value)
        return None

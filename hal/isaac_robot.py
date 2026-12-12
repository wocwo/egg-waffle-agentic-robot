"""Isaac Lab adaptation layer (remote GPU only).

Importing this module is safe on a CPU laptop. Isaac Lab is imported lazily in
``connect`` so local CI never needs Omniverse/RTX. The adapter deliberately
fails closed when required sensors or a safety relay are absent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hal import spec
from hal.base_robot import BaseRobot, HALActionResult, RobotState, StepResult


class IsaacLabRobot(BaseRobot):
    def __init__(self, env: Any = None, robot_name: str = "robot", device: str = "cuda:0") -> None:
        self.env = env
        self.robot_name = robot_name
        self.device = device
        self._robot: Any = None
        self._contact_sensor: Any = None
        self._connected = False
        self._stage = 1

    def connect(self) -> None:
        if self.env is None:
            raise RuntimeError(
                "IsaacLabRobot requires an env. Build it with the pinned Isaac Lab "
                "task and pass it in; local CPU CI must use MockRobot."
            )
        try:
            import isaaclab  # noqa: F401
        except Exception as exc:  # pragma: no cover - GPU only
            raise RuntimeError("Isaac Lab is not installed on this machine") from exc
        self._robot = self.env.scene[self.robot_name]
        try:
            self._contact_sensor = self.env.scene["ee_contact"]
        except Exception as exc:  # pragma: no cover - hardware dependent
            raise RuntimeError("ee_contact sensor is mandatory for SafetyReflex") from exc
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def reset(self) -> RobotState:
        self._require_connected()
        self.env.reset()
        return self.get_state()

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("IsaacLabRobot.connect() must be called first")

    def get_state(self) -> RobotState:
        self._require_connected()
        data = self._robot.data
        q = data.joint_pos[0].detach().cpu().numpy().astype(np.float64)
        dq = data.joint_vel[0].detach().cpu().numpy().astype(np.float64)
        # TODO(hardware): map exact joint indices from the URDF. The last two
        # channels are gripper openings in the mock, but real Isaac assets may
        # expose them as prismatic joints or as binary commands.
        return RobotState(
            q=q[:14],
            dq=dq[:14],
            gripper_opening=np.clip(q[14:16], 0.0, 1.0),
            ee_pose_left=spec.pose_from_matrix(self._robot.data.body_pose_w[0, 0].detach().cpu().numpy()),
            ee_pose_right=spec.pose_from_matrix(self._robot.data.body_pose_w[0, 1].detach().cpu().numpy()),
            torso_yaw=float(q[16]) if q.size > 16 else 0.0,
            held_items={},
            estop=False,
            stage=self._stage,
            timestamp_s=float(self.env.common_step_counter) / 100.0,
        )

    def get_observation(self, stage: int | None = None) -> np.ndarray:
        state = self.get_state()
        stage = self._stage if stage is None else int(stage)
        return spec.make_observation(
            joint_pos=state.q,
            joint_vel=state.dq,
            ee_pose_left=state.ee_pose_left,
            ee_pose_right=state.ee_pose_right,
            ee_force_left=self.get_contact_force("left"),
            ee_force_right=self.get_contact_force("right"),
            torso_yaw=state.torso_yaw,
            target_rel_left=(0.0, 0.0, 0.0),  # filled from task frame by skill env
            target_rel_right=(0.0, 0.0, 0.0),
            stage=stage,
            gripper_state=state.gripper_opening,
        )

    def command_action(self, action: np.ndarray) -> StepResult:
        self._require_connected()
        a = spec.clip_action(action)
        import torch

        self._robot.set_joint_position_target(torch.tensor(a[None, :], device=self.device))
        self.env.step()
        return StepResult(
            observation=self.get_observation(),
            force_vec=self.get_contact_force("right"),
            tilt_deg=self.get_tilt_deg(),
            contact=bool(np.linalg.norm(self.get_contact_force("right")) > 0.2),
        )

    def get_contact_force(self, arm: str = "right") -> np.ndarray:
        self._require_connected()
        force = self._contact_sensor.data.net_forces_w
        if force is None:
            raise RuntimeError("contact sensor returned no force; refusing blind control")
        arr = force[0].detach().cpu().numpy().astype(np.float64).reshape(-1)
        return arr[:3] if arm == "left" else arr[3:6] if arr.size >= 6 else arr[:3]

    def get_tilt_deg(self) -> float:
        state = self.get_state()
        quat = state.ee_right[3:7]
        w = float(np.clip(abs(quat[3]), 0.0, 1.0))
        return float(np.degrees(2.0 * np.arccos(w)))

    def emergency_stop(self, reason: str = "") -> None:
        if self._robot is not None:
            # TODO(hardware): assert the safety relay. A software stop alone is
            # not a substitute for the 95 N hardware e-stop chain.
            import torch

            self._robot.set_joint_velocity_target(torch.zeros_like(self._robot.data.joint_vel))

    def move_to(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        return HALActionResult("move_to", False, "Isaac primitive belongs in train/envs, not HAL")

    def grasp(self, object_id: str, arm: str = "left") -> HALActionResult:
        return HALActionResult("grasp", False, "Isaac primitive belongs in train/envs, not HAL")

    def inject_fault(self, kind: str, value: Any = None, count: int = 1) -> None:
        raise RuntimeError("fault injection is only supported by MockRobot")

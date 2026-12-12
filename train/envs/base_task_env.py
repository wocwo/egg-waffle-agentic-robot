"""Lightweight CPU task environment used for health checks and CI.

The remote GPU trainer can swap in the Isaac Lab / ManiSkill task behind this
interface. This class deliberately keeps a clean-reset assertion and refuses
to disable gravity, so a broken simulator configuration fails before training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hal import spec
from train.rewards.base_reward import BaseReward, RewardBreakdown, RewardConfig


@dataclass
class EnvReset:
    obs: np.ndarray
    info: dict[str, Any]


class BaseTaskEnv:
    skill_id: str = "base"
    stage_index: int = 2
    reward_config: RewardConfig = RewardConfig()
    max_steps: int = 300
    settle_steps: int = 20

    def __init__(
        self,
        *,
        seed: int = 0,
        disable_gravity: bool = False,
        reward: BaseReward | None = None,
        max_steps: int | None = None,
        domain_randomization: dict[str, Any] | None = None,
    ) -> None:
        if disable_gravity:
            raise ValueError("disable_gravity=True is forbidden: gravity must stay enabled")
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.reward = reward or BaseReward(self.reward_config)
        self.max_steps = int(max_steps or self.max_steps)
        self.dr = dict(domain_randomization or {})
        self.gravity_enabled = True
        self._step_count = 0
        self._t = 0.0
        self._q = np.zeros(spec.NUM_JOINTS, dtype=np.float64)
        self._dq = np.zeros(spec.NUM_JOINTS, dtype=np.float64)
        self._gripper = np.ones(2, dtype=np.float64)
        self._q[spec.LEFT_GRIPPER_INDEX] = 1.0
        self._q[spec.RIGHT_GRIPPER_INDEX] = 1.0
        self._ee_force = np.zeros(6, dtype=np.float64)
        self._tilt_deg = 0.0
        self._torso_yaw = 0.0
        self._stage_progress = 0.0
        self._stage_gate = False
        self._prev_obs = spec.zero_observation()
        self.clean_reset_force_n: float | None = None
        self.last_reward: RewardBreakdown | None = None
        self._done = False
        self._success = False

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None) -> EnvReset:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self._step_count = 0
        self._t = 0.0
        self._q[:] = 0.0
        self._dq[:] = 0.0
        self._gripper[:] = 1.0
        self._q[spec.LEFT_GRIPPER_INDEX] = 1.0
        self._q[spec.RIGHT_GRIPPER_INDEX] = 1.0
        self._ee_force[:] = 0.0
        self._tilt_deg = 0.0
        self._stage_progress = 0.0
        self._stage_gate = False
        self._success = False
        self._done = False
        # Clean Reset: settle under gravity, then assert the tool is unloaded.
        for _ in range(self.settle_steps):
            self._physics_step(np.zeros(spec.ACTION_DIM), settle=True)
        force = float(np.linalg.norm(self._ee_force[3:6]))
        self.clean_reset_force_n = force
        if not force < 1.0:
            raise RuntimeError(f"Clean Reset failed: |f_ee|={force:.3f} N >= 1.0 N")
        self._prev_obs = self.get_observation()
        self.reward.reset(self.info())
        return EnvReset(self._prev_obs.copy(), self.info())

    # ------------------------------------------------------------------
    def _physics_step(self, action: np.ndarray, *, settle: bool = False) -> None:
        a = spec.clip_action(action)
        self._q = np.clip(self._q + 0.015 * a, -1.4, 1.4)
        self._dq = 0.75 * self._dq + 0.25 * a
        self._gripper = np.clip((a[list(spec.GRIPPER_ACTION_INDICES)] + 1.0) / 2.0, 0.0, 1.0)
        self._q[spec.LEFT_GRIPPER_INDEX:spec.RIGHT_GRIPPER_INDEX + 1] = self._gripper
        self._torso_yaw = float(self._q[spec.TORSO_YAW_ACTION_INDEX])
        if not settle:
            self._t += 1.0 / 100.0
            self._stage_progress = min(1.0, self._stage_progress + 0.003 + 0.002 * np.linalg.norm(a[:14]))
        self._stage_gate = self._stage_progress >= 0.55
        self._success = self._stage_progress >= 0.999
        # A toy contact model: contact only when the right tool is driven down.
        if a[spec.RIGHT_ARM_SLICE.start + 6] < -0.4 and not settle:
            self._ee_force[3:6] = np.array([0.0, 0.0, 12.0 + 10.0 * abs(float(a[spec.RIGHT_ARM_SLICE.start + 6]))])
        else:
            self._ee_force *= 0.5
        self._tilt_deg = float(np.degrees(abs(self._q[spec.TORSO_PITCH_ACTION_INDEX]) * 0.05 + 0.5 * abs(float(a[10]))))
        self._ee_force[:3] *= 0.5

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("step() called after a terminal state; reset first")
        self._step_count += 1
        self._physics_step(action)
        info = self.info()
        breakdown = self.reward.compute(self._prev_obs, self.get_observation(), action, info)
        self.last_reward = breakdown
        terminated = bool(self._success or breakdown.early_stop)
        truncated = self._step_count >= self.max_steps
        self._done = bool(terminated or truncated)
        obs = self.get_observation()
        self._prev_obs = obs.copy()
        info["reward_breakdown"] = breakdown.to_dict()
        info["clean_reset_force_n"] = self.clean_reset_force_n
        return obs, float(breakdown.total), terminated, truncated, info

    # ------------------------------------------------------------------
    def get_observation(self) -> np.ndarray:
        stage = int(np.clip(self.stage_index, 1, 5))
        target_left = np.array([0.32, -0.28, 1.04]) - np.array([0.0, 0.0, 0.05 * self._stage_progress])
        target_right = np.array([0.55, 0.0, 1.02]) - np.array([0.0, 0.0, 0.05 * self._stage_progress])
        ee_left = np.array([0.32, -0.30, 1.02, 0.0, 0.0, 0.0, 1.0])
        ee_right = np.array([0.38, 0.28, 1.05, 0.0, 0.0, 0.0, 1.0])
        return spec.make_observation(
            joint_pos=self._q,
            joint_vel=self._dq,
            ee_pose_left=ee_left,
            ee_pose_right=ee_right,
            ee_force_left=self._ee_force[:3],
            ee_force_right=self._ee_force[3:6],
            torso_yaw=self._torso_yaw,
            target_rel_left=target_left - ee_left[:3],
            target_rel_right=target_right - ee_right[:3],
            stage=stage,
            gripper_state=self._gripper,
        )

    def _dr_value(self, key: str, default: float) -> float:
        value = self.dr.get(key, default)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return float(self.rng.uniform(float(value[0]), float(value[1])))
        return float(value)

    def privileged_state(self) -> np.ndarray:
        """Critic-only physics: damping, friction, mass, radial force, internal force."""
        base = np.array(
            [
                self._tilt_deg / 45.0,
                float(np.linalg.norm(self._ee_force[3:6])) / 100.0,
                self._dr_value("cup_mass_kg", 0.12),
                self._dr_value("friction_static", 0.7),
                self._dr_value("joint_damping", 0.3),
                self._dr_value("radial_waste_force_n", 0.0),
                self._dr_value("dual_arm_internal_force_n", 0.0),
            ],
            dtype=np.float32,
        )
        pad = np.zeros(spec.CRITIC_PRIVILEGED_DIM, dtype=np.float32)
        pad[: min(base.size, pad.size)] = base[: pad.size]
        return pad

    def info(self) -> dict[str, Any]:
        force = float(np.linalg.norm(self._ee_force[3:6]))
        return {
            "skill_id": self.skill_id,
            "stage_index": self.stage_index,
            "stage_progress": float(self._stage_progress),
            "goal_distance": float(max(0.0, 1.0 - self._stage_progress)),
            "stage_gate_passed": bool(self._stage_gate),
            "milestone": bool(self._stage_gate and self._step_count > 0),
            "success": bool(self._success),
            "f_ee_n": force,
            "tilt_deg": float(self._tilt_deg),
            "dual_arm_internal_force_n": float(self.dr.get("dual_arm_internal_force_n", 0.0)),
            "iron_displacement_m": float(self.dr.get("iron_displacement_m", 0.0)),
            "radial_waste_force_n": float(self.dr.get("radial_waste_force_n", 0.0)),
            "joint_positions": self._q.copy(),
            "privileged": self.privileged_state(),
            "clean_reset_force_n": self.clean_reset_force_n,
            "gravity_enabled": True,
        }

    def render_views(self, size: int = 64) -> dict[str, np.ndarray]:
        """Synthetic head/wrist views for the V2 recording hook (no RTX needed)."""
        img = np.zeros((size, size, 3), dtype=np.uint8)
        x = int(np.clip(self._stage_progress, 0.0, 1.0) * (size - 1))
        img[:, :, 0] = np.linspace(20, 90, size, dtype=np.uint8)[None, :]
        img[:, :, 1] = 30
        img[:, max(0, x - 2) : x + 3, :] = 240
        return {"head": img.copy(), "left_wrist": np.rot90(img).copy(), "right_wrist": img.copy()}

    def close(self) -> None:
        self._done = True

"""Deterministic skill primitives and the policy->SafetyReflex actuator path."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hal import spec
from hal.base_robot import BaseRobot, HALActionResult
from runtime.policy_runner import PolicyRunner
from runtime.safety_reflex import SafetyDecision, SafetyReflex
from runtime.types import SafetyMode


@dataclass
class SkillExecution:
    skill_id: str
    success: bool
    actions: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""
    safety: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "success": bool(self.success),
            "actions": list(self.actions),
            "message": self.message,
            "safety": list(self.safety),
            "duration_s": round(float(self.duration_s), 4),
        }


class PrimitiveExecutor:
    """Runs scripted or learned skills through one safety gate.

    Every actuator call passes through ``SafetyReflex.process`` first. The
    executor is the only place stage code is allowed to touch the robot.
    """

    def __init__(
        self,
        robot: BaseRobot,
        *,
        safety: SafetyReflex | None = None,
        policy_runner: PolicyRunner | None = None,
    ) -> None:
        self.robot = robot
        self.safety = safety or SafetyReflex(SafetyMode.FREE_MOVE)
        self.policy_runner = policy_runner
        self.history = spec.zero_history()
        self.last_safety: SafetyDecision | None = None

    def reset_history(self) -> None:
        self.history = spec.zero_history()

    def _guard(self, mode: SafetyMode) -> SafetyDecision:
        self.safety.set_mode(mode)
        decision = self.safety.process(
            self.robot.get_contact_force("right"),
            tilt_deg=self.robot.get_tilt_deg(),
        )
        self.last_safety = decision
        if decision.emergency_stop:
            self.robot.emergency_stop(decision.status)
        return decision

    def _record(
        self,
        skill: SkillExecution,
        result: HALActionResult,
        decision: SafetyDecision,
    ) -> None:
        skill.actions.append(
            {
                "name": result.name,
                "success": bool(result.success),
                "message": result.message,
                "data": dict(result.data),
            }
        )
        skill.safety.append(decision.to_dict())
        if not result.success:
            skill.success = False
            skill.message = result.message

    def _call(
        self,
        skill: SkillExecution,
        mode: SafetyMode,
        result: HALActionResult,
    ) -> HALActionResult:
        decision = self._guard(mode)
        self._record(skill, result, decision)
        if decision.emergency_stop:
            skill.success = False
            skill.message = decision.message
        return result

    # ------------------------------------------------------------------
    # Scripted skills
    # ------------------------------------------------------------------
    def execute_skill(self, skill_id: str, *, mode: SafetyMode | None = None) -> SkillExecution:
        if skill_id not in spec.SKILL_IDS:
            raise ValueError(f"unknown skill {skill_id!r}")
        started = time.monotonic()
        skill = SkillExecution(skill_id=skill_id, success=True)
        if skill_id == "S1-1:grasp_carry_cup":
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.32, -0.28, 1.04], "left"))
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.grasp("cup", "left"))
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.48, -0.08, 1.10], "left"))
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.55, 0.0, 1.10], "left"))
        elif skill_id == "S1-2:pour_and_return":
            self._call(skill, SafetyMode.CONTROLLED_CONTACT, self.robot.pour())
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.30, 0.0, 1.18], "left"))
        elif skill_id == "S1-3:bimanual_flip":
            self._call(skill, SafetyMode.CONTROLLED_CONTACT, self.robot.flip())
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.30, 0.0, 1.18], "left"))
        elif skill_id == "S1-4:demold_waffle":
            self._call(skill, SafetyMode.CONTROLLED_CONTACT, self.robot.demold())
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.42, 0.10, 1.08], "right"))
        elif skill_id == "S1-5:bimanual_box_pack":
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.36, 0.30, 1.12], "right"))
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.place([0.36, 0.30, 1.03], "right"))
            self._call(skill, SafetyMode.FREE_MOVE, self.robot.move_to([0.62, 0.0, 1.00], "right"))
        if self.last_safety is not None and self.last_safety.emergency_stop:
            skill.success = False
        if skill.success and any(not a["success"] for a in skill.actions):
            skill.success = False
            if not skill.message:
                skill.message = "action_failed"
        skill.duration_s = time.monotonic() - started
        return skill

    def move_to_safe_corridor(self, height_m: float = 0.16) -> HALActionResult:
        height = float(np.clip(height_m, spec.Z_CLEARANCE_RANGE[0], spec.Z_CLEARANCE_RANGE[1]))
        return self.robot.move_to([0.26, 0.0, 0.92 + height], "right")

    def dispose_waste(self) -> HALActionResult:
        return self.robot.dispose_waste()

    def home(self) -> HALActionResult:
        return self.robot.home()

    # ------------------------------------------------------------------
    # Learned policy path
    # ------------------------------------------------------------------
    def act_with_policy(self, stage: int, *, mode: SafetyMode = SafetyMode.FREE_MOVE) -> np.ndarray:
        """One deployment control tick using the ONNX policy + safety shell."""
        if self.policy_runner is None:
            raise RuntimeError("no ONNX policy runner configured")
        obs = self.robot.get_observation(stage=stage)
        action = self.policy_runner.run(obs, self.history)
        decision = self._guard(mode)
        if decision.emergency_stop:
            return np.zeros(spec.ACTION_DIM, dtype=np.float32)
        if decision.status == "BLOCKED_BY_CONTACT":
            # Replace the learned action with the verified compliant direction.
            compliant = np.zeros(spec.ACTION_DIM, dtype=np.float32)
            start = spec.RIGHT_ARM_SLICE.start
            compliant[start:start + 3] = np.asarray(decision.motion_vector, dtype=np.float32)
            action = spec.clip_action(compliant)
        step = self.robot.command_action(action)
        state = self.robot.get_state()
        force = np.concatenate([self.robot.get_contact_force("left"), self.robot.get_contact_force("right")])
        self.history = spec.append_history(
            self.history,
            spec.make_history_step(state.q, state.dq, action, force),
        )
        return action

    def run_policy_episode(
        self,
        stage: int,
        *,
        max_steps: int = 40,
        mode: SafetyMode = SafetyMode.FREE_MOVE,
    ) -> dict[str, Any]:
        actions: list[list[float]] = []
        for _ in range(int(max_steps)):
            action = self.act_with_policy(stage, mode=mode)
            actions.append([float(v) for v in action])
            if self.last_safety is not None and self.last_safety.emergency_stop:
                break
        return {
            "skill_id": self.policy_runner.policy_id if self.policy_runner else "unknown",
            "steps": len(actions),
            "actions": actions,
            "safety": self.last_safety.to_dict() if self.last_safety else None,
        }

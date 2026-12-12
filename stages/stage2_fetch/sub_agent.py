"""Stage 2 — fetch cup, carry to station. Skill: S1-1 grasp_carry_cup."""

from __future__ import annotations

import time

from hal import spec
from runtime.types import ExecutionReport, Stage, StageResult, WorldState
from stages.base import StageSubAgent


class Stage2FetchAgent(StageSubAgent):
    stage = Stage.STAGE2_FETCH
    skill_ids = ("S1-1:grasp_carry_cup",)
    prompt_file = "prompt.yaml"

    def run(self, world: WorldState, *, visual_qc: bool = False) -> StageResult:
        started = time.monotonic()
        order_id = world.order_id or "unknown"
        learned = self._run_learned(2)
        if self.use_learned_policy:
            skill = self._learned_skill_execution("S1-1:grasp_carry_cup", learned["S1-1:grasp_carry_cup"])
            cup_held = bool(skill.success)
        else:
            skill = self.executor.execute_skill("S1-1:grasp_carry_cup")
            cup_held = "cup" in self.robot.get_state().held_items.values()
        state = self.robot.get_state()
        contact = self._contact()
        acceptance = {
            "cup_held": bool(cup_held),
            "left_gripper_closed": bool(state.gripper_opening[0] < 0.2),
            "force_ok": bool(contact.force_n <= spec.CONTROLLED_CONTACT_N),
            "tilt_ok": bool(state.estop is False and self.robot.get_tilt_deg() <= spec.MAX_TILT_DEG),
            "skill_ok": bool(skill.success),
        }
        success = all(acceptance.values()) and not state.estop
        reason = ""
        if not success:
            if state.estop:
                reason = "hard_fault_or_estop"
            elif not skill.success:
                reason = skill.message or "fetch_skill_failed"
            elif not cup_held:
                reason = "cup_not_held"
            elif not acceptance["tilt_ok"]:
                reason = "tilt_limit_exceeded"
            else:
                reason = "acceptance_gate_failed"
        report = ExecutionReport(
            order_id=order_id,
            stage=int(self.stage),
            success=success,
            reason=reason,
            quality_flags=["empty_grasp"] if "empty_grasp" in (skill.message or "") else [],
            contact=contact,
            actions=self._collect_actions([skill.to_dict()]),
            duration_s=time.monotonic() - started,
            policy_id=self.policy_runner.policy_id if self.policy_runner else "scripted:S1-1",
            metrics={"acceptance": acceptance},
        )
        diagnosis = self._maybe_diagnose(report, world, visual_qc=visual_qc)
        data = {
            "skill": skill.to_dict(),
            "learned": learned,
            "acceptance": acceptance,
            "vlm": diagnosis,
            "held_items": dict(state.held_items),
        }
        if self.memory is not None:
            self.memory.record_execution(report, outcome="success" if success else "failure")
        return self._finalize(report, data=data)

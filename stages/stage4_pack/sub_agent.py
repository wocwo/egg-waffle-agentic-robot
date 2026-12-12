"""Stage 4 — bimanual box pack. Skill: S1-5 bimanual_box_pack."""

from __future__ import annotations

import time

from hal import spec
from runtime.types import ExecutionReport, Stage, StageResult, WorldState
from stages.base import StageSubAgent


class Stage4PackAgent(StageSubAgent):
    stage = Stage.STAGE4_PACK
    skill_ids = ("S1-5:bimanual_box_pack",)
    prompt_file = "prompt.yaml"

    def run(self, world: WorldState, *, visual_qc: bool = False) -> StageResult:
        started = time.monotonic()
        order_id = world.order_id or "unknown"
        self.robot.set_stage(4)
        skill = self.executor.execute_skill("S1-5:bimanual_box_pack")
        quality = self.robot.query_quality()
        learned = self._run_learned(4)
        state = self.robot.get_state()
        contact = self._contact()
        quality_flags = ["product_dropped"] if "product_dropped" in (skill.message or "") else []
        if quality in {"damaged", "deformed", "foreign_object"}:
            quality_flags.append(str(quality))
        packed = "packed_box" in state.held_items.values()
        acceptance = {
            "box_packed": bool(packed),
            "quality_ok": not bool(quality_flags),
            "force_ok": bool(contact.force_n <= spec.CONTROLLED_CONTACT_N),
            "tilt_ok": bool(state.estop is False and self.robot.get_tilt_deg() <= spec.MAX_TILT_DEG),
            "skill_ok": bool(skill.success),
        }
        success = all(acceptance.values()) and not state.estop
        reason = ""
        if not success:
            if state.estop:
                reason = "hard_fault_or_estop"
            elif quality_flags:
                reason = "product_dropped"
            elif not skill.success:
                reason = skill.message or "pack_skill_failed"
            else:
                reason = "pack_acceptance_failed"
        report = ExecutionReport(
            order_id=order_id,
            stage=int(self.stage),
            success=success,
            reason=reason,
            quality_flags=quality_flags,
            contact=contact,
            actions=self._collect_actions([skill.to_dict()]),
            duration_s=time.monotonic() - started,
            policy_id=self.policy_runner.policy_id if self.policy_runner else "scripted:S1-5",
            metrics={"acceptance": acceptance},
        )
        diagnosis = self._maybe_diagnose(report, world, visual_qc=visual_qc or bool(quality_flags))
        data = {
            "skill": skill.to_dict(),
            "learned": learned,
            "acceptance": acceptance,
            "quality": quality,
            "vlm": diagnosis,
            "held_items": dict(state.held_items),
        }
        if self.memory is not None:
            self.memory.record_execution(report, outcome="success" if success else "failure")
        return self._finalize(report, data=data)

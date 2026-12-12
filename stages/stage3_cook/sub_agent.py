"""Stage 3 — pour, bimanual flip, demold, quality gate.

Skills: S1-2 pour_and_return, S1-3 bimanual_flip, S1-4 demold_waffle.
"""

from __future__ import annotations

import time

from hal import spec
from runtime.types import ExecutionReport, Stage, StageResult, WorldState
from stages.base import StageSubAgent

BAD_QUALITY = {"undercooked", "burnt", "damaged", "deformed", "foreign_object"}


class Stage3CookAgent(StageSubAgent):
    stage = Stage.STAGE3_COOK
    skill_ids = ("S1-2:pour_and_return", "S1-3:bimanual_flip", "S1-4:demold_waffle")
    prompt_file = "prompt.yaml"

    def run(self, world: WorldState, *, visual_qc: bool = False) -> StageResult:
        started = time.monotonic()
        order_id = world.order_id or "unknown"
        self.robot.set_stage(3)
        skills = [self.executor.execute_skill(skill_id) for skill_id in self.skill_ids]
        quality = self.robot.query_quality()
        learned = self._run_learned(3)
        state = self.robot.get_state()
        contact = self._contact()
        quality_flags = [str(quality)] if quality in BAD_QUALITY else []
        acceptance = {
            "poured": bool(skills[0].success),
            "flipped": bool(skills[1].success),
            "demolded": bool(skills[2].success),
            "quality_ok": not bool(quality_flags),
            "force_ok": bool(contact.force_n <= spec.CONTROLLED_CONTACT_N),
            "tilt_ok": bool(state.estop is False and self.robot.get_tilt_deg() <= spec.MAX_TILT_DEG),
        }
        success = all(acceptance.values()) and not state.estop
        reason = ""
        if not success:
            if state.estop:
                reason = "hard_fault_or_estop"
            elif quality_flags:
                reason = f"quality_reject:{quality_flags[0]}"
            elif not acceptance["tilt_ok"]:
                reason = "tilt_limit_exceeded"
            elif not acceptance["force_ok"]:
                reason = "force_limit_exceeded"
            else:
                failed = next((s for s in skills if not s.success), None)
                reason = (failed.message if failed else "") or "cook_skill_failed"
        report = ExecutionReport(
            order_id=order_id,
            stage=int(self.stage),
            success=success,
            reason=reason,
            quality_flags=quality_flags,
            contact=contact,
            actions=self._collect_actions([s.to_dict() for s in skills]),
            duration_s=time.monotonic() - started,
            policy_id=self.policy_runner.policy_id if self.policy_runner else "scripted:S1-2,S1-3,S1-4",
            metrics={"acceptance": acceptance, "quality": quality},
        )
        diagnosis = self._maybe_diagnose(report, world, visual_qc=visual_qc or bool(quality_flags))
        data = {
            "skills": [s.to_dict() for s in skills],
            "learned": learned,
            "quality": quality,
            "acceptance": acceptance,
            "vlm": diagnosis,
        }
        if self.memory is not None:
            self.memory.record_execution(report, outcome="success" if success else "failure")
        return self._finalize(report, data=data)

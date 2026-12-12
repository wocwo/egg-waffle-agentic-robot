"""Stage 3 — pour, bimanual flip, demold, quality gate.

Skills: S1-2 pour_and_return, S1-3 bimanual_flip, S1-4 demold_waffle.
"""

from __future__ import annotations

import time

from hal import spec
from runtime.station_services import StationServiceError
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
        learned = self._run_learned(3)
        if self.use_learned_policy:
            skills = [self._learned_skill_execution(skill_id, learned[skill_id]) for skill_id in self.skill_ids]
        else:
            skills = [self.executor.execute_skill(skill_id) for skill_id in self.skill_ids]
        if self.quality_oracle is None:
            raise StationServiceError("Stage 3 requires a QualityOracle; refusing image-less fake QC")
        quality = self.quality_oracle.inspect(
            order_id=order_id,
            stage=int(self.stage),
            robot=self.robot,
            world=world,
        )
        state = self.robot.get_state()
        contact = self._contact()
        quality_flags = [str(v) for v in quality.flags if str(v) in BAD_QUALITY]
        acceptance = {
            "poured": bool(skills[0].success),
            "flipped": bool(skills[1].success),
            "demolded": bool(skills[2].success),
            "quality_ok": bool(quality.passed and not quality_flags),
            "completeness_ok": bool(quality.completeness >= 0.95),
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
            metrics={"acceptance": acceptance, "quality": quality.__dict__},
        )
        diagnosis = self._maybe_diagnose(report, world, visual_qc=visual_qc or bool(quality_flags))
        data = {
            "skills": [s.to_dict() for s in skills],
            "learned": learned,
            "quality": quality.__dict__,
            "acceptance": acceptance,
            "vlm": diagnosis,
        }
        if self.memory is not None:
            self.memory.record_execution(report, outcome="success" if success else "failure")
        return self._finalize(report, data=data)

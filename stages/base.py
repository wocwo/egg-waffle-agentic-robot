"""Base class for scoped stage sub-agents.

Each stage owns exactly one ONNX policy bundle, one acceptance gate, one scoped
prompt and a local tool subset. Stage agents never call one another; only the
supervisor routes stages and performs rollback.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from hal import spec
from hal.base_robot import BaseRobot
from runtime.primitives import PrimitiveExecutor, SkillExecution
from runtime.recovery_memory import RecoveryMemory
from runtime.station_services import QualityOracle
from runtime.types import ContactDiag, ExecutionReport, SafetyMode, Stage, StageResult, WorldState
from runtime.vlm_client import VLMDecision, VLMClient


class StageSubAgent(ABC):
    stage: Stage
    skill_ids: tuple[str, ...]
    prompt_file: str

    def __init__(
        self,
        robot: BaseRobot,
        *,
        executor: PrimitiveExecutor | None = None,
        vlm_client: VLMClient | None = None,
        memory: RecoveryMemory | None = None,
        quality_oracle: QualityOracle | None = None,
        image_provider: Any = None,
        use_learned_policy: bool = False,
        policy_runner: Any = None,
        policy_runners: dict[str, Any] | None = None,
    ) -> None:
        self.robot = robot
        self.executor = executor or PrimitiveExecutor(robot)
        self.vlm_client = vlm_client
        self.memory = memory
        self.quality_oracle = quality_oracle
        self.image_provider = image_provider
        self.use_learned_policy = bool(use_learned_policy)
        self.policy_runner = policy_runner or self.executor.policy_runner
        # Stage 3 owns three skill policies; mapping by skill id avoids the
        # common bug of running the wrong ONNX bundle for the wrong stage.
        self.policy_runners: dict[str, Any] = dict(policy_runners or {})
        if self.policy_runner is not None and hasattr(self.policy_runner, "policy_id"):
            self.policy_runners.setdefault(str(self.policy_runner.policy_id), self.policy_runner)
        self.prompt = self._load_prompt()

    def _load_prompt(self) -> dict[str, Any]:
        path = Path(__file__).resolve().parent / self.prompt_file
        if not path.exists():
            return {"stage": int(self.stage), "allowed_tools": []}
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    @property
    def allowed_tools(self) -> set[str]:
        return set(self.prompt.get("allowed_tools", []))

    def _contact(self) -> ContactDiag:
        force = self.robot.get_contact_force("right")
        return ContactDiag(
            force_n=float((force**2).sum() ** 0.5),
            force_vec=tuple(float(v) for v in force),
            tilt_deg=float(self.robot.get_tilt_deg()),
            is_contact=float((force**2).sum() ** 0.5) > spec.CONTACT_CLEAR_N,
            mode=SafetyMode.CONTROLLED_CONTACT if int(self.stage) in (3,) else SafetyMode.FREE_MOVE,
            status="OK",
            recoverable=True,
        )

    def _collect_actions(self, skill_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        for result in skill_results:
            actions.extend(result.get("actions", []))
        return actions

    def _maybe_diagnose(
        self,
        report: ExecutionReport,
        world: WorldState,
        *,
        visual_qc: bool = False,
    ) -> dict[str, Any] | None:
        if self.vlm_client is None:
            return None
        if not (report.needs_vlm or visual_qc):
            return None
        trace = self.memory.tail(12) if self.memory is not None else []
        report.vlm_invoked = True
        images = self.image_provider(world) if self.image_provider is not None else None
        decision: VLMDecision = self.vlm_client.diagnose(
            report,
            images=images,
            paeb_trace=trace,
            allowed_tools=(self.allowed_tools | {"move_to_safe_corridor", "reobserve"}),
        )
        if self.memory is not None:
            self.memory.append(
                "vlm_decision",
                order_id=report.order_id,
                stage=int(self.stage),
                data=decision.to_dict(),
                outcome=decision.source,
                recovered=not decision.degraded,
            )
        return decision.to_dict()

    def _run_learned(self, stage: int) -> dict[str, Any] | None:
        if not self.use_learned_policy:
            return None
        outputs: dict[str, Any] = {}
        for skill_id in self.skill_ids:
            runner = self.policy_runners.get(skill_id)
            if runner is None and len(self.skill_ids) == 1:
                runner = self.policy_runner
            if runner is None:
                continue
            self.executor.policy_runner = runner
            outputs[skill_id] = self.executor.run_policy_episode(stage, max_steps=30)
        if len(outputs) != len(self.skill_ids):
            raise RuntimeError(
                f"stage {int(self.stage)} requires ONNX policies for {self.skill_ids}; "
                f"missing {[s for s in self.skill_ids if s not in outputs]}"
            )
        return outputs

    def _learned_skill_execution(self, skill_id: str, result: dict[str, Any] | None) -> SkillExecution:
        if result is None:
            raise RuntimeError(f"no learned policy result for {skill_id}")
        safety = result.get("safety") or {}
        success = bool(int(result.get("steps", 0)) > 0 and not safety.get("emergency_stop", False))
        return SkillExecution(
            skill_id=skill_id,
            success=success,
            actions=[{"name": "onnx_policy_step", "success": True, "message": "", "data": {"steps": result.get("steps", 0)}}],
            message="" if success else "onnx_policy_failed",
            safety=[safety] if safety else [],
        )

    @abstractmethod
    def run(self, world: WorldState, *, visual_qc: bool = False) -> StageResult:
        """Execute this stage against an immutable-ish world snapshot."""

    def _finalize(
        self,
        report: ExecutionReport,
        *,
        data: dict[str, Any],
        retryable: bool = True,
    ) -> StageResult:
        return StageResult(stage=self.stage, report=report, data=data, retryable=retryable)

    def timed_report(self, order_id: str, *, policy_id: str | None = None) -> tuple[ExecutionReport, float]:
        return (
            ExecutionReport(
                order_id=order_id,
                stage=int(self.stage),
                success=False,
                contact=self._contact(),
                policy_id=policy_id or (self.policy_runner.policy_id if self.policy_runner else "scripted"),
            ),
            time.monotonic(),
        )

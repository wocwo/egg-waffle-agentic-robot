"""Global supervisor: one WorldState, deterministic Stage 1/5, scoped Stage 2-4.

Hard rules enforced here:
* stage agents are sequential and never message each other;
* quality failure in Stage 3/4 force-disposes waste and rolls back to Stage 2;
* two consecutive failures pause the whole station and raise a human alert;
* Stage 1 and Stage 5 use zero LLM calls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from hal import spec
from hal.base_robot import BaseRobot
from runtime.order_service import OrderRequest, OrderService, QueuedOrder, SubmitResult
from runtime.primitives import PrimitiveExecutor
from runtime.recovery_memory import RecoveryMemory
from runtime.safety_reflex import SafetyReflex
from runtime.station_services import (
    MockQualityOracle,
    MockStationServices,
    QualityOracle,
    StationServiceError,
    StationServices,
)
from runtime.types import (
    ContactDiag,
    ExecutionReport,
    OrderStatus,
    SafetyMode,
    Stage,
    StageResult,
    WorldState,
)
from runtime.vlm_client import VLMClient
from stages.base import StageSubAgent
from stages.stage2_fetch.sub_agent import Stage2FetchAgent
from stages.stage3_cook.sub_agent import Stage3CookAgent
from stages.stage4_pack.sub_agent import Stage4PackAgent


@dataclass
class OrderRunResult:
    order_id: str
    order_number: str
    success: bool
    status: OrderStatus
    stages_visited: list[int] = field(default_factory=list)
    retries: int = 0
    rollbacks: int = 0
    paused: bool = False
    error: str = ""
    dispatch_latency_s: float = 0.0
    trace_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "order_number": self.order_number,
            "success": bool(self.success),
            "status": self.status.value,
            "stages_visited": list(self.stages_visited),
            "retries": int(self.retries),
            "rollbacks": int(self.rollbacks),
            "paused": bool(self.paused),
            "error": self.error,
            "dispatch_latency_s": round(float(self.dispatch_latency_s), 4),
            "trace_path": self.trace_path,
        }


class Supervisor:
    def __init__(
        self,
        robot: BaseRobot,
        *,
        order_service: OrderService | None = None,
        memory: RecoveryMemory | None = None,
        vlm_client: VLMClient | None = None,
        safety_reflex: SafetyReflex | None = None,
        station_services: StationServices | None = None,
        quality_oracle: QualityOracle | None = None,
        executor: PrimitiveExecutor | None = None,
        stages: dict[int, StageSubAgent] | None = None,
        clock: Callable[[], float] | None = None,
        auto_pickup: bool = True,
    ) -> None:
        if station_services is None or quality_oracle is None:
            raise StationServiceError(
                "Supervisor requires explicit station_services and quality_oracle; "
                "mock services must be injected deliberately, never inferred silently"
            )
        self.robot = robot
        self.orders = order_service if order_service is not None else OrderService()
        self.memory = memory if memory is not None else RecoveryMemory("artifacts/paeb_trace.jsonl")
        self.safety = safety_reflex if safety_reflex is not None else SafetyReflex(SafetyMode.FREE_MOVE)
        self.station_services = station_services
        self.quality_oracle = quality_oracle
        self.clock = clock or time.monotonic
        self.auto_pickup = bool(auto_pickup)
        # Rule mode by default: never make a network call in local CI.
        self.vlm = vlm_client if vlm_client is not None else VLMClient(config={}, brain_mode="rule")
        self.world = WorldState()
        self._provided_stages = stages
        # One shared executor + SafetyReflex + history across stages. Stage
        # agents remain logically isolated; they do not communicate.
        self.executor = executor or PrimitiveExecutor(robot, safety=self.safety)
        self.safety = self.executor.safety
        self.stage2: StageSubAgent = (stages or {}).get(2) or Stage2FetchAgent(
            robot, executor=self.executor, vlm_client=self.vlm, memory=self.memory
        )
        self.stage3: StageSubAgent = (stages or {}).get(3) or Stage3CookAgent(
            robot,
            executor=self.executor,
            vlm_client=self.vlm,
            memory=self.memory,
            quality_oracle=quality_oracle,
        )
        self.stage4: StageSubAgent = (stages or {}).get(4) or Stage4PackAgent(
            robot,
            executor=self.executor,
            vlm_client=self.vlm,
            memory=self.memory,
            quality_oracle=quality_oracle,
        )
        self.active_order: QueuedOrder | None = None
        self.waiting_pickup: dict[str, dict[str, Any]] = {}
        self.last_result: OrderRunResult | None = None
        self.human_alert: dict[str, Any] | None = None
        self.failed_orders: list[str] = []
        self.completed_orders: list[str] = []
        self.dispatch_sla_violations = 0
        self._order_counter = 0

    @property
    def now(self) -> float:
        return float(self.clock())

    @classmethod
    def for_mock(cls, robot: BaseRobot, **kwargs: Any) -> "Supervisor":
        kwargs.setdefault("station_services", MockStationServices())
        kwargs.setdefault("quality_oracle", MockQualityOracle())
        return cls(robot, **kwargs)

    @classmethod
    def for_isaac(
        cls,
        robot: BaseRobot,
        *,
        station_services: StationServices,
        quality_oracle: QualityOracle,
        policy_root: str,
        policy_runners: dict[str, Any] | None = None,
        image_provider: Any = None,
        vlm_client: VLMClient | None = None,
        **kwargs: Any,
    ) -> "Supervisor":
        """Build learned-policy stage agents for real G1-D execution."""
        from pathlib import Path

        from runtime.policy_runner import PolicyRunner
        from stages.stage2_fetch.sub_agent import Stage2FetchAgent
        from stages.stage3_cook.sub_agent import Stage3CookAgent
        from stages.stage4_pack.sub_agent import Stage4PackAgent

        runners = dict(policy_runners or {})
        if not runners:
            root = Path(policy_root)
            for skill_id in spec.SKILL_IDS:
                model = root / skill_id.split(":")[0] / "policy.onnx"
                if not model.exists():
                    raise FileNotFoundError(f"missing trained ONNX for {skill_id}: {model}")
                runners[skill_id] = PolicyRunner(model)
        safety = kwargs.pop("safety_reflex", None)
        executor = PrimitiveExecutor(robot, safety=safety)
        if safety is None:
            safety = executor.safety
        kwargs["safety_reflex"] = safety
        kwargs["executor"] = executor
        stage2 = Stage2FetchAgent(
            robot,
            executor=executor,
            use_learned_policy=True,
            policy_runners={skill: runners[skill] for skill in ("S1-1:grasp_carry_cup",)},
            vlm_client=vlm_client,
            memory=kwargs.get("memory"),
        )
        stage3 = Stage3CookAgent(
            robot,
            executor=executor,
            use_learned_policy=True,
            policy_runners={
                skill: runners[skill]
                for skill in ("S1-2:pour_and_return", "S1-3:bimanual_flip", "S1-4:demold_waffle")
            },
            quality_oracle=quality_oracle,
            image_provider=image_provider,
            vlm_client=vlm_client,
            memory=kwargs.get("memory"),
        )
        stage4 = Stage4PackAgent(
            robot,
            executor=executor,
            use_learned_policy=True,
            policy_runners={"S1-5:bimanual_box_pack": runners["S1-5:bimanual_box_pack"]},
            quality_oracle=quality_oracle,
            image_provider=image_provider,
            vlm_client=vlm_client,
            memory=kwargs.get("memory"),
        )
        kwargs["stages"] = {2: stage2, 3: stage3, 4: stage4}
        return cls(robot, station_services=station_services, quality_oracle=quality_oracle, **kwargs)

    @property
    def paused(self) -> bool:
        return bool(self.world.paused)

    # ------------------------------------------------------------------
    # Intake
    # ------------------------------------------------------------------
    def submit_order(
        self,
        request: OrderRequest | dict[str, Any],
        *,
        now: float | None = None,
    ) -> SubmitResult:
        if self.paused:
            return SubmitResult(False, getattr(request, "order_id", ""), "supervisor_paused")
        now = self.now if now is None else float(now)
        if not isinstance(request, OrderRequest):
            request = OrderRequest.from_dict(request)
        result = self.orders.submit(request, now=now)
        if result.accepted:
            self.world.update(
                order_id=request.order_id,
                order_number=request.order_number,
                status=OrderStatus.QUEUED,
                stage=Stage.STAGE1_INTAKE,
                quality_flags=[],
            )
            self.memory.append(
                "order_received",
                order_id=request.order_id,
                data=request.to_dict(),
                outcome="accepted",
                recovered=True,
            )
        return result

    def process_order(
        self,
        request: OrderRequest | dict[str, Any],
        *,
        now: float | None = None,
        auto_pickup: bool | None = None,
    ) -> OrderRunResult | None:
        now = self.now if now is None else float(now)
        submitted = self.submit_order(request, now=now)
        if not submitted.accepted:
            return None
        return self.process_next(now=now, auto_pickup=auto_pickup)

    # ------------------------------------------------------------------
    # Main order execution
    # ------------------------------------------------------------------
    def process_next(
        self,
        *,
        now: float | None = None,
        auto_pickup: bool | None = None,
    ) -> OrderRunResult | None:
        if self.paused:
            return None
        now = self.now if now is None else float(now)
        queued = self.orders.next(now=now)
        if queued is None:
            return None
        self.active_order = queued
        latency = max(0.0, now - queued.accepted_at)
        if latency > spec.ORDER_DISPATCH_SLA_S:
            self.dispatch_sla_violations += 1
            self.world.add_alert(
                "dispatch_sla_missed",
                f"order issued in {latency:.2f}s > {spec.ORDER_DISPATCH_SLA_S:.1f}s",
                severity="warning",
            )
            self.memory.append(
                "dispatch_sla_missed",
                order_id=queued.request.order_id,
                data={"latency_s": latency},
                outcome="warning",
                recovered=True,
            )
        self.world.update(
            order_id=queued.request.order_id,
            status=OrderStatus.IN_PROGRESS,
            customer_present=bool(auto_pickup if auto_pickup is not None else self.auto_pickup),
        )
        return self._execute_order(
            queued,
            now=now,
            auto_pickup=self.auto_pickup if auto_pickup is None else bool(auto_pickup),
            dispatch_latency=latency,
        )

    def run_until_idle(self, *, max_orders: int = 10) -> list[OrderRunResult]:
        results: list[OrderRunResult] = []
        for _ in range(int(max_orders)):
            if self.paused or self.orders.pending == 0:
                break
            result = self.process_next()
            if result is None:
                break
            results.append(result)
        return results

    def _execute_order(
        self,
        queued: QueuedOrder,
        *,
        now: float,
        auto_pickup: bool,
        dispatch_latency: float,
    ) -> OrderRunResult:
        request = queued.request
        stages: list[int] = []
        retries = 0
        rollbacks = 0
        self.safety.reset(SafetyMode.FREE_MOVE)
        self.executor.reset_history()
        order_number = request.order_number or self._next_order_number()

        # Stage 1: deterministic, zero LLM.
        stages.append(1)
        stage1 = self._stage1_intake(request, order_number)
        if not stage1.success:
            return self._fail_order(request.order_id, order_number, stage1.report.reason, stages, retries, rollbacks, dispatch_latency)

        while True:
            # Stage 2
            stages.append(2)
            fetch = self._run_stage(self.stage2, order_number)
            if not fetch.success:
                retries += 1
                if not self._register_failure(request.order_id, fetch):
                    return self._pause_result(request, order_number, stages, retries, rollbacks, dispatch_latency)
                continue
            self.world.update(held_items=self._held_items())

            # Stage 3
            stages.append(3)
            cook = self._run_stage(self.stage3, order_number)
            if not cook.success:
                retries += 1
                rollbacks += 1
                self._prepare_rollback(request.order_id, cook)
                if not self._register_failure(request.order_id, cook):
                    return self._pause_result(request, order_number, stages, retries, rollbacks, dispatch_latency)
                continue

            # Stage 4
            stages.append(4)
            pack = self._run_stage(self.stage4, order_number)
            if not pack.success:
                retries += 1
                rollbacks += 1
                self._prepare_rollback(request.order_id, pack)
                if not self._register_failure(request.order_id, pack):
                    return self._pause_result(request, order_number, stages, retries, rollbacks, dispatch_latency)
                continue

            # Stage 5: deterministic, zero LLM.
            stages.append(5)
            self._stage5_serve(request, order_number, now=now, auto_pickup=auto_pickup)
            if auto_pickup:
                return self._complete_result(
                    request, order_number, stages, retries, rollbacks, dispatch_latency
                )
            result = OrderRunResult(
                order_id=request.order_id,
                order_number=order_number,
                success=False,
                status=OrderStatus.WAITING_PICKUP,
                stages_visited=stages,
                retries=retries,
                rollbacks=rollbacks,
                paused=False,
                error="waiting_for_customer_pickup",
                dispatch_latency_s=dispatch_latency,
                trace_path=str(self.memory.path),
            )
            self.active_order = None
            self.last_result = result
            return result

    def _run_stage(self, agent: StageSubAgent, order_number: str) -> StageResult:
        self.world.update(stage=agent.stage, status=OrderStatus.IN_PROGRESS, order_number=order_number)
        self.memory.append(
            "stage_start",
            order_id=self.world.order_id,
            stage=int(agent.stage),
            data={"skills": list(agent.skill_ids)},
            outcome="running",
            recovered=None,
        )
        # Do not swallow AttributeError/NotImplementedError/TypeError or any
        # other code-contract error. Business failures are returned as
        # ExecutionReport, not raised through this boundary.
        result = agent.run(self.world)
        self.world.update_sensors(
            contact=result.report.contact,
            sensors={
                "last_stage_success": result.success,
                "last_stage_reason": result.report.reason,
                "last_stage_policy": result.report.policy_id,
            },
            robot_pose={"held_items": self._held_items()},
        )
        self.world.update(quality_flags=list(result.report.quality_flags))
        self.memory.append(
            "stage_result",
            order_id=result.report.order_id,
            stage=int(result.report.stage),
            data={"report": result.report.to_dict(), "data": result.data},
            outcome="success" if result.success else "failure",
            recovered=result.success,
        )
        return result

    def _stage1_intake(self, request: OrderRequest, order_number: str) -> StageResult:
        """0-LLM deterministic intake: validate, assign number, bind order."""
        valid = bool(request.order_id) and bool(request.items)
        report = ExecutionReport(
            order_id=request.order_id,
            stage=1,
            success=valid,
            reason="" if valid else "invalid_order",
            contact=ContactDiag(mode=SafetyMode.FREE_MOVE, status="OK"),
            policy_id="deterministic:stage1",
            metrics={"order_number": order_number, "items": list(request.items)},
        )
        self.world.update(
            order_id=request.order_id,
            order_number=order_number,
            customer_present=True,
            status=OrderStatus.IN_PROGRESS,
            stage=Stage.STAGE1_INTAKE,
        )
        self.memory.append(
            "stage_1_intake",
            order_id=request.order_id,
            stage=1,
            data={"order_number": order_number, "items": list(request.items), "llm_calls": 0},
            outcome="success" if valid else "failure",
            recovered=valid,
        )
        return StageResult(Stage.STAGE1_INTAKE, report, data={"llm_calls": 0}, retryable=False)

    def _stage5_serve(
        self,
        request: OrderRequest,
        order_number: str,
        *,
        now: float,
        auto_pickup: bool,
    ) -> None:
        """0-LLM deterministic serving: announce, 60 s reminder, 5 s pickup reset."""
        self.station_services.call_customer(order_number)
        ready_at = now
        self.waiting_pickup[request.order_id] = {
            "request": request,
            "order_number": order_number,
            "ready_at": ready_at,
            "reminded": False,
        }
        self.world.update(
            stage=Stage.STAGE5_SERVE,
            status=OrderStatus.WAITING_PICKUP,
            customer_present=bool(auto_pickup),
        )
        self.memory.append(
            "stage_5_serve",
            order_id=request.order_id,
            stage=5,
            data={
                "order_number": order_number,
                "announced": True,
                "unclaimed_reminder_s": spec.UNCLAIMED_REMINDER_S,
                "pickup_reset_window_s": spec.PICKUP_RESET_WINDOW_S,
                "llm_calls": 0,
            },
            outcome="waiting_pickup",
            recovered=True,
        )
        if auto_pickup:
            self.customer_pickup(request.order_id, now=now, auto=True)

    def customer_pickup(self, order_id: str, *, now: float | None = None, auto: bool = False) -> bool:
        entry = self.waiting_pickup.get(order_id)
        if entry is None:
            return False
        now = self.now if now is None else float(now)
        latency = max(0.0, now - float(entry["ready_at"]))
        if latency > spec.PICKUP_RESET_WINDOW_S:
            self.world.add_alert(
                "late_pickup",
                f"customer picked up {latency:.2f}s after ready (> {spec.PICKUP_RESET_WINDOW_S:.0f}s)",
                severity="warning",
            )
            self.memory.append(
                "late_pickup",
                order_id=order_id,
                stage=5,
                data={"pickup_latency_s": latency},
                outcome="warning",
                recovered=True,
            )
        self.memory.append(
            "stage_5_pickup",
            order_id=order_id,
            stage=5,
            data={"pickup_latency_s": latency, "auto": bool(auto), "reset": True},
            outcome="completed",
            recovered=True,
        )
        self.waiting_pickup.pop(order_id, None)
        self._reset_after_order(order_id)
        return True

    def tick(self, *, now: float | None = None) -> None:
        """60 s reminder loop for unclaimed orders. Safe to call at 1 Hz."""
        now = self.now if now is None else float(now)
        for order_id, entry in list(self.waiting_pickup.items()):
            elapsed = now - float(entry["ready_at"])
            if elapsed >= spec.UNCLAIMED_REMINDER_S and not entry["reminded"]:
                entry["reminded"] = True
                self.station_services.call_customer(str(entry["order_number"]))
                self.world.add_alert(
                    "unclaimed_60s",
                    f"order {entry['order_number']} unclaimed for {elapsed:.0f}s; re-announced",
                    severity="warning",
                )
                self.memory.append(
                    "unclaimed_60s_reminder",
                    order_id=order_id,
                    stage=5,
                    data={"elapsed_s": elapsed},
                    outcome="reminded",
                    recovered=True,
                )

    # ------------------------------------------------------------------
    # Failure / rollback / circuit breaker
    # ------------------------------------------------------------------
    def _prepare_rollback(self, order_id: str, result: StageResult) -> None:
        quality = list(result.report.quality_flags)
        disposed = False
        if int(result.stage) in (3, 4) and result.report.is_quality_failure:
            disposal = self.station_services.dispose_waste(order_id)
            disposed = bool(disposal.success)
        self.memory.append(
            "rollback_to_stage2",
            order_id=order_id,
            stage=int(result.stage),
            data={
                "reason": result.report.reason,
                "quality_flags": quality,
                "dispose_waste": disposed,
            },
            outcome="retry",
            recovered=False,
        )
        self.world.update(stage=Stage.STAGE2_FETCH, quality_flags=quality)

    def _register_failure(self, order_id: str, result: StageResult) -> bool:
        count = int(self.world.consecutive_failures) + 1
        self.world.update(
            consecutive_failures=count,
            quality_flags=list(result.report.quality_flags),
        )
        self.memory.append(
            "stage_failure",
            order_id=order_id,
            stage=int(result.stage),
            data={"reason": result.report.reason, "consecutive_failures": count},
            outcome="failure",
            recovered=False,
        )
        if count >= spec.MAX_CONSECUTIVE_FAILURES:
            self._pause_and_alert(
                order_id,
                code="consecutive_failures_2",
                message=(
                    f"station paused after {count} consecutive failures; "
                    "human intervention required"
                ),
                stage=int(result.stage),
            )
            return False
        return True

    def _pause_and_alert(self, order_id: str, *, code: str, message: str, stage: int) -> None:
        alert = {
            "code": code,
            "message": message,
            "severity": "critical",
            "order_id": order_id,
            "stage": int(stage),
            "ts": time.time(),
        }
        self.human_alert = alert
        self.world.update(paused=True, status=OrderStatus.NEEDS_HUMAN)
        self.world.add_alert(code, message, severity="critical")
        self.memory.append("paused_for_human", order_id=order_id, stage=stage, data=alert, outcome="paused", recovered=False)
        self.memory.record_alert(code, message, order_id=order_id)
        self.active_order = None

    def resume(self) -> None:
        """Explicit human reset after a circuit-breaker stop."""
        self.human_alert = None
        self.world.update(
            paused=False,
            consecutive_failures=0,
            status=OrderStatus.RECEIVED,
            stage=Stage.STAGE1_INTAKE,
        )
        self.memory.append("human_resume", data={"reset": True}, outcome="resumed", recovered=True)

    # ------------------------------------------------------------------
    # Result builders
    # ------------------------------------------------------------------
    def _complete_result(
        self,
        request: OrderRequest,
        order_number: str,
        stages: list[int],
        retries: int,
        rollbacks: int,
        dispatch_latency: float,
    ) -> OrderRunResult:
        result = OrderRunResult(
            order_id=request.order_id,
            order_number=order_number,
            success=True,
            status=OrderStatus.COMPLETED,
            stages_visited=stages,
            retries=retries,
            rollbacks=rollbacks,
            paused=False,
            dispatch_latency_s=dispatch_latency,
            trace_path=str(self.memory.path),
        )
        self.completed_orders.append(request.order_id)
        self.last_result = result
        self.active_order = None
        self.memory.append("order_completed", order_id=request.order_id, stage=5, data=result.to_dict(), outcome="completed", recovered=True)
        return result

    def _pause_result(
        self,
        request: OrderRequest,
        order_number: str,
        stages: list[int],
        retries: int,
        rollbacks: int,
        dispatch_latency: float,
    ) -> OrderRunResult:
        result = OrderRunResult(
            order_id=request.order_id,
            order_number=order_number,
            success=False,
            status=OrderStatus.NEEDS_HUMAN,
            stages_visited=stages,
            retries=retries,
            rollbacks=rollbacks,
            paused=True,
            error="consecutive_failures_2",
            dispatch_latency_s=dispatch_latency,
            trace_path=str(self.memory.path),
        )
        self.failed_orders.append(request.order_id)
        self.last_result = result
        return result

    def _fail_order(
        self,
        order_id: str,
        order_number: str,
        reason: str,
        stages: list[int],
        retries: int,
        rollbacks: int,
        dispatch_latency: float,
    ) -> OrderRunResult:
        result = OrderRunResult(
            order_id=order_id,
            order_number=order_number,
            success=False,
            status=OrderStatus.FAILED,
            stages_visited=stages,
            retries=retries,
            rollbacks=rollbacks,
            error=reason,
            dispatch_latency_s=dispatch_latency,
            trace_path=str(self.memory.path),
        )
        self.failed_orders.append(order_id)
        self.last_result = result
        self.active_order = None
        self.memory.append("order_failed", order_id=order_id, stage=1, data=result.to_dict(), outcome="failure", recovered=False)
        return result

    def _reset_after_order(self, order_id: str) -> None:
        self.station_services.complete_order(order_id)
        self.robot.home()
        self.world.update(
            order_id=None,
            order_number=None,
            customer_present=False,
            stage=Stage.STAGE1_INTAKE,
            status=OrderStatus.COMPLETED,
            held_items={},
            quality_flags=[],
            consecutive_failures=0,
            paused=False,
        )
        self.memory.append(
            "order_reset",
            order_id=order_id,
            stage=5,
            data={"home": True, "stage": 1, "order_number": None},
            outcome="reset",
            recovered=True,
        )

    def _held_items(self) -> dict[str, str]:
        try:
            return dict(self.robot.get_state().held_items)
        except Exception:
            return {}

    def _next_order_number(self) -> str:
        self._order_counter += 1
        return f"W{self._order_counter:03d}"

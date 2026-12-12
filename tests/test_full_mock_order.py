"""Gate 3: end-to-end single-order mock, PAEB trace, Stage-5 pickup lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

from hal.mock_robot import MockRobot
from runtime.order_service import OrderRequest
from runtime.recovery_memory import RecoveryMemory
from runtime.supervisor import Supervisor
from runtime.types import OrderStatus, Stage


def test_full_mock_order_stage1_to_stage5_and_reset(tmp_path: Path) -> None:
    robot = MockRobot()
    trace = tmp_path / "paeb_trace.jsonl"
    supervisor = Supervisor.for_mock(robot, memory=RecoveryMemory(trace))

    result = supervisor.process_order(
        OrderRequest(order_id="ORDER-001", items=["egg_waffle"], customer_name="tester"),
        now=0.0,
    )
    assert result is not None
    assert result.success is True
    assert result.status is OrderStatus.COMPLETED
    assert result.stages_visited == [1, 2, 3, 4, 5]
    assert result.rollbacks == 0
    assert result.order_number == "W001"

    # Stage 5 deterministic pickup completed and the station reset.
    state = robot.get_state()
    assert state.held_items == {}
    assert supervisor.world.stage is Stage.STAGE1_INTAKE
    assert supervisor.world.status is OrderStatus.COMPLETED
    assert supervisor.world.order_id is None
    assert supervisor.world.consecutive_failures == 0
    assert supervisor.station_services.completed_orders == ["ORDER-001"]
    assert len(supervisor.station_services.announcements) == 1
    assert supervisor.orders.pending == 0

    assert trace.exists()
    lines = [line for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 10
    entries = [json.loads(line) for line in lines]
    stages = {int(entry["stage"]) for entry in entries if entry.get("stage") is not None}
    assert {1, 2, 3, 4, 5}.issubset(stages)
    events = [entry["event"] for entry in entries]
    assert "stage_1_intake" in events
    assert "stage_5_serve" in events
    assert "stage_5_pickup" in events
    assert "order_reset" in events
    assert "order_completed" in events

    # Stage 1 and 5 must be zero-LLM deterministic modules.
    stage1 = [entry for entry in entries if entry["event"] == "stage_1_intake"][0]
    stage5 = [entry for entry in entries if entry["event"] == "stage_5_serve"][0]
    assert stage1["data"]["llm_calls"] == 0
    assert stage5["data"]["llm_calls"] == 0
    # No anomaly => no VLM call anywhere.
    assert not any(entry["event"] == "vlm_decision" for entry in entries)


def test_unclaimed_60s_reminder_and_pickup_reset(tmp_path: Path) -> None:
    robot = MockRobot()
    trace = tmp_path / "pickup.jsonl"
    supervisor = Supervisor.for_mock(robot, memory=RecoveryMemory(trace), auto_pickup=False)

    result = supervisor.process_order(OrderRequest("ORDER-060"), now=0.0, auto_pickup=False)
    assert result is not None
    assert result.success is False
    assert result.status is OrderStatus.WAITING_PICKUP
    assert supervisor.world.stage is Stage.STAGE5_SERVE
    assert len(supervisor.station_services.announcements) == 1

    supervisor.tick(now=61.0)
    assert len(supervisor.station_services.announcements) == 2
    assert any(alert["code"] == "unclaimed_60s" for alert in supervisor.world.alerts)
    assert any(entry["event"] == "unclaimed_60s_reminder" for entry in supervisor.memory.entries())

    assert supervisor.customer_pickup("ORDER-060", now=62.0) is True
    assert supervisor.world.status is OrderStatus.COMPLETED
    assert supervisor.world.order_id is None
    assert any(entry["event"] == "stage_5_pickup" for entry in supervisor.memory.entries())

"""Gate 2: safety reflex + order FSM rollback + circuit breaker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hal.mock_robot import MockRobot
from runtime.order_service import OrderRequest, OrderService
from runtime.recovery_memory import RecoveryMemory
from runtime.safety_reflex import SafetyReflex
from runtime.supervisor import Supervisor
from runtime.types import OrderStatus, SafetyMode


def test_free_move_25n_compliant_retreat_clears_below_2n() -> None:
    reflex = SafetyReflex(SafetyMode.FREE_MOVE)
    decisions = []
    for _ in range(8):
        decision = reflex.process([20.0, 0.0, 15.0])
        decisions.append(decision)
        assert decision.status == "BLOCKED_BY_CONTACT"
        assert decision.recoverable is True
        assert decision.motion_vector[0] > 0.0  # along +f_vec x component
        assert decision.motion_vector[2] > 0.0  # small +Z compliance bias
        if decision.effective_force_norm < 2.0:
            break
    final = decisions[-1]
    assert 0.03 <= final.retreat_distance_m <= 0.05
    assert final.effective_force_norm < 2.0
    assert final.contact_cleared is True
    assert final.emergency_stop is False


def test_hard_limit_100n_latches_non_recoverable_fault() -> None:
    decision = SafetyReflex(SafetyMode.FREE_MOVE).process([0.0, 0.0, 100.0])
    assert decision.status == "HARD_FAULT"
    assert decision.recoverable is False
    assert decision.emergency_stop is True
    assert decision.mode is SafetyMode.HARD_LIMIT


def test_controlled_contact_allows_nominal_but_not_overload() -> None:
    allowed = SafetyReflex(SafetyMode.CONTROLLED_CONTACT).process([0.0, 0.0, 30.0])
    assert allowed.status == "CONTACT_OK"
    assert allowed.recoverable is True
    overload = SafetyReflex(SafetyMode.CONTROLLED_CONTACT).process([0.0, 0.0, 60.0])
    assert overload.status == "BLOCKED_BY_CONTACT"
    assert overload.recoverable is True


def test_order_service_5s_debounce_and_3s_dispatch() -> None:
    service = OrderService()
    first = service.submit(OrderRequest("O-1"), now=100.0)
    duplicate = service.submit(OrderRequest("O-1"), now=104.9)
    other = service.submit(OrderRequest("O-2"), now=104.95)
    after = service.submit(OrderRequest("O-1"), now=105.1)

    assert first.accepted is True
    assert duplicate.accepted is False
    assert duplicate.debounced is True
    assert "debounced" in duplicate.reason
    assert other.accepted is True
    assert after.accepted is True

    dispatch_service = OrderService()
    dispatch_service.submit(OrderRequest("SLA-1"), now=200.0)
    queued = dispatch_service.next(now=202.0)
    assert queued is not None
    assert queued.status is OrderStatus.IN_PROGRESS
    assert dispatch_service.last_dispatch_latency_s == pytest.approx(2.0)
    assert dispatch_service.sla_violations == 0


def test_product_drop_forces_dispose_and_restarts_stage2(tmp_path: Path) -> None:
    robot = MockRobot()
    memory = RecoveryMemory(tmp_path / "rollback.jsonl")
    supervisor = Supervisor.for_mock(robot, memory=memory)
    robot.inject_fault("product_dropped", count=1)

    result = supervisor.process_order(OrderRequest("DROP-1"), now=0.0)
    assert result is not None
    assert result.success is True
    assert result.rollbacks == 1
    assert result.stages_visited == [1, 2, 3, 4, 2, 3, 4, 5]
    assert supervisor.station_services.disposed_waste == 1
    assert robot.stats.drops == 1
    assert supervisor.station_services.completed_orders == ["DROP-1"]

    events = [entry["event"] for entry in memory.entries()]
    assert "rollback_to_stage2" in events
    rollback = [entry for entry in memory.entries() if entry["event"] == "rollback_to_stage2"][0]
    assert rollback["data"]["dispose_waste"] is True
    assert rollback["data"]["quality_flags"] == ["product_dropped"]


def test_two_consecutive_failures_pause_and_alert_human(tmp_path: Path) -> None:
    robot = MockRobot()
    memory = RecoveryMemory(tmp_path / "pause.jsonl")
    supervisor = Supervisor.for_mock(robot, memory=memory)
    robot.inject_fault("product_dropped", count=2)

    result = supervisor.process_order(OrderRequest("DROP-2"), now=0.0)
    assert result is not None
    assert result.paused is True
    assert result.success is False
    assert result.status is OrderStatus.NEEDS_HUMAN
    assert result.stages_visited == [1, 2, 3, 4, 2, 3, 4]
    assert 5 not in result.stages_visited

    assert supervisor.paused is True
    assert supervisor.world.consecutive_failures == 2
    assert supervisor.human_alert is not None
    assert supervisor.human_alert["code"] == "consecutive_failures_2"
    assert supervisor.human_alert["severity"] == "critical"
    assert supervisor.station_services.disposed_waste == 2

    records = [json.loads(line) for line in memory.path.read_text(encoding="utf-8").splitlines()]
    assert any(record["event"] == "paused_for_human" for record in records)
    assert any(record["event"] == "human_alert" for record in records)

    # A new order must not enter while paused; an explicit human resume clears it.
    assert supervisor.submit_order(OrderRequest("DROP-3"), now=1.0).accepted is False
    supervisor.resume()
    assert supervisor.paused is False
    assert supervisor.world.consecutive_failures == 0

"""Gate 4: VLM tool-call guardrails and timeout fallback."""

from __future__ import annotations

import time

from runtime.types import ExecutionReport
from runtime.vlm_client import VLMClient


def _report() -> ExecutionReport:
    return ExecutionReport(
        order_id="VLM-1",
        stage=4,
        success=False,
        reason="suspected misalignment",
        quality_flags=["damaged"],
    )


def test_invalid_parameters_clamped_and_safe_corridor_prepended() -> None:
    def transport(_payload):
        return {
            "visual_diagnosis": {"summary": "box misaligned", "defects": ["misalignment"], "confidence": 0.8},
            "recovery_strategy": {"summary": "lift, re-center, re-place"},
            "tool_calls": [
                {"name": "move_to_pose", "arguments": {"z_clearance": 0.01, "f_limit": 80.0, "target": [0.4, 0.0, 1.0]}}
            ],
        }

    client = VLMClient(config={}, transport=transport, brain_mode="vlm")
    decision = client.diagnose(_report())

    assert decision.source == "vlm"
    assert decision.degraded is False
    assert decision.tool_calls[0]["name"] == "move_to_safe_corridor"
    risky = [call for call in decision.tool_calls if call["name"] == "move_to_pose"][0]
    assert risky["arguments"]["z_clearance"] == 0.10
    assert risky["arguments"]["f_limit"] == 45.0
    assert any("clamped:z_clearance" in event for event in decision.guardrail_events)
    assert any("clamped:f_limit" in event for event in decision.guardrail_events)
    assert "prepended:move_to_safe_corridor" in decision.guardrail_events


def test_timeout_over_5s_falls_back_to_deterministic_reasoner() -> None:
    def slow_transport(_payload):
        time.sleep(5.2)
        return {
            "visual_diagnosis": {"summary": "late"},
            "recovery_strategy": {"summary": "late"},
            "tool_calls": [{"name": "move_to_pose", "arguments": {"z_clearance": 0.2}}],
        }

    client = VLMClient(config={}, transport=slow_transport, timeout_s=5.0, brain_mode="vlm")
    started = time.monotonic()
    decision = client.diagnose(_report())
    elapsed = time.monotonic() - started

    assert elapsed < 5.8
    assert decision.source == "fallback_reasoner"
    assert decision.fallback_used is True
    assert decision.degraded is True
    assert "vlm_timeout" in (decision.failure_reason or "")
    assert decision.tool_calls[0]["name"] == "move_to_safe_corridor"
    for call in decision.tool_calls:
        assert call["arguments"].get("f_limit", 0.0) <= 45.0


def test_rule_mode_never_calls_transport() -> None:
    called = {"count": 0}

    def transport(_payload):
        called["count"] += 1
        raise AssertionError("rule mode must not call the VLM")

    client = VLMClient(config={}, transport=transport, brain_mode="rule")
    decision = client.diagnose(_report())
    assert called["count"] == 0
    assert decision.source == "fallback_reasoner"
    assert decision.degraded is True
    assert decision.tool_calls[0]["name"] == "move_to_safe_corridor"

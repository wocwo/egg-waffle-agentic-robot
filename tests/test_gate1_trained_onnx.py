"""Gate 1 must load trained ONNX artifacts, never create random policies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.eval_gates import GateConfig, GateConfigurationError, discover_policies, gate1_onnx
from hal import spec
from train.rma_policy import build_policy


def _export_five(root: Path) -> None:
    for skill in spec.SKILL_IDS:
        policy = build_policy(skill)
        target = root / skill.split(":")[0] / "policy.onnx"
        policy.export_onnx(target)


def test_gate1_loads_real_trained_onnx(tmp_path: Path) -> None:
    policies = tmp_path / "policies"
    _export_five(policies)
    config = GateConfig(mode="cpu_mock", policy_root=policies, output_dir=tmp_path / "accept")
    result = gate1_onnx(config)
    assert result.passed, result.errors
    assert set(result.checks) == set(spec.SKILL_IDS)
    assert all("policy.onnx" in item["onnx"] for item in result.checks.values())


def test_gate1_refuses_to_invent_missing_policy(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(GateConfigurationError):
        discover_policies(empty)
    result = gate1_onnx(GateConfig(mode="cpu_mock", policy_root=empty, output_dir=tmp_path / "out"))
    assert result.passed is False
    assert result.errors

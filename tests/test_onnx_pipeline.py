"""Gate 1: five RMA actors, ONNX export, pure-ONNXRuntime deployment load."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hal import spec
from runtime.policy_runner import PolicyRunner
from train.rma_policy import build_policy

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("skill_id", spec.SKILL_IDS)
def test_all_five_policies_instantiate_forward_and_roundtrip(tmp_path: Path, skill_id: str) -> None:
    policy = build_policy(skill_id, seed=17)
    rng = np.random.default_rng(123)
    obs = rng.normal(0.0, 0.2, spec.OBS_DIM).astype(np.float32)
    history = rng.normal(0.0, 0.1, spec.HISTORY_SHAPE).astype(np.float32)

    action = policy.forward(obs, history)
    assert action.shape == (spec.ACTION_DIM,)
    assert np.isfinite(action).all()
    assert np.all(action >= spec.ACTION_LOW) and np.all(action <= spec.ACTION_HIGH)

    model_path = policy.export_onnx(tmp_path / skill_id.split(":")[0] / "policy.onnx")
    assert model_path.stat().st_size > 0
    meta = json.loads((model_path.parent / "policy_meta.json").read_text(encoding="utf-8"))
    assert meta["skill_id"] == skill_id
    assert meta["contract_fingerprint"] == spec.contract_fingerprint()
    assert meta["obs_dim"] == spec.OBS_DIM
    assert meta["history_shape"] == list(spec.HISTORY_SHAPE)

    runner = PolicyRunner(model_path)
    deployed = runner.run(obs, history)
    assert deployed.shape == (spec.ACTION_DIM,)
    assert np.isfinite(deployed).all()
    np.testing.assert_allclose(deployed, action, atol=1e-5, rtol=1e-5)
    assert runner.contract_fingerprint == spec.contract_fingerprint()

    batch = runner.run_batch(np.stack([obs, obs]), np.stack([history, history]))
    assert batch.shape == (2, spec.ACTION_DIM)
    np.testing.assert_allclose(batch[0], deployed, atol=1e-6, rtol=1e-6)


def test_dummy_onnx_and_metadata_loaded_by_runtime(tmp_path: Path) -> None:
    policy = build_policy(spec.SKILL_IDS[0])
    dummy = policy.export_onnx(tmp_path / "dummy.onnx")
    meta = json.loads((tmp_path / "policy_meta.json").read_text(encoding="utf-8"))
    assert meta["policy_type"] == "asymmetric_rma_actor"

    runner = PolicyRunner(dummy)
    action = runner.run(np.zeros(spec.OBS_DIM, dtype=np.float32), spec.zero_history())
    assert action.shape == (spec.ACTION_DIM,)
    assert np.isfinite(action).all()
    assert runner.meta["skill_id"] == spec.SKILL_IDS[0]


def test_runtime_policy_runner_has_zero_training_frame_dependency() -> None:
    code = (
        "import sys; import runtime.policy_runner; "
        "print('torch_loaded=' + str('torch' in sys.modules)); "
        "print('train_loaded=' + str(any(m == 'train' or m.startswith('train.') for m in sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "torch_loaded=False" in proc.stdout
    assert "train_loaded=False" in proc.stdout


def test_torch_export_matches_policy_runner_when_torch_available(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from train.rma_policy import build_torch_policy, export_torch_onnx

    model = build_torch_policy(spec.SKILL_IDS[0], seed=5)
    model.eval()
    onnx_path = export_torch_onnx(model, tmp_path / "torch_policy.onnx")
    runner = PolicyRunner(onnx_path)
    rng = np.random.default_rng(9)
    obs = rng.normal(0, 0.1, spec.OBS_DIM).astype(np.float32)
    hist = rng.normal(0, 0.1, spec.HISTORY_SHAPE).astype(np.float32)
    with torch.no_grad():
        expected = model(
            torch.as_tensor(obs[None, :]),
            torch.as_tensor(hist[None, :]),
        ).numpy()[0]
    actual = runner.run(obs, hist)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    assert runner.meta["backend"] == "torch"

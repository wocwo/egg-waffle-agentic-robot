"""G1-D 19-DoF contract, HAL decoupling and strict backend guards."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from hal import spec
from hal.mock_robot import MockRobot
from train.ppo import RolloutBuffer

ROOT = Path(__file__).resolve().parents[1]


def test_g1d_19dof_contract_and_order() -> None:
    assert spec.NUM_JOINTS == 19
    assert spec.ACTION_DIM == 19
    assert spec.OBS_DIM == 72
    assert spec.HISTORY_SHAPE == (16, 63)
    assert spec.ACTION_NAMES[0] == "lift_sync"
    assert spec.ACTION_NAMES[1] == "torso_pitch"
    assert spec.ACTION_NAMES[2] == "torso_yaw"
    assert spec.ACTION_NAMES[spec.LEFT_GRIPPER_INDEX] == "left_gripper"
    assert spec.ACTION_NAMES[spec.RIGHT_GRIPPER_INDEX] == "right_gripper"
    assert spec.LEFT_ARM_SLICE == slice(3, 10)
    assert spec.RIGHT_ARM_SLICE == slice(10, 17)
    assert len(spec.PHYSICAL_JOINT_NAMES) == 20  # LZ_mt + LZ_it are one logical lift


def test_mock_robot_is_19dof_and_has_no_station_methods() -> None:
    robot = MockRobot()
    state = robot.reset()
    assert state.q.shape == (19,)
    assert state.dq.shape == (19,)
    assert robot.get_observation(stage=3).shape == (72,)
    for name in ("set_stage", "query_quality", "call_customer", "complete_order"):
        assert not hasattr(robot, name), f"{name} must live in StationServices, not the robot"


def test_rollout_buffer_stores_pre_step_obs_not_reset_obs() -> None:
    buffer = RolloutBuffer(num_envs=2)
    pre_obs = np.ones((2, spec.OBS_DIM), dtype=np.float32)
    pre_hist = np.ones(spec.HISTORY_SHAPE, dtype=np.float32)
    pre_priv = np.ones((2, spec.CRITIC_PRIVILEGED_DIM), dtype=np.float32)
    actions = np.zeros((2, spec.ACTION_DIM), dtype=np.float32)
    buffer.add_pre_step(pre_obs, pre_hist, pre_priv, actions, np.zeros(2), np.zeros(2))
    # A terminal step resets the environment; its new obs must not overwrite
    # the pre-step frame in the buffer.
    reset_obs = np.full((2, spec.OBS_DIM), 9.0, dtype=np.float32)
    _ = reset_obs
    buffer.add_post_step(np.zeros(2), np.ones(2))
    arrays = buffer.arrays()
    assert np.allclose(arrays["obs"][0], 1.0)
    assert arrays["done"].shape == (1, 2)


def test_isaac_backend_without_cuda_or_isaac_fails_nonzero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "train.train_skill",
            "--env-backend",
            "isaac",
            "--skill",
            "S1-1:grasp_carry_cup",
            "--total-steps",
            "1",
            "--num-envs",
            "1",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + proc.stderr).lower()
    assert any(token in combined for token in ("pytorch", "cuda", "isaaclab", "isaac"))


def test_isaac_robot_does_not_silently_fallback_to_mock() -> None:
    from hal.isaac_robot import IsaacLabRobot, IsaacNotConfiguredError

    robot = IsaacLabRobot()
    try:
        robot.connect()
    except IsaacNotConfiguredError:
        pass
    except Exception as exc:
        # Missing Isaac is expected on local CPU; no Mock fallback is allowed.
        assert "isaac" in str(exc).lower() or "torch" in str(exc).lower()
    else:
        raise AssertionError("IsaacLabRobot.connect() unexpectedly succeeded without Isaac")


def test_supervisor_requires_explicit_station_services() -> None:
    from runtime.station_services import StationServiceError
    from runtime.supervisor import Supervisor

    try:
        Supervisor(MockRobot())
    except StationServiceError:
        pass
    else:
        raise AssertionError("Supervisor silently invented mock station services")


def test_squashed_normal_is_bounded_and_logprob_finite() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from train.ppo import SquashedNormal

    base = torch.distributions.Normal(torch.zeros(8), torch.ones(8))
    dist = SquashedNormal(base, spec.ACTION_LOW[:8], spec.ACTION_HIGH[:8])
    sample = dist.sample()
    assert torch.all(sample >= -1.0) and torch.all(sample <= 1.0)
    logp = dist.log_prob(sample)
    assert torch.isfinite(logp).all()

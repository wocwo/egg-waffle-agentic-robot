"""Zero-env defaults for G1-D Isaac factory/callbacks and strict failures."""

from __future__ import annotations

import pytest

from hal import spec
from hal.mock_robot import MockRobot
from runtime.config import load_robot_config
from runtime.isaac_default_callbacks import (
    DefaultCallbackError,
    make_default_fault_injector,
    make_default_force_injector,
    make_default_station_services,
    no_video_image_provider,
)
from runtime.station_services import SimulationQualityOracle
from runtime.types import WorldState
from train.envs.isaac_g1d_factory import (
    IsaacFactoryError,
    make_isaac_g1d_env,
    validate_g1d_assets,
)


def test_contract_is_still_g1d_19dof() -> None:
    assert (spec.OBS_DIM, spec.HISTORY_SHAPE, spec.ACTION_DIM) == (72, (16, 63), 19)
    assert spec.contract_fingerprint() == "ac3b3a5ab5f53ec9"


def test_validate_assets_reports_missing_urdf_and_usd(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("EGG_WAFFLE_ASSETS_ROOT", str(tmp_path))
    config = load_robot_config(require_assets=False)
    with pytest.raises(IsaacFactoryError) as exc:
        validate_g1d_assets(config, assets_root=tmp_path)
    message = str(exc.value)
    assert "urdf" in message.lower() or "usd" in message.lower()


def test_default_factory_fails_without_cuda_or_isaac() -> None:
    with pytest.raises(IsaacFactoryError) as exc:
        make_isaac_g1d_env(num_envs=1)
    assert any(token in str(exc.value).lower() for token in ("cuda", "pytorch", "isaaclab"))


def test_default_runtime_does_not_require_env_hooks(monkeypatch) -> None:
    from runtime import isaac_runtime

    for name in (
        "EGG_WAFFLE_ENV_FACTORY",
        "EGG_WAFFLE_ANNOUNCE_CALLBACK",
        "EGG_WAFFLE_COMPLETE_CALLBACK",
        "EGG_WAFFLE_DISPOSE_CALLBACK",
        "EGG_WAFFLE_IMAGE_PROVIDER",
        "EGG_WAFFLE_FORCE_INJECTOR",
        "EGG_WAFFLE_FAULT_INJECTOR",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(Exception) as exc:
        isaac_runtime.build_runtime()
    message = str(exc.value).lower()
    assert "missing required hook" not in message
    assert any(token in message for token in ("cuda", "isaac", "pytorch"))


def test_default_callbacks_work_without_env_vars() -> None:
    station = make_default_station_services()
    assert station.call_customer("W001").success
    assert station.complete_order("O-1").success
    assert station.dispose_waste("O-1").success
    assert no_video_image_provider(WorldState()) == {}
    quality = SimulationQualityOracle().inspect(
        order_id="O-1", stage=3, robot=MockRobot(), world=WorldState()
    )
    assert quality.passed
    assert quality.source == "simulation_ground_truth"


def test_default_injectors_fail_closed_without_task_hooks() -> None:
    with pytest.raises(DefaultCallbackError):
        make_default_force_injector(object(), MockRobot())(25.0)
    with pytest.raises(DefaultCallbackError):
        make_default_fault_injector(object(), MockRobot())("product_dropped", 1)

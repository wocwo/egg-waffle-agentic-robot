"""Built-in runtime factory for ``eval_gates --isaac-runtime``.

Defaults require **no EGG_WAFFLE_* variables**:
* default G1-D scene factory: train.envs.isaac_g1d_factory.make_isaac_g1d_env
* default station callbacks: runtime.isaac_default_callbacks
* default quality: simulator ground truth (no RTX camera)
* default force/fault injectors: delegate to the task's real test hooks

Optional overrides:
  EGG_WAFFLE_ENV_FACTORY, EGG_WAFFLE_ANNOUNCE_CALLBACK, ...
  EGG_WAFFLE_IMAGE_PROVIDER, EGG_WAFFLE_FORCE_INJECTOR, EGG_WAFFLE_FAULT_INJECTOR
  EGG_WAFFLE_POLICY_ROOT, EGG_WAFFLE_HEADLESS, EGG_WAFFLE_NO_VIDEO
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from hal.isaac_robot import IsaacLabRobot
from runtime.isaac_default_callbacks import (
    make_default_fault_injector,
    make_default_force_injector,
    make_default_quality_oracle,
    make_default_station_services,
    no_video_image_provider,
)
from runtime.recovery_memory import RecoveryMemory
from runtime.station_services import IsaacQualityOracle
from runtime.supervisor import Supervisor
from runtime.vlm_client import VLMClient
from train.envs.isaac_g1d_factory import make_isaac_g1d_env


def _hook(name: str) -> Any:
    spec = os.environ.get(name, "").strip()
    if not spec:
        return None
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise RuntimeError(f"{name} must be module:callable, got {spec!r}")
    module = importlib.import_module(module_name)
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise RuntimeError(f"{name} target is not callable: {spec}")
    return fn


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def build_runtime() -> tuple[Any, Any, Any, Any, Any, Any]:
    env_factory = _hook("EGG_WAFFLE_ENV_FACTORY") or make_isaac_g1d_env
    robot = IsaacLabRobot(
        env_factory=env_factory,
        headless=_flag("EGG_WAFFLE_HEADLESS", True),
        no_video=_flag("EGG_WAFFLE_NO_VIDEO", True),
    )
    robot.connect()
    env = robot.env

    announce = _hook("EGG_WAFFLE_ANNOUNCE_CALLBACK")
    complete = _hook("EGG_WAFFLE_COMPLETE_CALLBACK")
    dispose = _hook("EGG_WAFFLE_DISPOSE_CALLBACK")
    station = make_default_station_services(env) if not (announce and complete and dispose) else None
    if station is None:
        from runtime.station_services import IsaacStationServices

        station = IsaacStationServices(
            env=env,
            announce_callback=announce,
            complete_callback=complete,
            dispose_callback=dispose,
        )

    image_provider = _hook("EGG_WAFFLE_IMAGE_PROVIDER")
    if image_provider is None:
        image_provider = no_video_image_provider
        vlm = None
        quality = make_default_quality_oracle()
    else:
        vlm = VLMClient(
            "configs/brain_config.yaml",
            brain_mode=os.environ.get("EGG_WAFFLE_BRAIN_MODE", "hybrid"),
        )
        quality = IsaacQualityOracle(image_provider=image_provider, vlm_client=vlm)

    supervisor = Supervisor.for_isaac(
        robot,
        station_services=station,
        quality_oracle=quality,
        policy_root=os.environ.get("EGG_WAFFLE_POLICY_ROOT", "artifacts/policies"),
        image_provider=image_provider,
        vlm_client=vlm,
        memory=RecoveryMemory(os.environ.get("EGG_WAFFLE_TRACE", "artifacts/paeb_trace.jsonl")),
        auto_pickup=True,
    )
    force_injector = _hook("EGG_WAFFLE_FORCE_INJECTOR") or make_default_force_injector(env, robot)
    fault_injector = _hook("EGG_WAFFLE_FAULT_INJECTOR") or make_default_fault_injector(env, robot)
    return supervisor, robot, station, quality, force_injector, fault_injector

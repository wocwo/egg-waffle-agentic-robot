"""Explicit runtime factory for ``eval_gates --isaac-runtime``.

All lab-specific hooks are loaded from environment variables. Nothing is
auto-mocked; missing hooks raise with a precise message.

Required:
  EGG_WAFFLE_ENV_FACTORY       "module:factory" -> prebuilt Isaac env
  EGG_WAFFLE_ANNOUNCE_CALLBACK "module:callable"
  EGG_WAFFLE_COMPLETE_CALLBACK "module:callable"
  EGG_WAFFLE_DISPOSE_CALLBACK  "module:callable"
  EGG_WAFFLE_IMAGE_PROVIDER    "module:callable" -> {head,left_wrist,right_wrist}

Optional:
  EGG_WAFFLE_FORCE_INJECTOR    "module:callable(force_n)->SafetyDecision"
  EGG_WAFFLE_FAULT_INJECTOR    "module:callable(kind,count)"
  EGG_WAFFLE_POLICY_ROOT       default artifacts/policies
  EGG_WAFFLE_HEADLESS          default 1
  EGG_WAFFLE_NO_VIDEO          default 1
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from hal.isaac_robot import IsaacLabRobot
from runtime.recovery_memory import RecoveryMemory
from runtime.station_services import IsaacQualityOracle, IsaacStationServices
from runtime.supervisor import Supervisor
from runtime.vlm_client import VLMClient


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


def _required(name: str) -> Any:
    value = _hook(name)
    if value is None:
        raise RuntimeError(f"missing required Isaac runtime hook: {name}")
    return value


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def build_runtime() -> tuple[Any, Any, Any, Any, Any, Any]:
    env_factory = _required("EGG_WAFFLE_ENV_FACTORY")
    announce = _required("EGG_WAFFLE_ANNOUNCE_CALLBACK")
    complete = _required("EGG_WAFFLE_COMPLETE_CALLBACK")
    dispose = _required("EGG_WAFFLE_DISPOSE_CALLBACK")
    image_provider = _required("EGG_WAFFLE_IMAGE_PROVIDER")

    robot = IsaacLabRobot(
        env_factory=env_factory,
        headless=_flag("EGG_WAFFLE_HEADLESS", True),
        no_video=_flag("EGG_WAFFLE_NO_VIDEO", True),
    )
    robot.connect()
    station = IsaacStationServices(
        env=robot.env,
        announce_callback=announce,
        complete_callback=complete,
        dispose_callback=dispose,
    )
    vlm = VLMClient("configs/brain_config.yaml", brain_mode=os.environ.get("EGG_WAFFLE_BRAIN_MODE", "hybrid"))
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
    return (
        supervisor,
        robot,
        station,
        quality,
        _hook("EGG_WAFFLE_FORCE_INJECTOR"),
        _hook("EGG_WAFFLE_FAULT_INJECTOR"),
    )

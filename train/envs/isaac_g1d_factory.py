"""Default G1-D Isaac Sim 5.1.0 / Isaac Lab factory.

This is the zero-environment-variable path used by smoke, training and the
runtime factory. It never falls back to CPU/Mock: missing CUDA, Isaac Lab,
task registration or G1-D assets raises immediately.

The default task id comes from ``configs/train_dr.yaml::isaac.task_id`` and is
expected to be supplied by the existing lab project. All scene/asset paths come
from ``configs/robot_and_station.yaml`` and support EGG_WAFFLE_ASSETS_ROOT.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from runtime.config import ConfigError, load_robot_config, load_train_config, resolve_asset_path


class IsaacFactoryError(RuntimeError):
    pass


def _require_runtime() -> None:
    try:
        import torch
    except Exception as exc:
        raise IsaacFactoryError("PyTorch is not installed") from exc
    if not torch.cuda.is_available():
        raise IsaacFactoryError("torch.cuda.is_available() is False; refusing CPU fallback")
    try:
        import isaaclab  # noqa: F401
    except Exception as exc:
        raise IsaacFactoryError("isaaclab is not installed") from exc


def validate_g1d_assets(
    config: dict[str, Any],
    *,
    assets_root: str | Path | None = None,
) -> dict[str, Path]:
    if assets_root is not None:
        os.environ["EGG_WAFFLE_ASSETS_ROOT"] = str(assets_root)
    paths = {
        "urdf": resolve_asset_path(config["robot"]["urdf_path"], config),
        "usd": resolve_asset_path(config["scene"]["usd_path"], config),
    }
    missing = [f"{key}={path}" for key, path in paths.items() if not path.exists()]
    if missing:
        raise IsaacFactoryError("required G1-D assets missing: " + ", ".join(missing))
    return paths


class G1DEnvHandle:
    """Small adapter exposing the subset used by IsaacLabRobot and vector env."""

    def __init__(self, env: Any, *, app: Any = None, owns_app: bool = False) -> None:
        self.env = env
        self.app = app
        self.owns_app = owns_app

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, "unwrapped", self.env)

    @property
    def scene(self) -> Any:
        scene = getattr(self.unwrapped, "scene", None)
        if scene is None:
            scene = getattr(self.env, "scene", None)
        if scene is None:
            raise IsaacFactoryError("Isaac env has no .scene; cannot access G1-D articulation")
        return scene

    @property
    def sim(self) -> Any:
        sim = getattr(self.unwrapped, "sim", None)
        if sim is None:
            sim = getattr(self.env, "sim", None)
        if sim is None:
            raise IsaacFactoryError("Isaac env has no .sim; cannot run physics settle")
        return sim

    @property
    def common_step_counter(self) -> Any:
        return getattr(self.env, "common_step_counter", getattr(self.unwrapped, "common_step_counter", 0))

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        return self.env.reset(*args, **kwargs)

    def step(self, actions: Any) -> Any:
        return self.env.step(actions)

    def close(self) -> None:
        try:
            self.env.close()
        finally:
            if self.owns_app and self.app is not None:
                try:
                    self.app.close()
                except Exception:
                    pass

    def inject_contact_force(self, force_n: float) -> Any:
        for target in (self.env, self.unwrapped):
            fn = getattr(target, "inject_contact_force", None)
            if callable(fn):
                return fn(float(force_n))
        raise IsaacFactoryError(
            "default Isaac task does not expose inject_contact_force(force_n); "
            "Gate 2 cannot fake force injection"
        )

    def inject_fault(self, kind: str, count: int = 1) -> Any:
        for target in (self.env, self.unwrapped):
            fn = getattr(target, "inject_fault", None)
            if callable(fn):
                return fn(str(kind), int(count))
        raise IsaacFactoryError(
            "default Isaac task does not expose inject_fault(kind,count); "
            "Gate 2 cannot fake product drops/failures"
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


def make_isaac_g1d_env(
    *,
    skill_id: str = "S1-1:grasp_carry_cup",
    num_envs: int = 1,
    seed: int = 0,
    headless: bool = True,
    no_video: bool = True,
    robot_config_path: str | Path = "configs/robot_and_station.yaml",
    train_config_path: str | Path = "configs/train_dr.yaml",
    assets_root: str | Path | None = None,
    app: Any = None,
    config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> G1DEnvHandle:
    """Create the default G1-D task env.

    The task is expected to be registered by the existing lab project as
    ``EggWaffle-G1-D-v0`` (override via EGG_WAFFLE_ISAAC_TASK). The factory
    validates CUDA/Isaac/assets, keeps gravity enabled and disables RTX cameras
    when ``no_video=True``.
    """
    _require_runtime()
    try:
        import gymnasium as gym
    except Exception as exc:
        raise IsaacFactoryError("gymnasium is not installed") from exc
    try:
        from isaaclab.app import AppLauncher
    except Exception as exc:
        raise IsaacFactoryError("isaaclab.app.AppLauncher is unavailable") from exc

    robot_cfg = config or load_robot_config(robot_config_path, require_assets=False)
    train_cfg = load_train_config(train_config_path)
    if bool(robot_cfg.get("physics", {}).get("disable_gravity", True)):
        raise IsaacFactoryError("physics.disable_gravity must be false")
    asset_paths = validate_g1d_assets(robot_cfg, assets_root=assets_root)

    owns_app = False
    if app is None:
        app = AppLauncher(
            {"headless": bool(headless), "enable_cameras": not bool(no_video)}
        ).app
        owns_app = True
    task_id = os.environ.get("EGG_WAFFLE_ISAAC_TASK") or str(train_cfg["isaac"]["task_id"])
    make_kwargs = {
        "num_envs": int(num_envs),
        "seed": int(seed),
        "skill": str(skill_id),
        "headless": bool(headless),
        "no_video": bool(no_video),
        "scene_usd": str(asset_paths["usd"]),
        "robot_urdf": str(asset_paths["urdf"]),
        "default_station": str(robot_cfg["scene"].get("default_station", "E1")),
        "domain_randomization": train_cfg.get("domain_randomization", {}),
        "curriculum": train_cfg.get("curriculum", {}),
    }
    try:
        env = gym.make(task_id, **make_kwargs)
    except TypeError:
        # Older task registrations accept a smaller kwargs surface; the
        # required asset/task identity is still explicit, not silently mocked.
        try:
            env = gym.make(
                task_id,
                num_envs=int(num_envs),
                seed=int(seed),
                skill=str(skill_id),
                headless=bool(headless),
                no_video=bool(no_video),
            )
        except Exception as exc:
            raise IsaacFactoryError(f"failed to create default Isaac task {task_id!r}: {exc}") from exc
    except Exception as exc:
        raise IsaacFactoryError(f"failed to create default Isaac task {task_id!r}: {exc}") from exc
    handle = G1DEnvHandle(env, app=app, owns_app=owns_app)
    # Fail early if the task does not expose the required scene/sim handles.
    _ = handle.scene
    _ = handle.sim
    return handle

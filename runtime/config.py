"""Strict YAML loading and asset-root resolution for G1-D deployments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class ConfigError(RuntimeError):
    pass


def load_yaml(path: str | Path, *, required: bool = True) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        if required:
            raise ConfigError(f"required config not found: {p}")
        return {}
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {p}")
    return data


def require_keys(data: dict[str, Any], keys: list[str], *, source: str) -> None:
    missing = [key for key in keys if _get_dotted(data, key) is None]
    if missing:
        raise ConfigError(f"{source} missing required keys: {missing}")


def _get_dotted(data: dict[str, Any], key: str) -> Any:
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def resolve_asset_path(path: str | Path, config: dict[str, Any]) -> Path:
    """Apply EGG_WAFFLE_ASSETS_ROOT to /workspace defaults."""
    raw = Path(str(path))
    override = os.environ.get(str(config.get("asset_root_env", "EGG_WAFFLE_ASSETS_ROOT")), "").strip()
    if override:
        root = Path(override)
        if raw.is_absolute() and raw.parts[:2] == ("/", "workspace"):
            raw = root.joinpath(*raw.parts[2:])
        elif not raw.is_absolute():
            raw = root / raw
    return raw


def load_robot_config(
    path: str | Path = "configs/robot_and_station.yaml",
    *,
    require_assets: bool = False,
) -> dict[str, Any]:
    config = load_yaml(path)
    require_keys(
        config,
        [
            "schema_version",
            "robot.urdf_path",
            "robot.joint_names",
            "robot.joint_mapping",
            "robot.end_effector.left_tcp_body",
            "robot.end_effector.right_tcp_body",
            "robot.end_effector.left_ft_body",
            "robot.end_effector.right_ft_body",
            "scene.usd_path",
            "scene.default_station",
            "physics.disable_gravity",
        ],
        source=str(path),
    )
    if bool(config["physics"].get("disable_gravity")) is not False:
        raise ConfigError("physics.disable_gravity must be explicitly false")
    joint_names = list(config["robot"]["joint_names"])
    if len(joint_names) != 19:
        raise ConfigError(f"G1-D joint_names must have 19 entries, got {len(joint_names)}")
    limits = config["robot"].get("joint_position_limits")
    if not isinstance(limits, list) or len(limits) != 19:
        raise ConfigError("robot.joint_position_limits must contain 19 pairs")
    if require_assets:
        for key in ("robot.urdf_path", "scene.usd_path"):
            resolved = resolve_asset_path(_get_dotted(config, key), config)
            if not resolved.exists():
                raise ConfigError(f"required asset not found ({key}): {resolved}")
    return config


def load_train_config(path: str | Path = "configs/train_dr.yaml") -> dict[str, Any]:
    config = load_yaml(path)
    require_keys(config, ["num_envs", "gravity.enabled", "episode.clean_reset"], source=str(path))
    if bool(config["gravity"]["enabled"]) is not True:
        raise ConfigError("train_dr.yaml gravity.enabled must be true")
    return config


def load_acceptance_config(path: str | Path = "configs/acceptance_criteria.yaml") -> dict[str, Any]:
    config = load_yaml(path)
    require_keys(config, ["gates", "safety"], source=str(path))
    return config

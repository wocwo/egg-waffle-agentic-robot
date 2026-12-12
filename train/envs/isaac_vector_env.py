"""Strict Isaac Lab vectorized backend for G1-D training and smoke tests.

There is no fallback to CPU or BaseTaskEnv here. If CUDA, Isaac Lab, the task
registration, gravity metadata, or Clean Reset force metadata is missing, the
constructor raises and the process exits non-zero.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from hal import spec
from runtime.config import ConfigError, load_robot_config, load_train_config


class IsaacBackendError(RuntimeError):
    pass


def _first_info(info: Any) -> dict[str, Any]:
    if isinstance(info, dict):
        return info
    if isinstance(info, (list, tuple)) and info and isinstance(info[0], dict):
        return info[0]
    return {}


def _obs_array(obs: Any) -> np.ndarray:
    if isinstance(obs, dict):
        for key in ("obs", "observation", "policy"):
            if key in obs:
                return np.asarray(obs[key], dtype=np.float32)
        raise IsaacBackendError(f"observation dict has no obs/observation/policy key: {list(obs)}")
    return np.asarray(obs, dtype=np.float32)


class IsaacVectorEnv:
    """Adapter around the registered G1-D Isaac task.

    The remote task must expose:
      * obs [B, 72], action [B, 19]
      * info['gravity_enabled'] is True
      * info['clean_reset_force_n'] < 1.0 on reset
      * optional obs['history'] / info['privileged']
    """

    def __init__(
        self,
        skill_id: str,
        *,
        num_envs: int,
        seed: int,
        train_config_path: str | Path = "configs/train_dr.yaml",
        robot_config_path: str | Path = "configs/robot_and_station.yaml",
        headless: bool = True,
        no_video: bool = True,
    ) -> None:
        try:
            import torch
        except Exception as exc:
            raise IsaacBackendError("PyTorch is not installed") from exc
        if not torch.cuda.is_available():
            raise IsaacBackendError("torch.cuda.is_available() is False; refusing CPU fallback")
        try:
            import isaaclab  # noqa: F401
        except Exception as exc:
            raise IsaacBackendError("isaaclab is not installed") from exc
        try:
            import gymnasium as gym
        except Exception as exc:
            raise IsaacBackendError("gymnasium is required for Isaac task wrapping") from exc
        try:
            from isaaclab.app import AppLauncher
        except Exception as exc:
            raise IsaacBackendError("isaaclab.app.AppLauncher is unavailable") from exc

        self.skill_id = skill_id
        self.num_envs = int(num_envs)
        self.headless = bool(headless)
        self.no_video = bool(no_video)
        self.train_config = load_train_config(train_config_path)
        self.robot_config = load_robot_config(robot_config_path, require_assets=False)
        task_id = os.environ.get("EGG_WAFFLE_ISAAC_TASK") or str(self.train_config["isaac"]["task_id"])
        self._app_launcher = AppLauncher(
            {"headless": self.headless, "enable_cameras": not self.no_video}
        )
        self._app = self._app_launcher.app
        try:
            self.env = gym.make(
                task_id,
                num_envs=self.num_envs,
                seed=int(seed),
                skill=skill_id,
                headless=self.headless,
                no_video=self.no_video,
                scene_usd=str(self.train_config["isaac"]["scene_usd"]),
                robot_urdf=str(self.train_config["isaac"]["robot_urdf"]),
                default_station=str(self.train_config["isaac"].get("default_station", "E1")),
                domain_randomization=self.train_config.get("domain_randomization", {}),
                curriculum=self.train_config.get("curriculum", {}),
            )
        except Exception as exc:
            raise IsaacBackendError(
                f"failed to create Isaac task {task_id!r}; register the G1-D lab_shop task first: {exc}"
            ) from exc
        self.histories = np.stack([spec.zero_history() for _ in range(self.num_envs)]).astype(np.float32)
        self.obs = np.zeros((self.num_envs, spec.OBS_DIM), dtype=np.float32)
        self._priv = np.zeros((self.num_envs, spec.CRITIC_PRIVILEGED_DIM), dtype=np.float32)
        self.gravity_enabled = False
        self.clean_reset_force_n: float | None = None
        self._reset_all(seed=seed)

    def _reset_all(self, *, seed: int | None = None) -> None:
        out = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        obs, info = (out if isinstance(out, tuple) else (out, {}))
        self.obs = _obs_array(obs).reshape(self.num_envs, spec.OBS_DIM)
        first = _first_info(info)
        if "gravity_enabled" not in first:
            raise IsaacBackendError("Isaac task info missing gravity_enabled; refusing unverified gravity")
        self.gravity_enabled = bool(first["gravity_enabled"])
        if not self.gravity_enabled:
            raise IsaacBackendError("Isaac task reports gravity_enabled=False")
        if "clean_reset_force_n" not in first:
            raise IsaacBackendError("Isaac task info missing clean_reset_force_n; cannot verify Clean Reset")
        self.clean_reset_force_n = float(first["clean_reset_force_n"])
        if not self.clean_reset_force_n < 1.0:
            raise IsaacBackendError(
                f"Clean Reset failed: |f_ee|={self.clean_reset_force_n:.3f} N >= 1.0 N"
            )
        self.histories[:] = 0.0
        self._priv = self._privileged_from(info)

    def reset(self, seed: int | None = None) -> None:
        self._reset_all(seed=seed)

    def settle(self, steps: int = 20) -> None:
        """Run physics-only settle steps without issuing a policy action."""
        for _ in range(int(steps)):
            if hasattr(self.env, "sim") and hasattr(self.env.sim, "step"):
                self.env.sim.step(render=not self.no_video)
            else:
                self.env.step(np.zeros((self.num_envs, spec.ACTION_DIM), dtype=np.float32))

    @property
    def current_obs(self) -> np.ndarray:
        return self.obs.copy()

    @property
    def current_history(self) -> np.ndarray:
        return self.histories.copy()

    @property
    def current_privileged(self) -> np.ndarray:
        return self._priv.copy()

    def _privileged_from(self, info: Any) -> np.ndarray:
        first = _first_info(info)
        raw = first.get("privileged")
        if raw is None:
            return np.zeros((self.num_envs, spec.CRITIC_PRIVILEGED_DIM), dtype=np.float32)
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.repeat(arr[None, :], self.num_envs, axis=0)
        if arr.shape != (self.num_envs, spec.CRITIC_PRIVILEGED_DIM):
            raise IsaacBackendError(
                f"privileged state shape {arr.shape}, expected {(self.num_envs, spec.CRITIC_PRIVILEGED_DIM)}"
            )
        return arr

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        a = np.asarray(actions, dtype=np.float32)
        if a.shape != (self.num_envs, spec.ACTION_DIM):
            raise IsaacBackendError(f"actions must be {(self.num_envs, spec.ACTION_DIM)}, got {a.shape}")
        out = self.env.step(a)
        if not isinstance(out, tuple) or len(out) < 5:
            raise IsaacBackendError("Isaac env.step must return (obs, reward, terminated, truncated, info)")
        obs, rewards, terminated, truncated, info = out
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        terminated = np.asarray(terminated, dtype=bool).reshape(-1)
        truncated = np.asarray(truncated, dtype=bool).reshape(-1)
        dones = (terminated | truncated).astype(np.float32)
        new_obs = _obs_array(obs).reshape(self.num_envs, spec.OBS_DIM)
        for idx in range(self.num_envs):
            self.histories[idx] = spec.append_history(
                self.histories[idx],
                spec.make_history_step(
                    new_obs[idx, :spec.NUM_JOINTS],
                    np.zeros(spec.NUM_JOINTS),
                    a[idx],
                    np.zeros(6),
                ),
            )
        self.obs = new_obs
        self._priv = self._privileged_from(info)
        infos = info if isinstance(info, list) else [info] * self.num_envs
        if dones.any():
            # The rollout buffer captured pre-step frames. Reset the vector env
            # after the step; the next rollout starts from fresh histories.
            reset = self.env.reset()
            reset_obs, reset_info = reset if isinstance(reset, tuple) else (reset, {})
            self.obs = _obs_array(reset_obs).reshape(self.num_envs, spec.OBS_DIM)
            self.histories[:] = 0.0
            first = _first_info(reset_info)
            if not bool(first.get("gravity_enabled", self.gravity_enabled)):
                raise IsaacBackendError("gravity disabled after Isaac reset")
            if float(first.get("clean_reset_force_n", 1e9)) >= 1.0:
                raise IsaacBackendError("Clean Reset failed after terminal step")
        return self.obs.copy(), rewards, dones, infos

    def close(self) -> None:
        try:
            self.env.close()
        finally:
            try:
                self._app.close()
            except Exception:
                pass

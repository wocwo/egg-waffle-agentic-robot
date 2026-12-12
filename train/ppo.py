"""PPO rollout storage and a bounded squashed Gaussian.

The rollout buffer is deliberately step-before: observations/history/privileged
state are captured *before* ``env.step``. This prevents the classic off-by-one
where a reset observation is paired with a pre-reset action/log-prob.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:  # optional for CPU-only CI
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


@dataclass
class RolloutStep:
    obs: np.ndarray
    history: np.ndarray
    privileged: np.ndarray
    action: np.ndarray
    logp: np.ndarray | float
    value: np.ndarray | float
    reward: np.ndarray | None = None
    done: np.ndarray | None = None


class RolloutBuffer:
    """Columnar, explicit step-before buffer."""

    def __init__(self, num_envs: int) -> None:
        self.num_envs = int(num_envs)
        self.steps: list[RolloutStep] = []
        self._open: RolloutStep | None = None

    def add_pre_step(
        self,
        obs: np.ndarray,
        history: np.ndarray,
        privileged: np.ndarray,
        action: np.ndarray,
        logp: np.ndarray | float,
        value: np.ndarray | float,
    ) -> None:
        if self._open is not None:
            raise RuntimeError("add_post_step must close the current vector step first")
        obs_arr = np.asarray(obs, dtype=np.float32).copy()
        if obs_arr.shape[0] != self.num_envs:
            raise ValueError(f"obs first dimension must be {self.num_envs}, got {obs_arr.shape}")
        self._open = RolloutStep(
            obs=obs_arr,
            history=np.asarray(history, dtype=np.float32).copy(),
            privileged=np.asarray(privileged, dtype=np.float32).copy(),
            action=np.asarray(action, dtype=np.float32).copy(),
            logp=np.asarray(logp, dtype=np.float32).copy(),
            value=np.asarray(value, dtype=np.float32).copy(),
        )

    def add_post_step(self, rewards: np.ndarray, dones: np.ndarray) -> None:
        if self._open is None:
            raise RuntimeError("add_pre_step must be called before add_post_step")
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        dones = np.asarray(dones, dtype=np.float32).reshape(-1)
        if rewards.size != self.num_envs or dones.size != self.num_envs:
            raise ValueError("rewards/dones must match num_envs")
        self._open.reward = rewards.copy()
        self._open.done = dones.astype(np.float32)
        self.steps.append(self._open)
        self._open = None

    def arrays(self) -> dict[str, np.ndarray]:
        if self._open is not None:
            raise RuntimeError("cannot export a partially open rollout")
        if not self.steps:
            raise RuntimeError("empty rollout")
        return {
            "obs": np.stack([s.obs for s in self.steps]),
            "history": np.stack([s.history for s in self.steps]),
            "privileged": np.stack([s.privileged for s in self.steps]),
            "action": np.stack([s.action for s in self.steps]),
            "logp": np.asarray([s.logp for s in self.steps], dtype=np.float32),
            "value": np.asarray([s.value for s in self.steps], dtype=np.float32),
            "reward": np.stack([s.reward for s in self.steps]).astype(np.float32),
            "done": np.stack([s.done for s in self.steps]).astype(np.float32),
        }

    def clear(self) -> None:
        self.steps.clear()
        self._open = None


if TORCH_AVAILABLE:  # pragma: no cover - GPU path

    class SquashedNormal:
        """Tanh-squashed Normal with exact change-of-variables log-prob."""

        def __init__(self, base: Any, low: Any, high: Any) -> None:
            self.base = base
            self.low = torch.as_tensor(low, dtype=torch.float32, device=base.mean.device)
            self.high = torch.as_tensor(high, dtype=torch.float32, device=base.mean.device)
            self.mid = (self.high + self.low) / 2.0
            self.scale = (self.high - self.low) / 2.0

        def rsample(self) -> Any:
            return torch.tanh(self.base.rsample()) * self.scale + self.mid

        def sample(self) -> Any:
            return torch.tanh(self.base.sample()) * self.scale + self.mid

        @property
        def mean(self) -> Any:
            return torch.tanh(self.base.mean) * self.scale + self.mid

        def log_prob(self, action: Any) -> Any:
            y = ((action - self.mid) / self.scale).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            x = torch.atanh(y)
            log_det = torch.log(1.0 - y.pow(2) + 1e-6) + torch.log(self.scale)
            return self.base.log_prob(x) - log_det

        def entropy(self) -> Any:
            return self.base.entropy()

else:  # pragma: no cover
    SquashedNormal = None  # type: ignore[assignment]

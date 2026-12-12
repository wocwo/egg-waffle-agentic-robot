"""Asymmetric actor-critic / RMA policy definitions and ONNX export.

Local CPU CI uses the NumPy actor (no PyTorch dependency). Remote GPU training
uses the optional PyTorch actor-critic with a GRU history encoder and a critic
that additionally consumes privileged physics. Both export the same ONNX
interface: ``obs[ B, 72 ] + history[ B, 16, 63 ] -> action[ B, 19 ]``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hal import spec

try:  # optional; local CPU CI never needs torch
    import torch
    from torch import nn

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


@dataclass
class RMAConfig:
    skill_id: str
    obs_dim: int = spec.OBS_DIM
    hist_dim: int = spec.HIST_DIM
    hist_len: int = spec.HISTORY_LEN
    action_dim: int = spec.ACTION_DIM
    hidden_dim: int = 128
    latent_dim: int = 64
    privileged_dim: int = spec.CRITIC_PRIVILEGED_DIM
    seed: int = 0


def _skill_seed(skill_id: str, seed: int) -> int:
    digest = hashlib.sha256(skill_id.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) + int(seed)) % (2**31 - 1)


class NumpyRMAActor:
    """Small deterministic actor used for CPU export and ONNX parity tests."""

    def __init__(self, config: RMAConfig) -> None:
        self.config = config
        if config.skill_id not in spec.SKILL_IDS:
            raise ValueError(f"unknown skill_id {config.skill_id!r}; expected one of {spec.SKILL_IDS}")
        rng = np.random.default_rng(_skill_seed(config.skill_id, config.seed))
        in_dim = config.obs_dim + config.hist_len * config.hist_dim
        h = config.hidden_dim
        self.W1 = (rng.standard_normal((in_dim, h)) * math.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(h, dtype=np.float32)
        self.W2 = (rng.standard_normal((h, h)) * math.sqrt(1.0 / h)).astype(np.float32)
        self.b2 = np.zeros(h, dtype=np.float32)
        self.W3 = (rng.standard_normal((h, config.action_dim)) * math.sqrt(0.5 / h)).astype(np.float32)
        self.b3 = np.zeros(config.action_dim, dtype=np.float32)
        self._last_latent: np.ndarray | None = None
        self._last_raw: np.ndarray | None = None

    def features(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        obs = spec.validate_observation(obs)
        hist = spec.validate_history(history)
        x = np.concatenate([obs.reshape(-1), hist.reshape(-1)]).astype(np.float32)
        # Apple Accelerate emits spurious divide/overflow flags on some matmuls;
        # only the explicit isfinite checks below are authoritative.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            h1 = np.tanh(x @ self.W1 + self.b1)
            h2 = np.tanh(h1 @ self.W2 + self.b2)
            raw = np.tanh(h2 @ self.W3 + self.b3)
        if not (np.isfinite(h2).all() and np.isfinite(raw).all()):
            raise FloatingPointError("RMA actor produced non-finite activations")
        self._last_latent = h2
        self._last_raw = raw
        return h2

    @property
    def last_latent(self) -> np.ndarray | None:
        return None if self._last_latent is None else self._last_latent.copy()

    def forward(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        self.features(obs, history)
        return (self._last_raw * spec.ACTION_SCALE + spec.ACTION_MID).astype(np.float32)

    __call__ = forward

    def critic_value(self, obs: np.ndarray, history: np.ndarray, privileged: np.ndarray) -> float:
        priv = np.asarray(privileged, dtype=np.float32).reshape(-1)
        if priv.size != self.config.privileged_dim:
            raise ValueError(f"privileged state must have {self.config.privileged_dim} values")
        latent = self.features(obs, history)
        # Deterministic asymmetric critic projection (training uses a learned head).
        weights = np.linspace(-0.5, 0.5, priv.size, dtype=np.float32)
        return float(np.tanh(latent[: priv.size] @ weights + 0.1 * priv.sum()))

    def export_onnx(self, path: str | Path) -> Path:
        """Export a self-contained actor with metadata; no external data files."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        c = self.config
        in_dim = c.obs_dim + c.hist_len * c.hist_dim
        initializers = [
            numpy_helper.from_array(self.W1.astype(np.float32), "W1"),
            numpy_helper.from_array(self.b1.astype(np.float32), "b1"),
            numpy_helper.from_array(self.W2.astype(np.float32), "W2"),
            numpy_helper.from_array(self.b2.astype(np.float32), "b2"),
            numpy_helper.from_array(self.W3.astype(np.float32), "W3"),
            numpy_helper.from_array(self.b3.astype(np.float32), "b3"),
            numpy_helper.from_array(spec.ACTION_SCALE.astype(np.float32), "action_scale"),
            numpy_helper.from_array(spec.ACTION_MID.astype(np.float32), "action_mid"),
        ]
        nodes = [
            helper.make_node("Flatten", ["history"], ["history_flat"], axis=1),
            helper.make_node("Concat", ["obs", "history_flat"], ["x"], axis=1),
            helper.make_node("MatMul", ["x", "W1"], ["mm1"]),
            helper.make_node("Add", ["mm1", "b1"], ["z1"]),
            helper.make_node("Tanh", ["z1"], ["h1"]),
            helper.make_node("MatMul", ["h1", "W2"], ["mm2"]),
            helper.make_node("Add", ["mm2", "b2"], ["z2"]),
            helper.make_node("Tanh", ["z2"], ["h2"]),
            helper.make_node("MatMul", ["h2", "W3"], ["mm3"]),
            helper.make_node("Add", ["mm3", "b3"], ["raw"]),
            helper.make_node("Tanh", ["raw"], ["tanh_action"]),
            helper.make_node("Mul", ["tanh_action", "action_scale"], ["scaled"]),
            helper.make_node("Add", ["scaled", "action_mid"], ["action"]),
        ]
        graph = helper.make_graph(
            nodes,
            f"rma_actor_{c.skill_id.replace(':', '_').replace('-', '_')}",
            [
                helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", c.obs_dim]),
                helper.make_tensor_value_info(
                    "history", TensorProto.FLOAT, ["batch", c.hist_len, c.hist_dim]
                ),
            ],
            [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", c.action_dim])],
            initializer=initializers,
            value_info=[
                helper.make_tensor_value_info("history_flat", TensorProto.FLOAT, ["batch", in_dim - c.obs_dim])
            ],
        )
        model = helper.make_model(
            graph,
            producer_name="egg-waffle-rma",
            opset_imports=[helper.make_opsetid("", 17)],
        )
        model.ir_version = 8
        meta = {
            "skill_id": c.skill_id,
            "contract_version": spec.CONTRACT_VERSION,
            "contract_fingerprint": spec.contract_fingerprint(),
            "obs_dim": str(c.obs_dim),
            "history_shape": json.dumps(list(spec.HISTORY_SHAPE)),
            "action_dim": str(c.action_dim),
            "action_low": json.dumps(spec.ACTION_LOW.tolist()),
            "action_high": json.dumps(spec.ACTION_HIGH.tolist()),
            "policy_type": "asymmetric_rma_actor",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        for key, value in meta.items():
            entry = model.metadata_props.add()
            entry.key = str(key)
            entry.value = str(value)
        onnx.checker.check_model(model)
        onnx.save(model, str(out))
        meta_path = out.with_name("policy_meta.json")
        self.policy_meta().to_json(meta_path)
        return out

    def policy_meta(self) -> "PolicyMeta":
        return PolicyMeta(
            skill_id=self.config.skill_id,
            contract_version=spec.CONTRACT_VERSION,
            contract_fingerprint=spec.contract_fingerprint(),
            obs_dim=self.config.obs_dim,
            history_shape=list(spec.HISTORY_SHAPE),
            action_dim=self.config.action_dim,
            action_low=spec.ACTION_LOW.tolist(),
            action_high=spec.ACTION_HIGH.tolist(),
            policy_type="asymmetric_rma_actor",
            backend="numpy",
        )


@dataclass
class PolicyMeta:
    skill_id: str
    contract_version: str
    contract_fingerprint: str
    obs_dim: int
    history_shape: list[int]
    action_dim: int
    action_low: list[float]
    action_high: list[float]
    policy_type: str
    backend: str = "unknown"
    training: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


def build_policy(skill_id: str, *, seed: int = 0, hidden_dim: int = 128) -> NumpyRMAActor:
    """Build a deterministic CPU RMA actor for any of the five skills."""
    return NumpyRMAActor(RMAConfig(skill_id=skill_id, seed=seed, hidden_dim=hidden_dim))


if TORCH_AVAILABLE:  # pragma: no cover - GPU training path

    class ActorCriticRMA(nn.Module):
        """Asymmetric PPO network: actor sees history, critic gets privileged physics."""

        def __init__(self, config: RMAConfig) -> None:
            super().__init__()
            self.config = config
            self.obs_encoder = nn.Sequential(
                nn.Linear(config.obs_dim, config.hidden_dim),
                nn.Tanh(),
                nn.Linear(config.hidden_dim, config.latent_dim),
                nn.Tanh(),
            )
            self.history_encoder = nn.GRU(
                input_size=config.hist_dim,
                hidden_size=config.latent_dim,
                num_layers=1,
                batch_first=True,
            )
            self.actor = nn.Sequential(
                nn.Linear(config.latent_dim * 2, config.hidden_dim),
                nn.Tanh(),
                nn.Linear(config.hidden_dim, config.action_dim),
            )
            self.critic = nn.Sequential(
                nn.Linear(config.latent_dim * 2 + config.privileged_dim, config.hidden_dim),
                nn.Tanh(),
                nn.Linear(config.hidden_dim, 1),
            )
            self.log_std = nn.Parameter(torch.zeros(config.action_dim))

        def encode(self, obs: "torch.Tensor", history: "torch.Tensor") -> "torch.Tensor":
            obs_feat = self.obs_encoder(obs)
            _, hidden = self.history_encoder(history)
            hist_feat = hidden[-1]
            return torch.cat([obs_feat, hist_feat], dim=-1)

        def act(self, obs: "torch.Tensor", history: "torch.Tensor") -> "torch.Tensor":
            raw = torch.tanh(self.actor(self.encode(obs, history)))
            return raw * torch.as_tensor(spec.ACTION_SCALE, device=raw.device) + torch.as_tensor(
                spec.ACTION_MID, device=raw.device
            )

        def value(self, obs: "torch.Tensor", history: "torch.Tensor", privileged: "torch.Tensor") -> "torch.Tensor":
            feat = self.encode(obs, history)
            return self.critic(torch.cat([feat, privileged], dim=-1)).squeeze(-1)

        def forward(self, obs: "torch.Tensor", history: "torch.Tensor") -> "torch.Tensor":
            return self.act(obs, history)

    def build_torch_policy(skill_id: str, seed: int = 0) -> "ActorCriticRMA":
        torch.manual_seed(_skill_seed(skill_id, seed))
        return ActorCriticRMA(RMAConfig(skill_id=skill_id, seed=seed))

    def export_torch_onnx(
        model: "ActorCriticRMA",
        path: str | Path,
        *,
        opset: int = 17,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.eval()
        dummy_obs = torch.zeros(1, spec.OBS_DIM)
        dummy_hist = torch.zeros(1, spec.HISTORY_LEN, spec.HIST_DIM)
        torch.onnx.export(
            model,
            (dummy_obs, dummy_hist),
            str(path),
            input_names=["obs", "history"],
            output_names=["action"],
            dynamic_axes={
                "obs": {0: "batch"},
                "history": {0: "batch"},
                "action": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
        import onnx

        onnx.checker.check_model(onnx.load(str(path)))
        meta = PolicyMeta(
            skill_id=model.config.skill_id,
            contract_version=spec.CONTRACT_VERSION,
            contract_fingerprint=spec.contract_fingerprint(),
            obs_dim=spec.OBS_DIM,
            history_shape=list(spec.HISTORY_SHAPE),
            action_dim=spec.ACTION_DIM,
            action_low=spec.ACTION_LOW.tolist(),
            action_high=spec.ACTION_HIGH.tolist(),
            policy_type="asymmetric_rma_actor",
            backend="torch",
        )
        meta.to_json(path.with_name("policy_meta.json"))
        return path

else:  # pragma: no cover - CPU-only CI
    ActorCriticRMA = None  # type: ignore[assignment,misc]

    def build_torch_policy(skill_id: str, seed: int = 0):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required for GPU training; install requirements-gpu.txt")

    def export_torch_onnx(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("PyTorch is required for ONNX export; use NumpyRMAActor.export_onnx on CPU")

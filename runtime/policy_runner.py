"""Pure ONNXRuntime policy inference. Zero training-framework imports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hal import spec


class PolicyLoadError(RuntimeError):
    pass


class PolicyRunner:
    """Load and execute an exported RMA actor on CPU/GPU providers.

    The class must remain importable with only numpy + onnxruntime installed.
    Do not import torch, Isaac Lab, ManiSkill or train.* here.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        strict_contract: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise PolicyLoadError(f"ONNX policy not found: {self.model_path}")
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - install issue
            raise PolicyLoadError("onnxruntime is required for deployment inference") from exc

        available = set(ort.get_available_providers())
        requested = list(providers) if providers else ["CPUExecutionProvider"]
        if "CPUExecutionProvider" not in requested:
            requested.append("CPUExecutionProvider")
        usable = [p for p in requested if p in available]
        if not usable:
            raise PolicyLoadError(f"none of the requested providers are available: {requested}")
        self.providers = usable
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=usable)
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.output_names = [item.name for item in self.session.get_outputs()]
        if not {"obs", "history"}.issubset(self.input_names):
            raise PolicyLoadError(f"model inputs must include obs/history, got {sorted(self.input_names)}")
        if "action" not in self.output_names:
            raise PolicyLoadError(f"model output must include action, got {self.output_names}")
        self.meta = self._read_meta(strict_contract=strict_contract)
        self.policy_id = str(self.meta.get("skill_id", self.model_path.stem))

    def _read_meta(self, *, strict_contract: bool) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        sidecar = self.model_path.with_name("policy_meta.json")
        if sidecar.exists():
            meta.update(json.loads(sidecar.read_text(encoding="utf-8")))
        try:
            raw = self.session.get_modelmeta().custom_metadata_map
            if raw:
                meta.update(dict(raw))
        except Exception:
            raw = {}
        if strict_contract and meta:
            fingerprint = str(meta.get("contract_fingerprint", ""))
            if fingerprint and fingerprint != spec.contract_fingerprint():
                raise PolicyLoadError(
                    "policy contract fingerprint mismatch: "
                    f"model={fingerprint} runtime={spec.contract_fingerprint()}"
                )
        return meta

    def _run_batch(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        obs = spec.validate_observation(obs) if obs.ndim == 1 else obs
        history = spec.validate_history(history) if history.ndim == 2 else history
        if obs.ndim != 2 or obs.shape[0] != history.shape[0]:
            raise ValueError(f"batch mismatch: obs {obs.shape}, history {history.shape}")
        inputs = {
            "obs": np.asarray(obs, dtype=np.float32),
            "history": np.asarray(history, dtype=np.float32),
        }
        try:
            action = self.session.run(["action"], inputs)[0]
        except Exception as exc:
            raise PolicyLoadError(f"ONNX inference failed: {exc}") from exc
        action = np.asarray(action, dtype=np.float32)
        if not np.isfinite(action).all():
            raise PolicyLoadError("policy produced NaN/Inf; refusing to command hardware")
        return np.stack([spec.clip_action(row) for row in action], axis=0)

    def run(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        obs_arr = spec.validate_observation(obs)
        hist_arr = spec.validate_history(history)
        return self._run_batch(obs_arr[None, :], hist_arr[None, :])[0]

    def run_batch(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32)
        hist_arr = np.asarray(history, dtype=np.float32)
        if obs_arr.ndim != 2 or obs_arr.shape[1] != spec.OBS_DIM:
            raise ValueError(f"batched obs must be [B,{spec.OBS_DIM}], got {obs_arr.shape}")
        if hist_arr.shape != (obs_arr.shape[0], *spec.HISTORY_SHAPE):
            raise ValueError(f"batched history must be [B,{spec.HISTORY_SHAPE}], got {hist_arr.shape}")
        return self._run_batch(obs_arr, hist_arr)

    def __call__(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        return self.run(obs, history)

    @property
    def contract_fingerprint(self) -> str:
        return str(self.meta.get("contract_fingerprint", "unknown"))

    def __repr__(self) -> str:
        return (
            f"PolicyRunner(policy={self.policy_id!r}, providers={self.providers}, "
            f"contract={self.contract_fingerprint!r})"
        )

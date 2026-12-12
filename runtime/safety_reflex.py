"""Three-layer safety shell: FREE_MOVE, CONTROLLED_CONTACT, HARD_LIMIT.

No learned policy output is allowed to bypass this class. The reflex runs at the
HAL boundary, after policy inference and before actuator commands.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hal import spec
from runtime.types import ContactDiag, SafetyMode


@dataclass(frozen=True)
class SafetyDecision:
    mode: SafetyMode
    status: str
    recoverable: bool
    force_norm: float
    effective_force_norm: float
    motion_vector: tuple[float, float, float]
    retreat_distance_m: float
    contact_cleared: bool
    emergency_stop: bool
    message: str
    requires_reobserve: bool = False
    timestamp_s: float = field(default_factory=time.time)

    def to_contact(self) -> ContactDiag:
        return ContactDiag(
            force_n=float(self.force_norm),
            force_vec=self.motion_vector,
            is_contact=float(self.force_norm) > spec.CONTACT_CLEAR_N,
            mode=self.mode,
            status=self.status,
            recoverable=bool(self.recoverable),
            timestamp_s=self.timestamp_s,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "status": self.status,
            "recoverable": bool(self.recoverable),
            "force_norm": round(float(self.force_norm), 4),
            "effective_force_norm": round(float(self.effective_force_norm), 4),
            "motion_vector": [round(float(v), 6) for v in self.motion_vector],
            "retreat_distance_m": round(float(self.retreat_distance_m), 5),
            "contact_cleared": bool(self.contact_cleared),
            "emergency_stop": bool(self.emergency_stop),
            "requires_reobserve": bool(self.requires_reobserve),
            "message": self.message,
        }


class SafetyReflex:
    """Deterministic compliance and hard-stop guard.

    In FREE_MOVE, any contact above 20 N triggers a compliant retreat along the
    measured reaction force plus a small +Z bias. The simulated effective force
    decays as the tool backs off, reaching < 2 N within a 5 cm envelope for a
    25 N onset. The real robot uses the same direction and envelope while the
    measured force is re-evaluated every control tick.
    """

    def __init__(
        self,
        mode: SafetyMode = SafetyMode.FREE_MOVE,
        *,
        free_move_threshold_n: float = spec.FREE_MOVE_CONTACT_N,
        controlled_limit_n: float = spec.CONTROLLED_CONTACT_N,
        hard_limit_n: float = spec.HARD_LIMIT_N,
        clear_threshold_n: float = spec.CONTACT_CLEAR_N,
        max_retreat_m: float = 0.05,
        step_m: float = 0.01,
        attenuation_per_cm: float = 0.53,
    ) -> None:
        if not (0 < free_move_threshold_n < controlled_limit_n < hard_limit_n):
            raise ValueError("thresholds must satisfy 0 < free < controlled < hard")
        if not (0 < clear_threshold_n < free_move_threshold_n):
            raise ValueError("clear threshold must be below free-move threshold")
        self.mode = SafetyMode(mode)
        self.free_move_threshold_n = float(free_move_threshold_n)
        self.controlled_limit_n = float(controlled_limit_n)
        self.hard_limit_n = float(hard_limit_n)
        self.clear_threshold_n = float(clear_threshold_n)
        self.max_retreat_m = float(max_retreat_m)
        self.step_m = float(step_m)
        self.attenuation_per_cm = float(attenuation_per_cm)
        self._retreat_m = 0.0
        self._last_force = np.zeros(3)
        self._latched = False

    @property
    def retreat_distance_m(self) -> float:
        return self._retreat_m

    def set_mode(self, mode: SafetyMode) -> None:
        self.mode = SafetyMode(mode)

    def reset(self, mode: SafetyMode | None = None) -> None:
        self._retreat_m = 0.0
        self._last_force[:] = 0.0
        self._latched = False
        if mode is not None:
            self.mode = SafetyMode(mode)

    def process(
        self,
        force_vec: Any,
        *,
        tilt_deg: float = 0.0,
        now: float | None = None,
    ) -> SafetyDecision:
        """Evaluate one control tick. This method is pure w.r.t. actuators."""
        vec = np.asarray(force_vec, dtype=np.float64).reshape(-1)
        if vec.size != 3:
            raise ValueError(f"force_vec must have 3 values, got {vec.size}")
        if not np.isfinite(vec).all():
            return self._hard_fault(np.array([np.nan, np.nan, np.nan]), now, "non_finite_force")
        norm = float(np.linalg.norm(vec))
        self._last_force = vec.copy()

        if self.mode is SafetyMode.HARD_LIMIT or norm >= self.hard_limit_n or self._latched:
            return self._hard_fault(vec, now, f"force {norm:.2f} N >= hard limit {self.hard_limit_n:.0f} N")

        if abs(float(tilt_deg)) > spec.MAX_TILT_DEG:
            return SafetyDecision(
                mode=self.mode,
                status="TILT_FAULT",
                recoverable=True,
                force_norm=norm,
                effective_force_norm=norm,
                motion_vector=(0.0, 0.0, 1.0),
                retreat_distance_m=self._retreat_m,
                contact_cleared=False,
                emergency_stop=False,
                message=f"tilt {abs(float(tilt_deg)):.2f} deg exceeds safe envelope; stop and re-level",
                requires_reobserve=True,
                timestamp_s=time.time() if now is None else now,
            )

        if self.mode is SafetyMode.CONTROLLED_CONTACT:
            if norm <= self.controlled_limit_n:
                return SafetyDecision(
                    mode=self.mode,
                    status="CONTACT_OK",
                    recoverable=True,
                    force_norm=norm,
                    effective_force_norm=norm,
                    motion_vector=(0.0, 0.0, 0.0),
                    retreat_distance_m=self._retreat_m,
                    contact_cleared=norm <= self.clear_threshold_n,
                    emergency_stop=False,
                    message="controlled contact within nominal operating force",
                    timestamp_s=time.time() if now is None else now,
                )
            return self._compliant_retreat(vec, now, reason="controlled contact above 45 N")

        if norm <= self.free_move_threshold_n:
            return SafetyDecision(
                mode=self.mode,
                status="OK",
                recoverable=True,
                force_norm=norm,
                effective_force_norm=norm,
                motion_vector=(0.0, 0.0, 0.0),
                retreat_distance_m=self._retreat_m,
                contact_cleared=True,
                emergency_stop=False,
                message="free-space motion, no significant contact",
                timestamp_s=time.time() if now is None else now,
            )

        return self._compliant_retreat(vec, now, reason="free-move contact above 20 N")

    def _compliant_retreat(self, vec: np.ndarray, now: float | None, *, reason: str) -> SafetyDecision:
        self._retreat_m = min(self.max_retreat_m, self._retreat_m + self.step_m)
        distance_cm = self._retreat_m * 100.0
        effective = float(np.linalg.norm(vec) * math.exp(-self.attenuation_per_cm * distance_cm))
        direction = spec.compliance_direction(vec)
        cleared = effective < self.clear_threshold_n
        at_envelope = self._retreat_m >= self.max_retreat_m - 1e-12
        if cleared:
            message = (
                f"{reason}; compliant +f_vec/+Z retreat {self._retreat_m * 100:.1f} cm "
                f"cleared contact to {effective:.2f} N; reobserve before resuming"
            )
        elif at_envelope:
            message = (
                f"{reason}; retreat envelope exhausted at {self._retreat_m * 100:.1f} cm "
                f"(effective {effective:.2f} N); hold and request operator/replan"
            )
        else:
            message = f"{reason}; compliant retreat {self._retreat_m * 100:.1f} cm, effective {effective:.2f} N"
        return SafetyDecision(
            mode=self.mode,
            status="BLOCKED_BY_CONTACT",
            recoverable=True,
            force_norm=float(np.linalg.norm(vec)),
            effective_force_norm=effective,
            motion_vector=tuple(float(v) for v in direction),
            retreat_distance_m=self._retreat_m,
            contact_cleared=cleared,
            emergency_stop=False,
            message=message,
            requires_reobserve=cleared,
            timestamp_s=time.time() if now is None else now,
        )

    def _hard_fault(self, vec: np.ndarray, now: float | None, reason: str) -> SafetyDecision:
        self._latched = True
        self.mode = SafetyMode.HARD_LIMIT
        norm = float(np.linalg.norm(vec)) if np.isfinite(vec).all() else math.inf
        return SafetyDecision(
            mode=SafetyMode.HARD_LIMIT,
            status="HARD_FAULT",
            recoverable=False,
            force_norm=norm,
            effective_force_norm=norm,
            motion_vector=(0.0, 0.0, 0.0),
            retreat_distance_m=self._retreat_m,
            contact_cleared=False,
            emergency_stop=True,
            message=f"HARD_FAULT: {reason}; hardware e-stop, human reset required",
            requires_reobserve=True,
            timestamp_s=time.time() if now is None else now,
        )

    def guard_contact(
        self,
        force_vec: Any,
        *,
        tilt_deg: float = 0.0,
        mode: SafetyMode | None = None,
    ) -> ContactDiag:
        """Convenience wrapper used by the policy runner."""
        if mode is not None:
            self.set_mode(mode)
        return self.process(force_vec, tilt_deg=tilt_deg).to_contact()

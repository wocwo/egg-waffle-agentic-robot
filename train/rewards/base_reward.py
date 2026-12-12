"""Four-layer reward base for every skill.

R = R_progress (PBRS + ManiSkill stage gate)
  + R_milestone
  - R_safety (tilt/force/internal force/iron displacement)
  - R_smooth (action delta + 5% joint-limit soft wall)

Progress is potential-based: F = gamma * phi(s') - phi(s), so it cannot be
gamed by reward farming.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from hal import spec


@dataclass
class RewardConfig:
    gamma: float = 0.99
    progress_weight: float = 1.0
    milestone_weight: float = 5.0
    safety_weight: float = 2.0
    smooth_weight: float = 0.05
    force_limit_n: float = spec.CONTROLLED_CONTACT_N
    hard_force_limit_n: float = spec.HARD_LIMIT_N
    tilt_limit_deg: float = spec.MAX_TILT_DEG
    internal_force_limit_n: float = 25.0
    iron_displacement_limit_m: float = 0.01
    action_delta_limit: float = 0.35
    joint_soft_wall_fraction: float = 0.05
    early_stop_penalty: float = 50.0
    illegal_contact_penalty: float = 10.0


@dataclass
class RewardBreakdown:
    total: float = 0.0
    progress: float = 0.0
    milestone: float = 0.0
    safety: float = 0.0
    smooth: float = 0.0
    terms: dict[str, float] = field(default_factory=dict)
    early_stop: bool = False

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["total"] = round(float(self.total), 6)
        return out


class BaseReward:
    """Extensible reward. Subclasses override layer methods, not composition."""

    config: RewardConfig = RewardConfig()
    skill_id: str = "base"

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or self.config
        self._prev_potential: float | None = None
        self._prev_action: np.ndarray | None = None
        self._milestone_awarded = False
        self._gate_bonus_paid = False

    def reset(self, initial_info: dict[str, Any] | None = None) -> None:
        self._prev_potential = self.potential(initial_info or {})
        self._prev_action = None
        self._milestone_awarded = False
        self._gate_bonus_paid = False

    # ------------------------------------------------------------------
    # Layer 1: progress
    # ------------------------------------------------------------------
    def potential(self, info: dict[str, Any]) -> float:
        stage = float(info.get("stage_index", 0.0))
        stage_progress = float(np.clip(info.get("stage_progress", 0.0), 0.0, 1.0))
        distance = float(info.get("goal_distance", 1.0))
        return 2.0 * stage + stage_progress - 0.5 * max(0.0, distance)

    def r_progress(self, info: dict[str, Any]) -> tuple[float, dict[str, float]]:
        current = self.potential(info)
        if self._prev_potential is None:
            self._prev_potential = current
        shaped = self.config.gamma * current - self._prev_potential
        self._prev_potential = current
        terms = {"pbars": shaped}
        gate = bool(info.get("stage_gate_passed", False))
        if gate and not self._gate_bonus_paid:
            terms["stage_gate_bonus"] = 0.25
            self._gate_bonus_paid = True
        return shaped + terms.get("stage_gate_bonus", 0.0), terms

    # ------------------------------------------------------------------
    # Layer 2: milestone
    # ------------------------------------------------------------------
    def r_milestone(self, info: dict[str, Any]) -> tuple[float, dict[str, float]]:
        if self._milestone_awarded:
            return 0.0, {}
        if bool(info.get("milestone", False)):
            self._milestone_awarded = True
            return 1.0, {"milestone": 1.0}
        if bool(info.get("success", False)):
            self._milestone_awarded = True
            return 1.0, {"success": 1.0}
        return 0.0, {}

    # ------------------------------------------------------------------
    # Layer 3: safety penalty
    # ------------------------------------------------------------------
    def r_safety(self, info: dict[str, Any]) -> tuple[float, dict[str, float], bool]:
        cfg = self.config
        terms: dict[str, float] = {}
        tilt = abs(float(info.get("tilt_deg", 0.0)))
        if tilt > cfg.tilt_limit_deg:
            terms["tilt_early_stop"] = cfg.early_stop_penalty
            return cfg.early_stop_penalty, terms, True
        force = abs(float(info.get("f_ee_n", 0.0)))
        if force > cfg.force_limit_n:
            scale = 2.0 if force > cfg.hard_force_limit_n else 1.0
            terms["force"] = cfg.illegal_contact_penalty * scale * (force - cfg.force_limit_n) / cfg.force_limit_n
        internal = abs(float(info.get("dual_arm_internal_force_n", 0.0)))
        if internal > cfg.internal_force_limit_n:
            terms["internal_force"] = (internal - cfg.internal_force_limit_n) / cfg.internal_force_limit_n
        iron_disp = abs(float(info.get("iron_displacement_m", 0.0)))
        if iron_disp > cfg.iron_displacement_limit_m:
            terms["iron_displacement"] = 5.0 * (iron_disp - cfg.iron_displacement_limit_m) / cfg.iron_displacement_limit_m
        radial = abs(float(info.get("radial_waste_force_n", 0.0)))
        if radial > 5.0:
            terms["radial_waste"] = 0.05 * (radial - 5.0)
        return sum(terms.values()), terms, False

    # ------------------------------------------------------------------
    # Layer 4: smoothness / joint soft wall
    # ------------------------------------------------------------------
    def r_smooth(self, action: np.ndarray, info: dict[str, Any]) -> tuple[float, dict[str, float]]:
        cfg = self.config
        terms: dict[str, float] = {}
        a = spec.clip_action(action)
        if self._prev_action is not None:
            delta = float(np.linalg.norm(a - self._prev_action))
            terms["action_delta"] = cfg.action_delta_limit * max(0.0, delta - cfg.action_delta_limit) ** 2
        self._prev_action = a.copy()
        q = np.asarray(info.get("joint_positions", np.zeros(spec.NUM_ARM_JOINTS)), dtype=np.float64)
        q_norm = np.abs(q) / (np.pi / 2.0)
        violation = np.maximum(0.0, q_norm - (1.0 - cfg.joint_soft_wall_fraction))
        if np.any(violation > 0):
            terms["joint_soft_wall"] = float(np.sum(violation**2))
        return sum(terms.values()), terms

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------
    def compute(
        self,
        prev_obs: np.ndarray,
        obs: np.ndarray,
        action: np.ndarray,
        info: dict[str, Any],
    ) -> RewardBreakdown:
        progress, p_terms = self.r_progress(info)
        milestone, m_terms = self.r_milestone(info)
        safety, s_terms, early_stop = self.r_safety(info)
        smooth, smooth_terms = self.r_smooth(action, info)
        total = (
            self.config.progress_weight * progress
            + self.config.milestone_weight * milestone
            - self.config.safety_weight * safety
            - self.config.smooth_weight * smooth
        )
        return RewardBreakdown(
            total=float(total),
            progress=float(progress),
            milestone=float(milestone),
            safety=float(safety),
            smooth=float(smooth),
            terms={**p_terms, **m_terms, **s_terms, **smooth_terms},
            early_stop=bool(early_stop),
        )

    def __call__(
        self,
        prev_obs: np.ndarray,
        obs: np.ndarray,
        action: np.ndarray,
        info: dict[str, Any],
    ) -> RewardBreakdown:
        return self.compute(prev_obs, obs, action, info)

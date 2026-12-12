"""Five skill environments with skill-specific rewards and stage gates."""

from __future__ import annotations

from typing import Any

import numpy as np

from hal import spec
from train.envs.base_task_env import BaseTaskEnv
from train.rewards.base_reward import BaseReward, RewardConfig


class CupCarryReward(BaseReward):
    skill_id = "S1-1:grasp_carry_cup"
    config = RewardConfig(force_limit_n=20.0, tilt_limit_deg=5.0)

    def potential(self, info: dict[str, Any]) -> float:
        return super().potential(info) - 0.5 * float(info.get("cup_distance", 0.0))


class PourReward(BaseReward):
    skill_id = "S1-2:pour_and_return"
    config = RewardConfig(force_limit_n=45.0, tilt_limit_deg=3.0, iron_displacement_limit_m=0.005)

    def r_safety(self, info: dict[str, Any]):
        penalty, terms, stop = super().r_safety(info)
        if abs(float(info.get("pour_angle_deg", 0.0))) > 35.0:
            terms["pour_over_angle"] = 1.0
            penalty += 1.0
        return penalty, terms, stop


class FlipReward(BaseReward):
    skill_id = "S1-3:bimanual_flip"
    config = RewardConfig(force_limit_n=40.0, internal_force_limit_n=20.0, tilt_limit_deg=5.0)

    def r_milestone(self, info: dict[str, Any]):
        if abs(float(info.get("flip_progress", 0.0))) >= 1.0:
            return 1.0, {"flip_complete": 1.0}
        return super().r_milestone(info)


class DemoldReward(BaseReward):
    skill_id = "S1-4:demold_waffle"
    config = RewardConfig(force_limit_n=38.0, tilt_limit_deg=5.0)


class BoxPackReward(BaseReward):
    skill_id = "S1-5:bimanual_box_pack"
    config = RewardConfig(force_limit_n=35.0, internal_force_limit_n=18.0, iron_displacement_limit_m=0.003)


class CupCarryEnv(BaseTaskEnv):
    skill_id = "S1-1:grasp_carry_cup"
    stage_index = 2
    reward_config = CupCarryReward.config
    max_steps = 260


class PourEnv(BaseTaskEnv):
    skill_id = "S1-2:pour_and_return"
    stage_index = 3
    reward_config = PourReward.config
    max_steps = 320


class BimanualFlipEnv(BaseTaskEnv):
    skill_id = "S1-3:bimanual_flip"
    stage_index = 3
    reward_config = FlipReward.config
    max_steps = 360


class DemoldEnv(BaseTaskEnv):
    skill_id = "S1-4:demold_waffle"
    stage_index = 3
    reward_config = DemoldReward.config
    max_steps = 300


class BoxPackEnv(BaseTaskEnv):
    skill_id = "S1-5:bimanual_box_pack"
    stage_index = 4
    reward_config = BoxPackReward.config
    max_steps = 340


SKILL_ENVS = {
    "S1-1:grasp_carry_cup": CupCarryEnv,
    "S1-2:pour_and_return": PourEnv,
    "S1-3:bimanual_flip": BimanualFlipEnv,
    "S1-4:demold_waffle": DemoldEnv,
    "S1-5:bimanual_box_pack": BoxPackEnv,
}

SKILL_REWARDS = {
    "S1-1:grasp_carry_cup": CupCarryReward,
    "S1-2:pour_and_return": PourReward,
    "S1-3:bimanual_flip": FlipReward,
    "S1-4:demold_waffle": DemoldReward,
    "S1-5:bimanual_box_pack": BoxPackReward,
}


def make_env(skill_id: str, *, seed: int = 0, disable_gravity: bool = False, **kwargs: Any) -> BaseTaskEnv:
    if skill_id not in SKILL_ENVS:
        raise ValueError(f"unknown skill {skill_id!r}")
    cls = SKILL_ENVS[skill_id]
    reward = kwargs.pop("reward", None) or SKILL_REWARDS[skill_id]()
    return cls(seed=seed, disable_gravity=disable_gravity, reward=reward, **kwargs)


def gym_spaces(skill_id: str) -> dict[str, Any]:
    return {
        "observation": {"shape": (spec.OBS_DIM,), "dtype": "float32"},
        "history": {"shape": spec.HISTORY_SHAPE, "dtype": "float32"},
        "action": {
            "shape": (spec.ACTION_DIM,),
            "dtype": "float32",
            "low": spec.ACTION_LOW.tolist(),
            "high": spec.ACTION_HIGH.tolist(),
        },
    }


__all__ = [
    "CupCarryEnv",
    "PourEnv",
    "BimanualFlipEnv",
    "DemoldEnv",
    "BoxPackEnv",
    "SKILL_ENVS",
    "SKILL_REWARDS",
    "make_env",
    "gym_spaces",
]

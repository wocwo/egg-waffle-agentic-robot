#!/usr/bin/env python3
"""Strict Isaac Lab 4-env smoke: reset, Clean Reset force, 10 physics steps."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from hal import spec
from train.envs.isaac_vector_env import IsaacBackendError, IsaacVectorEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", default="S1-1:grasp_carry_cup")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-config", default="configs/train_dr.yaml")
    parser.add_argument("--robot-config", default="configs/robot_and_station.yaml")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-video", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    try:
        env = IsaacVectorEnv(
            args.skill,
            num_envs=args.num_envs,
            seed=args.seed,
            train_config_path=args.train_config,
            robot_config_path=args.robot_config,
            headless=args.headless,
            no_video=args.no_video,
        )
        env.reset(seed=args.seed)
        env.settle(20)
        if not env.gravity_enabled:
            raise IsaacBackendError("gravity not enabled after reset")
        if env.clean_reset_force_n is None or env.clean_reset_force_n >= 1.0:
            raise IsaacBackendError(f"Clean Reset force invalid: {env.clean_reset_force_n}")
        zeros = np.zeros((args.num_envs, spec.ACTION_DIM), dtype=np.float32)
        for _ in range(int(args.steps)):
            obs, reward, done, info = env.step(zeros)
            if not np.isfinite(obs).all() or not np.isfinite(reward).all():
                raise IsaacBackendError("non-finite Isaac observation/reward")
        print(
            json.dumps(
                {
                    "ok": True,
                    "skill": args.skill,
                    "num_envs": args.num_envs,
                    "steps": args.steps,
                    "gravity_enabled": env.gravity_enabled,
                    "clean_reset_force_n": env.clean_reset_force_n,
                    "obs_dim": int(obs.shape[-1]),
                },
                indent=2,
            )
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

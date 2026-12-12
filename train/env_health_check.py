#!/usr/bin/env python3
"""Zero-policy physics health check. Runs in seconds on CPU or GPU."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from hal import spec
from train.envs.skill_envs import SKILL_ENVS, make_env


def check_skill(skill_id: str, *, steps: int = 8) -> dict[str, Any]:
    result: dict[str, Any] = {"skill_id": skill_id, "ok": False}
    env = make_env(skill_id, seed=7)
    try:
        reset = env.reset()
        if not np.isfinite(reset.obs).all():
            raise AssertionError("non-finite reset observation")
        if reset.info["clean_reset_force_n"] >= 1.0:
            raise AssertionError(f"clean reset force {reset.info['clean_reset_force_n']}")
        if not reset.info["gravity_enabled"]:
            raise AssertionError("gravity unexpectedly disabled")
        rewards = []
        for _ in range(int(steps)):
            obs, reward, terminated, truncated, info = env.step(np.zeros(spec.ACTION_DIM, dtype=np.float32))
            if not np.isfinite(obs).all() or not np.isfinite(reward):
                raise AssertionError("non-finite observation/reward")
            rewards.append(float(reward))
            if terminated or truncated:
                break
        # The forbidden-gravity switch must fail loudly.
        try:
            make_env(skill_id, seed=7, disable_gravity=True)
        except ValueError:
            pass
        else:
            raise AssertionError("disable_gravity=True was not rejected")
        result.update(
            {
                "ok": True,
                "clean_reset_force_n": float(reset.info["clean_reset_force_n"]),
                "steps": len(rewards),
                "reward_sum": round(float(sum(rewards)), 5),
                "obs_dim": int(reset.obs.shape[0]),
                "gravity_enabled": True,
            }
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        env.close()
    return result


def run(steps: int = 8) -> dict[str, Any]:
    results = [check_skill(skill_id, steps=steps) for skill_id in SKILL_ENVS]
    return {
        "contract_version": spec.CONTRACT_VERSION,
        "obs_dim": spec.OBS_DIM,
        "history_shape": list(spec.HISTORY_SHAPE),
        "action_dim": spec.ACTION_DIM,
        "skills": results,
        "all_ok": all(r["ok"] for r in results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--json-out", default="artifacts/env_health.json")
    args = parser.parse_args()
    report = run(args.steps)
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_ok"] else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Remote-GPU skill trainer: asymmetric PPO/RMA, DDP, ONNX export.

Strict backend rules:
* ``--env-backend isaac`` requires CUDA + Isaac Lab and the registered G1-D task.
* ``--env-backend mock`` is explicit and CPU-only for local checks.
* There is no automatic CPU/Isaac/Mock fallback.

Rollout storage is step-before: obs/history/privileged/action/logp/value are
captured before ``env.step``. A terminal reset can never overwrite them.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import os
import time
from typing import Any

import numpy as np

from hal import spec
from runtime.config import load_robot_config, load_train_config
from train.envs.skill_envs import SKILL_ENVS, make_env
from train.ppo import RolloutBuffer, SquashedNormal
from train.rma_policy import TORCH_AVAILABLE, build_torch_policy, export_torch_onnx

if TORCH_AVAILABLE:  # pragma: no cover - GPU path
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP


class MockVecSkillEnv:
    """Explicit CPU-only vector env used by ``--env-backend mock``."""

    def __init__(self, skill_id: str, num_envs: int, seed: int, train_cfg: dict[str, Any] | None = None) -> None:
        self.train_cfg = dict(train_cfg or {})
        dr = self.train_cfg.get("domain_randomization")
        self.envs = [
            make_env(skill_id, seed=seed + idx, domain_randomization=dr)
            for idx in range(int(num_envs))
        ]
        self.num_envs = len(self.envs)
        self.histories = np.stack([spec.zero_history() for _ in range(self.num_envs)]).astype(np.float32)
        self.obs = np.zeros((self.num_envs, spec.OBS_DIM), dtype=np.float32)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        self._last_info: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self.gravity_enabled = True
        self.clean_reset_force_n: float | None = None
        for idx, env in enumerate(self.envs):
            reset = env.reset()
            self.obs[idx] = reset.obs
            self._last_info[idx] = reset.info
            if self.clean_reset_force_n is None:
                self.clean_reset_force_n = float(reset.info["clean_reset_force_n"])

    @property
    def current_obs(self) -> np.ndarray:
        return self.obs.copy()

    @property
    def current_history(self) -> np.ndarray:
        return self.histories.copy()

    @property
    def current_privileged(self) -> np.ndarray:
        return np.stack(
            [info.get("privileged", np.zeros(spec.CRITIC_PRIVILEGED_DIM)) for info in self._last_info]
        ).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        infos: list[dict[str, Any]] = []
        for idx, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(actions[idx])
            done = bool(terminated or truncated)
            self.episode_returns[idx] += float(reward)
            self.episode_lengths[idx] += 1
            info["episode_return"] = float(self.episode_returns[idx])
            info["episode_length"] = int(self.episode_lengths[idx])
            force = info.get("f_ee_n", 0.0)
            force_vec = np.array([0.0, 0.0, force, 0.0, 0.0, force], dtype=np.float32)
            self.histories[idx] = spec.append_history(
                self.histories[idx],
                spec.make_history_step(
                    info.get("joint_positions", np.zeros(spec.NUM_JOINTS)),
                    np.zeros(spec.NUM_JOINTS),
                    actions[idx],
                    force_vec,
                ),
            )
            if done:
                reset = env.reset()
                obs = reset.obs
                self.histories[idx] = spec.zero_history()
                self.episode_returns[idx] = 0.0
                self.episode_lengths[idx] = 0
                dones[idx] = 1.0
                info = reset.info
            self.obs[idx] = obs
            infos.append(info)
        self._last_info = infos
        return self.obs.copy(), rewards, dones, infos

    def render_views(self, size: int = 64) -> dict[str, np.ndarray]:
        return self.envs[0].render_views(size)

    def close(self) -> None:
        for env in self.envs:
            env.close()


def _require_isaac_backend() -> None:
    if not TORCH_AVAILABLE:
        raise SystemExit("PyTorch is required for --env-backend isaac")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: refusing CPU fallback for --env-backend isaac")
    try:
        import isaaclab  # noqa: F401
    except Exception as exc:
        raise SystemExit(f"isaaclab import failed: {exc}") from exc


def _make_env(args: argparse.Namespace, train_cfg: dict[str, Any]) -> Any:
    if args.env_backend == "isaac":
        from train.envs.isaac_vector_env import IsaacVectorEnv

        return IsaacVectorEnv(
            args.skill,
            num_envs=args.num_envs,
            seed=args.seed,
            train_config_path=args.train_config,
            robot_config_path=args.robot_config,
            headless=args.headless,
            no_video=args.no_video,
        )
    return MockVecSkillEnv(args.skill, args.num_envs, args.seed, train_cfg=train_cfg)


def _init_distributed(env_backend: str) -> tuple[int, int, int, str]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if env_backend == "isaac":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable: refusing CPU fallback for --env-backend isaac")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"
    return rank, world_size, local_rank, device


def _flatten_batch(obs: np.ndarray, hist: np.ndarray) -> tuple["torch.Tensor", "torch.Tensor"]:
    return (
        torch.as_tensor(obs, dtype=torch.float32),
        torch.as_tensor(hist, dtype=torch.float32),
    )


def _distribution(model: Any, obs: "torch.Tensor", history: "torch.Tensor") -> Any:
    feat = model.module.encode(obs, history) if hasattr(model, "module") else model.encode(obs, history)
    raw = model.module.actor(feat) if hasattr(model, "module") else model.actor(feat)
    std = (model.module.log_std if hasattr(model, "module") else model.log_std).exp().expand_as(raw)
    return SquashedNormal(torch.distributions.Normal(raw, std), spec.ACTION_LOW, spec.ACTION_HIGH)


def _value(model: Any, obs: "torch.Tensor", history: "torch.Tensor", privileged: "torch.Tensor") -> "torch.Tensor":
    if hasattr(model, "module"):
        return model.module.value(obs, history, privileged)
    return model.value(obs, history, privileged)


def train(args: argparse.Namespace) -> dict[str, Any]:
    if not TORCH_AVAILABLE:
        raise SystemExit("PyTorch is required for training; install requirements-gpu.txt")
    if args.disable_gravity:
        raise SystemExit("disable_gravity is forbidden by project contract")
    if args.skill not in SKILL_ENVS:
        raise SystemExit(f"unknown skill {args.skill!r}")
    train_cfg = load_train_config(args.train_config)
    if args.env_backend == "isaac":
        _require_isaac_backend()
        if args.record_v2_demos and args.no_video:
            raise SystemExit("--record-v2-demos requires --no-video=false for a real camera stream")
    robot_cfg = load_robot_config(args.robot_config, require_assets=(args.env_backend == "isaac"))
    if args.num_envs <= 0:
        args.num_envs = int(train_cfg["num_envs"])
    if args.num_envs <= 0:
        raise SystemExit("num_envs must be positive")

    rank, world_size, local_rank, device = _init_distributed(args.env_backend)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    model = build_torch_policy(args.skill, seed=args.seed).to(device)
    if args.init_from:
        state = torch.load(args.init_from, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if rank == 0:
            print(json.dumps({"init_from": args.init_from, "missing": list(missing), "unexpected": list(unexpected)}))
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.startswith("cuda") else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    env = _make_env(args, train_cfg)
    out_dir = Path(args.output_dir) / args.skill.replace(":", "_").replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_dir = out_dir / "v2_demos"
    if args.record_v2_demos:
        demo_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"train_rank{rank}.jsonl"
    steps_per_iter = args.num_envs * args.rollout_steps
    iterations = max(1, math.ceil(args.total_steps / max(1, steps_per_iter * world_size)))
    global_steps = 0
    started = time.time()
    last_actions = np.zeros((args.num_envs, spec.ACTION_DIM), dtype=np.float32)

    for iteration in range(iterations):
        buffer = RolloutBuffer(args.num_envs)
        for _ in range(args.rollout_steps):
            obs_np = env.current_obs
            hist_np = env.current_history
            priv_np = env.current_privileged
            o = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            h = torch.as_tensor(hist_np, dtype=torch.float32, device=device)
            priv = torch.as_tensor(priv_np, dtype=torch.float32, device=device)
            with torch.no_grad():
                dist_ = _distribution(model, o, h)
                actions = dist_.sample()
                logp = dist_.log_prob(actions).sum(-1)
                values = _value(model, o, h, priv)
            actions_np = actions.detach().cpu().numpy().astype(np.float32)
            # Step-before: these are the exact observations that produced the
            # action and are never replaced by a post-reset observation.
            buffer.add_pre_step(
                obs_np,
                hist_np,
                priv_np,
                actions_np,
                logp.detach().cpu().numpy(),
                values.detach().cpu().numpy(),
            )
            _, rewards, dones, _ = env.step(actions_np)
            buffer.add_post_step(rewards, dones)
            last_actions = actions_np.copy()
            global_steps += args.num_envs
        data = buffer.arrays()
        with torch.no_grad():
            last_value = _value(
                model,
                torch.as_tensor(env.current_obs, dtype=torch.float32, device=device),
                torch.as_tensor(env.current_history, dtype=torch.float32, device=device),
                torch.as_tensor(env.current_privileged, dtype=torch.float32, device=device),
            ).detach().cpu().numpy()
        rewards_arr = data["reward"]
        dones_arr = data["done"]
        values_arr = data["value"].reshape(args.rollout_steps, args.num_envs)
        adv = np.zeros_like(rewards_arr, dtype=np.float32)
        last_gae = np.zeros(args.num_envs, dtype=np.float32)
        for t in reversed(range(args.rollout_steps)):
            next_val = last_value if t == args.rollout_steps - 1 else values_arr[t + 1]
            nonterminal = 1.0 - dones_arr[t]
            delta = rewards_arr[t] + args.gamma * next_val * nonterminal - values_arr[t]
            last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + values_arr

        b_obs = torch.as_tensor(data["obs"].reshape(-1, spec.OBS_DIM), dtype=torch.float32, device=device)
        b_hist = torch.as_tensor(
            data["history"].reshape(-1, *spec.HISTORY_SHAPE), dtype=torch.float32, device=device
        )
        b_priv = torch.as_tensor(data["privileged"].reshape(-1, spec.CRITIC_PRIVILEGED_DIM), dtype=torch.float32, device=device)
        b_act = torch.as_tensor(data["action"].reshape(-1, spec.ACTION_DIM), dtype=torch.float32, device=device)
        b_logp = torch.as_tensor(data["logp"].reshape(-1), dtype=torch.float32, device=device)
        b_adv = torch.as_tensor(adv.reshape(-1), dtype=torch.float32, device=device)
        b_ret = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        batch_size = b_obs.shape[0]
        indices = torch.randperm(batch_size, device=device)
        for _epoch in range(args.update_epochs):
            for start in range(0, batch_size, args.minibatch_size):
                idx = indices[start : start + args.minibatch_size]
                dist_ = _distribution(model, b_obs[idx], b_hist[idx])
                new_logp = dist_.log_prob(b_act[idx]).sum(-1)
                entropy = dist_.entropy().sum(-1).mean()
                ratio = (new_logp - b_logp[idx]).exp()
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * b_adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                new_value = _value(model, b_obs[idx], b_hist[idx], b_priv[idx])
                value_loss = 0.5 * (new_value - b_ret[idx]).pow(2).mean()
                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
        if rank == 0:
            record = {
                "iteration": iteration,
                "global_steps": global_steps,
                "policy_loss": float(policy_loss.detach().cpu()),
                "value_loss": float(value_loss.detach().cpu()),
                "entropy": float(entropy.detach().cpu()),
                "backend": args.env_backend,
                "elapsed_s": round(time.time() - started, 2),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    final_obs = env.current_obs
    final_hist = env.current_history
    final_priv = env.current_privileged
    if args.record_v2_demos and rank == 0:
        if not hasattr(env, "render_views"):
            raise SystemExit("--record-v2-demos requires an env with render_views")
        views = env.render_views(64)
        np.savez_compressed(
            demo_dir / f"v2_demo_{global_steps:08d}.npz",
            head_rgb=views["head"],
            wrist_rgb=views["left_wrist"],
            state=final_obs[0],
            action=last_actions[0],
        )
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        raw_model = model.module if hasattr(model, "module") else model
        torch.save(raw_model.state_dict(), out_dir / "policy_state.pt")
        onnx_path = export_torch_onnx(raw_model, out_dir / "policy.onnx")
        meta_path = out_dir / "policy_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["training"] = {
            "global_steps": global_steps,
            "num_envs": args.num_envs,
            "world_size": world_size,
            "seed": args.seed,
            "env_backend": args.env_backend,
            "headless": bool(args.headless),
            "no_video": bool(args.no_video),
            "gravity_enabled": bool(env.gravity_enabled),
            "clean_reset_force_n": env.clean_reset_force_n,
            "v2_demo_recording": bool(args.record_v2_demos),
            "train_config": str(args.train_config),
            "robot_config": str(args.robot_config),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(
            out_dir / "handoff_buffer.npz",
            obs=final_obs.astype(np.float32),
            history=final_hist.astype(np.float32),
            privileged=final_priv.astype(np.float32),
            skill_id=np.array(args.skill),
            success=np.array([bool(info.get("success", False)) for info in getattr(env, "_last_info", [])]),
            actions=last_actions.astype(np.float32),
            contract_version=np.array(spec.CONTRACT_VERSION),
        )
        summary = {
            "skill_id": args.skill,
            "onnx": str(onnx_path),
            "meta": str(meta_path),
            "handoff": str(out_dir / "handoff_buffer.npz"),
            "global_steps": global_steps,
            "elapsed_s": round(time.time() - started, 2),
            "device": device,
            "env_backend": args.env_backend,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        summary = {}
    if world_size > 1:
        dist.destroy_process_group()
    env.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=sorted(SKILL_ENVS))
    parser.add_argument("--env-backend", choices=["mock", "isaac"], default="isaac")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-config", default="configs/train_dr.yaml")
    parser.add_argument("--robot-config", default="configs/robot_and_station.yaml")
    parser.add_argument("--output-dir", default="artifacts/policies")
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--num-envs", type=int, default=0)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--record-v2-demos", action="store_true")
    parser.add_argument("--disable-gravity", action="store_true", help="forbidden; kept to fail loudly")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Remote-GPU skill trainer: asymmetric PPO/RMA, DDP, ONNX export.

Local CPU CI never executes this script. The training loop deliberately uses
the lightweight env contract so it can be smoke-tested on a GPU node before the
Isaac/ManiSkill task is registered. Swap ``make_env`` for the lab task factory
without touching the policy/export contract.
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
from pathlib import Path
from typing import Any

import numpy as np

from hal import spec
from train.envs.skill_envs import SKILL_ENVS, make_env
from train.rma_policy import TORCH_AVAILABLE, RMAConfig, build_torch_policy, export_torch_onnx

if TORCH_AVAILABLE:  # pragma: no cover - GPU path
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP


class VecSkillEnv:
    """Minimal vector wrapper; each worker hosts ``num_envs`` CPU/GPU sims."""

    def __init__(self, skill_id: str, num_envs: int, seed: int, *, render: bool = False) -> None:
        self.envs = [make_env(skill_id, seed=seed + idx) for idx in range(int(num_envs))]
        self.num_envs = len(self.envs)
        self.histories = np.stack([spec.zero_history() for _ in range(self.num_envs)]).astype(np.float32)
        self.obs = np.zeros((self.num_envs, spec.OBS_DIM), dtype=np.float32)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        self.render = render
        self._last_info: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for idx, env in enumerate(self.envs):
            reset = env.reset()
            self.obs[idx] = reset.obs

    def reset(self) -> None:
        for idx, env in enumerate(self.envs):
            reset = env.reset()
            self.obs[idx] = reset.obs
            self.histories[idx] = spec.zero_history()
            self.episode_returns[idx] = 0.0
            self.episode_lengths[idx] = 0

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
            history_step = spec.make_history_step(
                info.get("joint_positions", np.zeros(14)),
                np.zeros(14),
                actions[idx],
                force_vec,
            )
            self.histories[idx] = spec.append_history(self.histories[idx], history_step)
            if done:
                obs = env.reset().obs
                self.histories[idx] = spec.zero_history()
                self.episode_returns[idx] = 0.0
                self.episode_lengths[idx] = 0
                dones[idx] = 1.0
            self.obs[idx] = obs
            infos.append(info)
            self._last_info = infos
        return self.obs.copy(), rewards, dones, infos


def _init_distributed() -> tuple[int, int, int, str]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized = False
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        initialized = True
    if torch.cuda.is_available():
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


def _distribution(model: Any, obs: "torch.Tensor", history: "torch.Tensor"):
    feat = model.module.encode(obs, history) if hasattr(model, "module") else model.encode(obs, history)
    raw = model.module.actor(feat) if hasattr(model, "module") else model.actor(feat)
    mean = torch.tanh(raw) * torch.as_tensor(spec.ACTION_SCALE, device=raw.device) + torch.as_tensor(
        spec.ACTION_MID, device=raw.device
    )
    std = (model.module.log_std if hasattr(model, "module") else model.log_std).exp().expand_as(mean)
    return torch.distributions.Normal(mean, std), mean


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

    rank, world_size, local_rank, device = _init_distributed()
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
    env = VecSkillEnv(args.skill, args.num_envs, seed=args.seed + rank * 1000, render=args.record_v2_demos)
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
    final_obs = env.obs.copy()
    final_hist = env.histories.copy()
    last_actions = np.zeros((args.num_envs, spec.ACTION_DIM), dtype=np.float32)

    for iteration in range(iterations):
        obs_buf, hist_buf, priv_buf = [], [], []
        act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], []
        for _ in range(args.rollout_steps):
            o, h = _flatten_batch(env.obs, env.histories)
            o, h = o.to(device), h.to(device)
            priv_np = np.stack([info.get("privileged", np.zeros(spec.CRITIC_PRIVILEGED_DIM)) for info in env._last_info])
            priv = torch.as_tensor(priv_np, dtype=torch.float32, device=device)
            with torch.no_grad():
                dist_, _ = _distribution(model, o, h)
                actions = dist_.sample()
                logp = dist_.log_prob(actions).sum(-1)
                values = _value(model, o, h, priv)
            actions_np = actions.detach().cpu().numpy().astype(np.float32)
            next_obs, rewards, dones, infos = env.step(actions_np)
            obs_buf.append(env.obs.copy())
            hist_buf.append(env.histories.copy())
            priv_buf.append(
                np.stack([info.get("privileged", np.zeros(spec.CRITIC_PRIVILEGED_DIM)) for info in infos])
            )
            act_buf.append(actions_np)
            logp_buf.append(logp.detach().cpu().numpy())
            val_buf.append(values.detach().cpu().numpy())
            rew_buf.append(rewards)
            done_buf.append(dones)
            last_actions = actions_np.copy()
            global_steps += args.num_envs
        # Bootstrap value for GAE.
        o, h = _flatten_batch(env.obs, env.histories)
        priv_np = np.stack([info.get("privileged", np.zeros(spec.CRITIC_PRIVILEGED_DIM)) for info in env._last_info])
        with torch.no_grad():
            last_value = _value(
                model, o.to(device), h.to(device), torch.as_tensor(priv_np, dtype=torch.float32, device=device)
            ).detach().cpu().numpy()
        rewards_arr = np.stack(rew_buf)
        dones_arr = np.stack(done_buf)
        values_arr = np.stack(val_buf)
        adv = np.zeros_like(rewards_arr, dtype=np.float32)
        last_gae = np.zeros(args.num_envs, dtype=np.float32)
        for t in reversed(range(args.rollout_steps)):
            next_val = last_value if t == args.rollout_steps - 1 else values_arr[t + 1]
            nonterminal = 1.0 - dones_arr[t]
            delta = rewards_arr[t] + args.gamma * next_val * nonterminal - values_arr[t]
            last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + values_arr

        b_obs = torch.as_tensor(np.concatenate(obs_buf), dtype=torch.float32, device=device)
        b_hist = torch.as_tensor(np.concatenate(hist_buf), dtype=torch.float32, device=device)
        b_priv = torch.as_tensor(np.concatenate(priv_buf), dtype=torch.float32, device=device)
        b_act = torch.as_tensor(np.concatenate(act_buf), dtype=torch.float32, device=device)
        b_logp = torch.as_tensor(np.concatenate(logp_buf), dtype=torch.float32, device=device)
        b_adv = torch.as_tensor(adv.reshape(-1), dtype=torch.float32, device=device)
        b_ret = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
        b_val = torch.as_tensor(values_arr.reshape(-1), dtype=torch.float32, device=device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        batch_size = b_obs.shape[0]
        indices = torch.randperm(batch_size, device=device)
        for _epoch in range(args.update_epochs):
            for start in range(0, batch_size, args.minibatch_size):
                idx = indices[start : start + args.minibatch_size]
                dist_, _ = _distribution(model, b_obs[idx], b_hist[idx])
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
                "elapsed_s": round(time.time() - started, 2),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        final_obs = env.obs.copy()
        final_hist = env.histories.copy()

    if args.record_v2_demos and rank == 0:
        views = env.envs[0].render_views(64)
        np.savez_compressed(
            demo_dir / f"v2_demo_{global_steps:08d}.npz",
            head_rgb=views["head"],
            wrist_rgb=views["left_wrist"],
            state=final_obs[0],
            action=np.zeros(spec.ACTION_DIM, dtype=np.float32),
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
            "gravity_enabled": True,
            "v2_demo_recording": bool(args.record_v2_demos),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(
            out_dir / "handoff_buffer.npz",
            obs=final_obs.astype(np.float32),
            history=final_hist.astype(np.float32),
            privileged=np.stack(
                [info.get("privileged", np.zeros(spec.CRITIC_PRIVILEGED_DIM)) for info in env._last_info]
            ).astype(np.float32),
            skill_id=np.array(args.skill),
            success=np.array([bool(info.get("success", False)) for info in env._last_info]),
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
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        summary = {}
    if world_size > 1:
        dist.destroy_process_group()
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=sorted(SKILL_ENVS))
    parser.add_argument("--output-dir", default="artifacts/policies")
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--num-envs", type=int, default=64)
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
    parser.add_argument("--init-from", default=None, help="optional policy_state.pt for warm-start / Phase-2 continuation")
    parser.add_argument("--record-v2-demos", action="store_true", help="save (head_rgb,wrist_rgb,state,action) for DiT/VLA distillation")
    parser.add_argument("--disable-gravity", action="store_true", help="forbidden; kept to fail loudly")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

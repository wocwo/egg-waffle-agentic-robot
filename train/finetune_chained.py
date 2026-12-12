#!/usr/bin/env python3
"""Phase-2 chained fine-tuning from upstream terminal states.

Collects one or more ``handoff_buffer.npz`` files produced by ``train_skill.py``
and warm-starts the downstream skill from the upstream terminal observation
distribution. The buffer includes the actions executed at the handoff, so the
default objective is a conservative behavior-cloning anchor. The exported
``policy_state.pt`` can be passed to ``train_skill.py --init-from`` for the
online PPO leg.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hal import spec
from train.rma_policy import (
    TORCH_AVAILABLE,
    build_torch_policy,
    export_torch_onnx,
)

if TORCH_AVAILABLE:  # pragma: no cover - GPU path
    import torch


def _load_buffers(handoff: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = Path(handoff)
    files = sorted(glob.glob(str(path / "**" / "handoff_buffer.npz"), recursive=True)) if path.is_dir() else [str(path)]
    if not files:
        raise FileNotFoundError(f"no handoff_buffer.npz found under {handoff}")
    obs, hist, actions, success = [], [], [], []
    for file in files:
        data = np.load(file, allow_pickle=True)
        if "obs" not in data or "history" not in data:
            raise ValueError(f"{file} lacks obs/history")
        obs.append(np.asarray(data["obs"], dtype=np.float32).reshape(-1, spec.OBS_DIM))
        hist.append(np.asarray(data["history"], dtype=np.float32).reshape(-1, *spec.HISTORY_SHAPE))
        if "actions" not in data:
            raise ValueError(
                f"{file} lacks actions; rerun train_skill.py with the current version to emit them"
            )
        actions.append(np.asarray(data["actions"], dtype=np.float32).reshape(-1, spec.ACTION_DIM))
        success.append(np.asarray(data.get("success", np.zeros(len(obs[-1]))), dtype=bool).reshape(-1))
    return (
        np.concatenate(obs, axis=0),
        np.concatenate(hist, axis=0),
        np.concatenate(actions, axis=0),
        np.concatenate(success, axis=0),
    )


def finetune(args: argparse.Namespace) -> dict[str, Any]:
    if not TORCH_AVAILABLE:
        raise SystemExit("PyTorch is required for Phase-2 fine-tuning")
    if args.env_backend == "isaac":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable: refusing CPU fallback for --env-backend isaac")
        try:
            import isaaclab  # noqa: F401
        except Exception as exc:
            raise SystemExit(f"isaaclab import failed: {exc}") from exc
    obs, hist, actions, success = _load_buffers(args.handoff)
    if args.only_success and success.any():
        obs, hist, actions = obs[success], hist[success], actions[success]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_torch_policy(args.skill, seed=args.seed)
    if args.init_from:
        state = torch.load(args.init_from, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(json.dumps({"loaded": args.init_from, "missing": list(missing), "unexpected": list(unexpected)}))
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    hist_t = torch.as_tensor(hist, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(actions, dtype=torch.float32, device=device)
    n = obs_t.shape[0]
    started = time.time()
    last_loss = float("nan")
    for step in range(int(args.steps)):
        idx = torch.randint(0, n, (min(args.batch_size, n),), device=device)
        pred = model.act(obs_t[idx], hist_t[idx])
        loss = torch.nn.functional.mse_loss(pred, act_t[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if step % max(1, args.steps // 5) == 0:
            print(json.dumps({"step": step, "loss": last_loss}))
    out_dir = Path(args.output_dir) / args.skill.replace(":", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "policy_state.pt")
    onnx_path = export_torch_onnx(model, out_dir / "policy.onnx")
    meta_path = out_dir / "policy_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["training"] = {
        "phase": 2,
        "chained_from": str(args.handoff),
        "init_from": args.init_from,
        "samples": int(n),
        "steps": int(args.steps),
        "final_bc_loss": last_loss,
        "success_filter": bool(args.only_success),
        "env_backend": args.env_backend,
        "headless": bool(args.headless),
        "no_video": bool(args.no_video),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    summary = {
        "skill": args.skill,
        "samples": int(n),
        "final_bc_loss": last_loss,
        "onnx": str(onnx_path),
        "elapsed_s": round(time.time() - started, 2),
    }
    (out_dir / "finetune_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", required=True, help="npz file or directory of upstream handoff buffers")
    parser.add_argument("--skill", required=True, choices=list(spec.SKILL_IDS))
    parser.add_argument("--env-backend", choices=["mock", "isaac"], default="isaac")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", default="artifacts/policies")
    parser.add_argument("--init-from", default=None, help="optional upstream policy_state.pt")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--only-success", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(finetune(args), indent=2))


if __name__ == "__main__":
    main()

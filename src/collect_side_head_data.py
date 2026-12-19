#!/usr/bin/env python3
"""Collect LIBERO rollout data (images + object states) for the object side-head.

The frozen base policy (platonic_intact / frame_align) generates trajectories.
We record raw 128x128 agentview + wrist images, 12-D raw proprio, and the
ground-truth object positions / 5-step velocities from the simulator
observation dictionary. Data is saved as one compressed shard per task under
--out-dir plus meta.json.

Example (macOS):
    python src/collect_side_head_data.py \
        --out-dir runs/side_head_data --n-init 8 --max-steps 140

On a GPU machine you can collect all 40 tasks with:
    python src/collect_side_head_data.py --tasks all \
        --out-dir runs/side_head_data --n-init 8 --max-steps 140
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Importing live_jepa configures LIBERO/MUJOCO env vars before MuJoCo loads.
import live_jepa as lj  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dataset import SigLIPEmbedder, extract_proprio_from_env_obs  # noqa: E402
from eval_offline import load_trained_model  # noqa: E402
from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

DEFAULT_TASKS = (
    "libero_goal:1,libero_goal:5,libero_goal:8,"
    "libero_spatial:0,libero_spatial:2,"
    "libero_object:0,libero_object:1,libero_10:0"
)


def parse_tasks(spec: str) -> list[tuple[str, int]]:
    if spec.strip().lower() == "all":
        return [(s, i) for s in lj.SUITES for i in range(10)]
    out: list[tuple[str, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Task spec must be suite:index, got {part!r}")
        suite, idx = part.split(":", 1)
        suite = suite.strip()
        if suite not in lj.SUITES:
            raise ValueError(f"Unknown suite {suite!r}; options: {lj.SUITES}")
        out.append((suite, int(idx)))
    return out


def obs_object_names(obs: dict[str, Any]) -> list[str]:
    return sorted(
        k[:-4]
        for k in obs.keys()
        if k.endswith("_pos")
        and not k.startswith("robot0_")
        and "_to_robot0_" not in k
    )


def to_numpy(x: Any, dtype=np.float32) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(x, dtype=dtype)


def collect_task(
    suite_name: str,
    task_idx: int,
    task_global_idx: int,
    model: torch.nn.Module,
    payload: dict[str, Any],
    siglip: SigLIPEmbedder,
    device: torch.device,
    args: argparse.Namespace,
    p_mean: np.ndarray,
    p_std: np.ndarray,
    horizon: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_idx)
    init_states = lj.load_task_init_states(suite, task_idx)
    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file, camera_heights=128, camera_widths=128
    )
    env.seed(0)
    env.reset()
    lj.reset_env_done(env)

    control_freq = float(getattr(env, "control_freq", 20.0))
    control_dt = 1.0 / control_freq
    vel_dt = horizon * control_dt

    mode = str(payload.get("mode") or args.mode)
    e_txt = siglip.encode_texts([task.language.strip()]).to(device)
    rng = np.random.RandomState(args.seed + 1000 * task_global_idx)

    rows: dict[str, list[np.ndarray]] = {
        "agentview": [], "wrist": [], "proprio": [],
        "task": [], "episode": [], "step": [],
        "eef_pos": [], "action": [],
        "obj_pos": [], "obj_vel": [], "vel_mask": [],
    }
    obj_names: list[str] | None = None
    ep_success: dict[str, Any] = {}
    t0 = time.time()

    for ei in range(args.n_init):
        env.seed(0)
        env.reset()
        lj.reset_env_done(env)
        obs = env.set_init_state(init_states[ei % len(init_states)])
        lj.reset_env_done(env)
        for _ in range(args.settle_steps):
            obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))
            lj.reset_env_done(env)
        if obj_names is None:
            obj_names = obs_object_names(obs)
            assert len(obj_names) > 0, "No object *_pos keys found in env obs"

        ep: dict[str, list[np.ndarray]] = {
            "agentview": [], "wrist": [], "proprio": [],
            "step": [], "eef_pos": [], "action": [],
            "obj_pos": [],
        }
        executed: list[np.ndarray] = []
        chunk: np.ndarray | None = None
        succeeded = False
        success_step = args.max_steps

        for step in range(args.max_steps):
            av = np.transpose(obs["agentview_image"], (2, 0, 1))[None].astype(np.uint8, copy=False)
            wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None].astype(np.uint8, copy=False)
            pr_raw = extract_proprio_from_env_obs(obs)
            ep["agentview"].append(np.ascontiguousarray(av[0]))
            ep["wrist"].append(np.ascontiguousarray(wr[0]))
            ep["proprio"].append(pr_raw.astype(np.float32))
            ep["step"].append(np.array(step, dtype=np.int16))
            ep["eef_pos"].append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy())
            ep["obj_pos"].append(
                np.stack([np.asarray(obs[n + "_pos"], dtype=np.float32) for n in obj_names])
            )

            if step % args.replan_every == 0:
                if executed:
                    recent = np.stack(executed[-5:], axis=0)
                    prev_chunk = np.zeros((5, 7), dtype=np.float32)
                    prev_chunk[-len(recent):] = recent
                    prev_chunk = prev_chunk.reshape(1, 35)
                else:
                    prev_chunk = np.zeros((1, 35), dtype=np.float32)
                pr_norm = ((pr_raw - p_mean) / p_std)[None].astype(np.float32)
                with torch.no_grad():
                    act_chunk, _, _ = model.act_direct(
                        torch.from_numpy(np.ascontiguousarray(av)).to(device),
                        torch.from_numpy(np.ascontiguousarray(wr)).to(device),
                        torch.from_numpy(pr_norm).to(device),
                        torch.from_numpy(prev_chunk).to(device),
                        mode=mode,
                        e_siglip=e_txt,
                    )
                chunk = act_chunk[0].float().cpu().numpy()

            action = chunk[step % args.replan_every].astype(np.float64).copy()
            if args.action_noise_std > 0:
                action[:6] += rng.normal(0.0, args.action_noise_std, size=6)
                action[:6] = np.clip(action[:6], -1.0, 1.0)
            executed.append(action.astype(np.float32))
            ep["action"].append(action.astype(np.float32))
            lj.reset_env_done(env)
            obs, _, _, _ = env.step(action)
            if env.check_success():
                succeeded = True
                success_step = step + 1
                break

        # Compute horizon velocity targets within this episode (m/s).
        pos = np.stack(ep["obj_pos"], axis=0)  # [L, m, 3]
        L = len(pos)
        vel = np.zeros_like(pos)
        if L > horizon:
            vel[:-horizon] = (pos[horizon:] - pos[:-horizon]) / vel_dt
        vel_valid = np.zeros((L,), dtype=bool)
        if L > horizon:
            vel_valid[:-horizon] = True

        for k in ("agentview", "wrist", "proprio", "step", "eef_pos", "action", "obj_pos"):
            rows[k].extend(ep[k])
        rows["task"].extend([np.array(task_global_idx, dtype=np.int16)] * L)
        rows["episode"].extend([np.array(ei, dtype=np.int16)] * L)
        rows["obj_vel"].append(vel)
        rows["vel_mask"].append(vel_valid)
        ep_success[str(ei)] = {"success": succeeded, "steps": int(success_step)}
        print(
            f"  [task {task_global_idx}] ep {ei}: len={L} success={succeeded}@{success_step} "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    env.close()

    def stack_flat(key: str) -> np.ndarray:
        if key == "obj_vel":
            return np.concatenate(rows["obj_vel"], axis=0)
        if key == "vel_mask":
            return np.concatenate(rows["vel_mask"], axis=0)
        return np.stack(rows[key], axis=0)

    shard = {
        "agentview": stack_flat("agentview"),
        "wrist": stack_flat("wrist"),
        "proprio": stack_flat("proprio"),
        "task": np.stack(rows["task"], axis=0),
        "episode": np.stack(rows["episode"], axis=0),
        "step": stack_flat("step"),
        "eef_pos": stack_flat("eef_pos"),
        "action": stack_flat("action"),
        "obj_pos": stack_flat("obj_pos"),
        "obj_vel": stack_flat("obj_vel"),
        "vel_mask": stack_flat("vel_mask"),
    }
    info = {
        "task": task_global_idx,
        "suite": suite_name,
        "task_idx": task_idx,
        "name": task.name,
        "language": task.language.strip(),
        "obj_names": obj_names,
        "num_objects": len(obj_names),
        "num_frames": int(len(shard["step"])),
        "n_init": int(args.n_init),
        "episode_success": ep_success,
    }
    return shard, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=str, default=DEFAULT_TASKS,
                        help="suite:idx list or 'all' (default: 8-task probe set)")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "runs" / "side_head_data"))
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "runs" / "platonic_intact.pt"))
    parser.add_argument("--mode", choices=["auto", "platonic_intact", "frame_align"], default="auto")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--n-init", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=140)
    parser.add_argument("--replan-every", type=int, default=5, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--settle-steps", type=int, default=3)
    parser.add_argument("--motion-horizon", type=int, default=5,
                        help="future frame offset (in policy env steps) for velocity target")
    parser.add_argument("--action-noise-std", type=float, default=0.0,
                        help="optional Gaussian noise on action dims 0..5 for data coverage")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.device == "auto":
        device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)

    ckpt_path = Path(args.checkpoint).expanduser()
    if args.mode != "auto" and str(ckpt_path) == str(ROOT / "runs" / "platonic_intact.pt"):
        ckpt_path = ROOT / "runs" / f"{args.mode}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, payload = load_trained_model(ckpt_path, device)
    model.eval()
    base_mode = str(payload.get("mode") or args.mode)
    if base_mode not in ("platonic_intact", "frame_align"):
        raise ValueError(
            f"Base model mode={base_mode!r} is text-conditioned only for "
            "platonic_intact/frame_align; visual_intact is not supported here."
        )
    siglip = SigLIPEmbedder(device=str(device))
    p_mean = to_numpy(payload["proprio_mean"])
    p_std = to_numpy(payload["proprio_std"])

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = parse_tasks(args.tasks)
    meta: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "mode": str(payload.get("mode") or args.mode),
        "motion_horizon": int(args.motion_horizon),
        "replan_every": int(args.replan_every),
        "settle_steps": int(args.settle_steps),
        "n_init": int(args.n_init),
        "max_steps": int(args.max_steps),
        "action_noise_std": float(args.action_noise_std),
        "tasks": [],
        "vel_units": "m/s",
        "pos_units": "m",
    }
    print(f"device={device} checkpoint={ckpt_path} out_dir={out_dir}", flush=True)

    for ti, (suite_name, task_idx) in enumerate(tasks):
        print(f"[{ti + 1}/{len(tasks)}] collecting {suite_name}:{task_idx}", flush=True)
        shard, info = collect_task(
            suite_name, task_idx, ti, model, payload, siglip, device, args,
            p_mean, p_std, args.motion_horizon,
        )
        shard_name = f"task_{ti:02d}_{suite_name}_{task_idx}.npz"
        np.savez_compressed(out_dir / shard_name, **shard)
        info["shard"] = shard_name
        meta["tasks"].append(info)
        with open(out_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(
            f"  saved {shard_name}: frames={info['num_frames']} objects={info['num_objects']} ({info['obj_names']})",
            flush=True,
        )

    total_frames = sum(t["num_frames"] for t in meta["tasks"])
    print(f"Done. {len(meta['tasks'])} tasks, {total_frames} frames saved under {out_dir}", flush=True)


if __name__ == "__main__":
    main()

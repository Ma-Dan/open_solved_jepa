#!/usr/bin/env python3
"""Train / evaluate the object-pose & motion side-head with a frozen JEPA backbone.

The base model (UnifiedPlatonicJEPA checkpoint, e.g. runs/platonic_intact.pt)
is fully frozen: only the object-query decoder / side-head is optimized.

Data format expected: directory produced by src/collect_side_head_data.py
(one compressed task_*.npz shard per task + meta.json).

Example (GPU machine):
    python src/collect_side_head_data.py --tasks all --out-dir runs/side_head_data
    python src/train_object_side_head.py \
        --data-dir runs/side_head_data --output runs/side_head.pt \
        --epochs 30 --batch-size 32 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from object_side_head import (  # noqa: E402
    ObjectPoseMotionSideHead,
    SideHeadConfig,
    extract_frozen_features,
    load_base_model_for_side_head,
    load_side_head,
    save_side_head,
)

try:
    from scipy.optimize import linear_sum_assignment as _lsa
except ImportError:  # pragma: no cover
    _lsa = None


def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if _lsa is not None:
        return _lsa(cost)
    # tiny greedy fallback
    cost = cost.copy()
    rows, cols = [], []
    for _ in range(min(cost.shape)):
        r, c = np.unravel_index(np.argmin(cost), cost.shape)
        if not np.isfinite(cost[r, c]):
            break
        rows.append(r)
        cols.append(c)
        cost[r, :] = np.inf
        cost[:, c] = np.inf
    return np.array(rows), np.array(cols)


def to_numpy(x: Any, dtype=np.float32) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(x, dtype=dtype)


def load_shards(data_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"meta.json not found in {data_dir}")
    meta = json.load(open(meta_path))
    shards = []
    for task_info in meta["tasks"]:
        shard_path = data_dir / task_info["shard"]
        with np.load(shard_path) as z:
            shard = {k: z[k] for k in z.files}
        shard["_task_info"] = task_info
        shards.append(shard)
    if not shards:
        raise RuntimeError(f"No shards found in {data_dir}")

    max_obj = max(int(s["_task_info"]["num_objects"]) for s in shards)
    keys_plain = [
        "agentview", "wrist", "proprio", "task", "episode", "step",
        "eef_pos", "action",
    ]
    data: dict[str, np.ndarray] = {k: [] for k in keys_plain}
    data["obj_pos"] = []
    data["obj_vel"] = []
    data["vel_mask"] = []
    data["obj_mask"] = []
    for s in shards:
        info = s["_task_info"]
        n = len(s["step"])
        m = int(info["num_objects"])
        for k in keys_plain:
            data[k].append(s[k])
        pos = np.zeros((n, max_obj, 3), dtype=np.float32)
        vel = np.zeros((n, max_obj, 3), dtype=np.float32)
        mask = np.zeros((n, max_obj), dtype=bool)
        pos[:, :m] = s["obj_pos"]
        vel[:, :m] = s["obj_vel"]
        mask[:, :m] = True
        data["obj_pos"].append(pos)
        data["obj_vel"].append(vel)
        data["obj_mask"].append(mask)
        data["vel_mask"].append(s["vel_mask"].astype(bool))
    out = {k: np.concatenate(v, axis=0) for k, v in data.items()}
    meta["max_objects"] = max_obj
    return out, meta


def make_split(data: dict[str, np.ndarray], val_episodes: int) -> tuple[np.ndarray, np.ndarray]:
    task = data["task"]
    ep = data["episode"]
    train_idx, val_idx = [], []
    for t in sorted(np.unique(task).tolist()):
        t_mask = task == t
        eps = sorted(np.unique(ep[t_mask]).tolist())
        n_val = min(int(val_episodes), max(0, len(eps) - 1)) if val_episodes > 0 else 0
        val_eps = set(eps[-n_val:]) if n_val > 0 else set()
        idx_t = np.where(t_mask)[0]
        is_val = np.array([e in val_eps for e in ep[idx_t]])
        val_idx.append(idx_t[is_val])
        train_idx.append(idx_t[~is_val])
    train = np.concatenate(train_idx) if train_idx else np.zeros((0,), dtype=int)
    val = np.concatenate(val_idx) if val_idx else np.zeros((0,), dtype=int)
    return train, val


class SideHeadDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        j = int(self.indices[i])
        d = self.data
        return {
            "agentview": torch.from_numpy(np.ascontiguousarray(d["agentview"][j])),
            "wrist": torch.from_numpy(np.ascontiguousarray(d["wrist"][j])),
            "proprio": torch.from_numpy(np.ascontiguousarray(d["proprio"][j])),
            "obj_pos": torch.from_numpy(d["obj_pos"][j]),
            "obj_vel": torch.from_numpy(d["obj_vel"][j]),
            "obj_mask": torch.from_numpy(d["obj_mask"][j]),
            "vel_mask": torch.tensor(bool(d["vel_mask"][j])),
        }


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def match_batch(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[np.ndarray]]:
    """Hungarian-match predicted slots to GT objects for each sample.

    Returns per-sample (slot_indices, gt_indices) tensors and presence_targets.
    """
    pos_pred = out["pos_cm"].detach().float().cpu().numpy()
    vel_pred = out["vel_cms"].detach().float().cpu().numpy()
    pos_gt_all = (batch["obj_pos"].float() * 100.0).cpu().numpy()  # cm
    vel_gt_all = (batch["obj_vel"].float() * 100.0).cpu().numpy()  # cm/s
    mask = batch["obj_mask"].cpu().numpy()

    B = pos_pred.shape[0]
    assignments: list[tuple[torch.Tensor, torch.Tensor]] = []
    presence_targets: list[np.ndarray] = []
    for b in range(B):
        valid = np.where(mask[b])[0]
        pt = np.zeros(pos_pred.shape[1], dtype=np.float32)
        if len(valid) == 0:
            assignments.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
            presence_targets.append(pt)
            continue
        gp = pos_gt_all[b, valid]
        gv = vel_gt_all[b, valid]
        # [K, n_gt] cost; position cm + velocity cm/s
        cost = (
            np.abs(pos_pred[b][:, None, :] - gp[None, :, :]).sum(-1)
            + 0.5 * np.abs(vel_pred[b][:, None, :] - gv[None, :, :]).sum(-1)
        )
        rows, cols = linear_sum_assignment(cost)
        pt[rows] = 1.0
        assignments.append((torch.from_numpy(rows.astype(np.int64)), torch.from_numpy(valid[cols].astype(np.int64))))
        presence_targets.append(pt)
    return assignments, presence_targets


def compute_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    assignments: list[tuple[torch.Tensor, torch.Tensor]],
    presence_targets: list[np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    pos_gt = batch["obj_pos"].float() * 100.0   # cm
    vel_gt = batch["obj_vel"].float() * 100.0   # cm/s
    vel_valid = batch["vel_mask"].bool()
    B = out["pos_cm"].shape[0]

    pres_target = torch.from_numpy(np.stack(presence_targets, axis=0)).to(device)
    pres_loss = F.binary_cross_entropy_with_logits(out["presence_logit"], pres_target)

    total_pos = out["pos_cm"].new_tensor(0.0)
    total_vel = out["pos_cm"].new_tensor(0.0)
    n_pos = 0
    n_vel = 0
    for b in range(B):
        slots, gt_idx = assignments[b]
        if len(slots) == 0:
            continue
        slots = slots.to(device)
        gt_idx = gt_idx.to(device)
        total_pos = total_pos + F.smooth_l1_loss(
            out["pos_cm"][b, slots], pos_gt[b, gt_idx], beta=1.0, reduction="sum"
        )
        n_pos += len(slots) * 3
        if bool(vel_valid[b].item()):
            total_vel = total_vel + F.smooth_l1_loss(
                out["vel_cms"][b, slots], vel_gt[b, gt_idx], beta=1.0, reduction="sum"
            )
            n_vel += len(slots) * 3
    pos_loss = total_pos / max(n_pos, 1)
    vel_loss = total_vel / max(n_vel, 1)
    loss = (
        args.pos_weight * pos_loss
        + args.vel_weight * vel_loss
        + args.pres_weight * pres_loss
    )
    stats = {
        "loss": float(loss.item()),
        "pos": float(pos_loss.item()),
        "vel": float(vel_loss.item()),
        "pres": float(pres_loss.item()),
    }
    return loss, stats


def extract_features_for_batch(
    base_model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    av = batch["agentview"].to(device)
    wr = batch["wrist"].to(device)
    pr = (batch["proprio"].to(device) - p_mean) / p_std
    return extract_frozen_features(base_model, av, wr, pr)


@torch.no_grad()
def evaluate_side_head(
    base_model: torch.nn.Module,
    side_head: ObjectPoseMotionSideHead,
    loader: DataLoader,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    side_head.eval()
    pos_true_all, pos_pred_all = [], []
    vel_true_all, vel_pred_all = [], []
    pres_correct = 0
    pres_total = 0
    matched_prob, unmatched_prob = [], []
    total_losses = []

    for batch in loader:
        batch = move_batch(batch, device)
        feats = extract_features_for_batch(base_model, batch, p_mean, p_std, device)
        out = side_head(feats)
        assignments, presence_targets = match_batch(out, batch)
        loss, _ = compute_loss(out, batch, assignments, presence_targets, args, device)
        total_losses.append(float(loss.item()))

        pos_gt = batch["obj_pos"].float() * 100.0
        vel_gt = batch["obj_vel"].float() * 100.0
        vel_valid = batch["vel_mask"].bool()
        logits = out["presence_logit"]
        probs = torch.sigmoid(logits)
        pred_mask = (probs > 0.5).float()
        tgt_mask = torch.from_numpy(np.stack(presence_targets, 0)).to(device)
        pres_correct += int((pred_mask == tgt_mask).sum().item())
        pres_total += tgt_mask.numel()
        matched_prob.extend(probs[tgt_mask > 0.5].detach().cpu().tolist())
        unmatched_prob.extend(probs[tgt_mask < 0.5].detach().cpu().tolist())

        for b in range(tgt_mask.shape[0]):
            slots, gt_idx = assignments[b]
            if len(slots) == 0:
                continue
            slots_d = slots.to(device)
            gt_d = gt_idx.to(device)
            pos_true_all.append(pos_gt[b, gt_d].detach().cpu())
            pos_pred_all.append(out["pos_cm"][b, slots_d].detach().cpu())
            if bool(vel_valid[b].item()):
                vel_true_all.append(vel_gt[b, gt_d].detach().cpu())
                vel_pred_all.append(out["vel_cms"][b, slots_d].detach().cpu())

    metrics: dict[str, Any] = {"val_loss": float(np.mean(total_losses)) if total_losses else 0.0}
    if pos_true_all:
        y = torch.cat(pos_true_all, 0).numpy()
        yp = torch.cat(pos_pred_all, 0).numpy()
        r2 = 1.0 - np.sum((y - yp) ** 2) / max(np.sum((y - y.mean(0)) ** 2), 1e-12)
        metrics["pos_r2"] = float(r2)
        metrics["pos_mae_cm"] = float(np.mean(np.abs(y - yp)))
        metrics["pos_base_mae_cm"] = float(np.mean(np.abs(y - y.mean(0))))
        metrics["pos_n"] = int(len(y))
    if vel_true_all:
        y = torch.cat(vel_true_all, 0).numpy()
        yp = torch.cat(vel_pred_all, 0).numpy()
        ny = np.linalg.norm(y, axis=-1)
        nyp = np.linalg.norm(yp, axis=-1)
        active = ny > 2.0  # cm/s (>5mm per 0.25s)
        metrics["vel_r2"] = float(1.0 - np.sum((y - yp) ** 2) / max(np.sum((y - y.mean(0)) ** 2), 1e-12))
        metrics["vel_r2_zero"] = float(1.0 - np.sum((y - yp) ** 2) / max(np.sum(y ** 2), 1e-12))
        if active.any():
            cos = np.sum(y[active] * yp[active], axis=-1) / np.clip(ny[active] * nyp[active], 1e-8, None)
            metrics["vel_active_cos"] = float(cos.mean())
            metrics["vel_active_r2_zero"] = float(
                1.0 - np.sum((y[active] - yp[active]) ** 2) / max(np.sum(y[active] ** 2), 1e-12)
            )
            metrics["vel_active_frames"] = int(active.sum())
        else:
            metrics["vel_active_cos"] = 0.0
            metrics["vel_active_r2_zero"] = 0.0
            metrics["vel_active_frames"] = 0
    if pres_total > 0:
        metrics["presence_acc"] = pres_correct / pres_total
        metrics["presence_prob_matched"] = float(np.mean(matched_prob)) if matched_prob else 0.0
        metrics["presence_prob_unmatched"] = float(np.mean(unmatched_prob)) if unmatched_prob else 0.0
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "runs" / "side_head_data"))
    parser.add_argument("--output", type=str, default=str(ROOT / "runs" / "side_head.pt"))
    parser.add_argument("--base-checkpoint", type=str, default=str(ROOT / "runs" / "platonic_intact.pt"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-episodes", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)

    # side-head architecture
    parser.add_argument("--num-slots", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)

    # loss weights
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--vel-weight", type=float, default=1.0)
    parser.add_argument("--pres-weight", type=float, default=1.0)

    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--side-head-checkpoint", type=str, default="")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device_name = args.device
    device = torch.device(device_name)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir).expanduser()
    data, meta = load_shards(data_dir)
    train_idx, val_idx = make_split(data, args.val_episodes)
    if len(train_idx) == 0:
        raise RuntimeError("No training frames after split; check --val-episodes / dataset size")
    print(
        f"data: {len(train_idx)} train frames, {len(val_idx)} val frames, "
        f"max_objects={meta['max_objects']}, tasks={len(meta['tasks'])}",
        flush=True,
    )

    train_loader = DataLoader(
        SideHeadDataset(data, train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = (
        DataLoader(
            SideHeadDataset(data, val_idx),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        if len(val_idx) > 0
        else None
    )

    base_model, payload = load_base_model_for_side_head(str(Path(args.base_checkpoint).expanduser()), device)
    p_mean = torch.as_tensor(to_numpy(payload["proprio_mean"]), dtype=torch.float32, device=device)
    p_std = torch.as_tensor(to_numpy(payload["proprio_std"]), dtype=torch.float32, device=device)

    if args.eval_only:
        ckpt_path = Path(args.side_head_checkpoint).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Side-head checkpoint not found: {ckpt_path}")
        side_head, sh_payload = load_side_head(str(ckpt_path), device)
        if val_loader is None:
            raise RuntimeError("No validation frames available for --eval-only")
        metrics = evaluate_side_head(base_model, side_head, val_loader, p_mean, p_std, args, device)
        print(json.dumps(metrics, indent=2), flush=True)
        return

    cfg = SideHeadConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        num_slots=max(args.num_slots, int(meta["max_objects"])),
    )
    if cfg.num_slots < int(meta["max_objects"]):
        raise ValueError(f"--num-slots must be >= max_objects ({meta['max_objects']})")
    side_head = ObjectPoseMotionSideHead(cfg=cfg).to(device)
    n_params = sum(p.numel() for p in side_head.parameters())
    print(
        f"device={device} side_head_params={n_params / 1e6:.2f}M "
        f"base_trainable=0 (frozen {sum(p.numel() for p in base_model.parameters()) / 1e6:.2f}M)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(side_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    best_metrics: dict[str, Any] = {}
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        side_head.train()
        epoch_stats: list[dict[str, float]] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            feats = extract_features_for_batch(base_model, batch, p_mean, p_std, device)
            out = side_head(feats)
            assignments, presence_targets = match_batch(out, batch)
            loss, stats = compute_loss(out, batch, assignments, presence_targets, args, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(side_head.parameters(), 5.0)
            optimizer.step()
            epoch_stats.append(stats)
        scheduler.step()
        train_metrics = {
            k: float(np.mean([s[k] for s in epoch_stats])) for k in epoch_stats[0]
        } if epoch_stats else {}
        val_metrics: dict[str, Any] = {}
        if val_loader is not None:
            val_metrics = evaluate_side_head(base_model, side_head, val_loader, p_mean, p_std, args, device)
        score = float(val_metrics.get("val_loss", train_metrics.get("loss", 0.0)))
        print(
            f"epoch {epoch:03d}/{args.epochs} train_loss={train_metrics.get('loss', 0):.4f} "
            f"(pos={train_metrics.get('pos', 0):.3f} vel={train_metrics.get('vel', 0):.3f}) "
            + (
                f"val_loss={val_metrics.get('val_loss', 0):.4f} "
                f"val_pos_R2={val_metrics.get('pos_r2', 0):+.3f} "
                f"val_pos_MAE={val_metrics.get('pos_mae_cm', 0):.2f}cm "
                f"val_vel_cos={val_metrics.get('vel_active_cos', 0):+.3f} "
                f"val_pres_acc={val_metrics.get('presence_acc', 0):.3f}"
                if val_loader is not None else ""
            )
            + f" elapsed={time.time() - t_start:.1f}s",
            flush=True,
        )
        if val_loader is None or score < best_score:
            best_score = score
            best_metrics = val_metrics
            save_side_head(
                str(output_path),
                side_head,
                base_checkpoint=str(Path(args.base_checkpoint).expanduser()),
                epoch=epoch,
                metrics={**train_metrics, **val_metrics},
                extra={
                    "data_dir": str(data_dir),
                    "num_objects_max": int(meta["max_objects"]),
                    "val_episodes": int(args.val_episodes),
                },
            )
            print(f"  saved checkpoint -> {output_path}", flush=True)

    print(f"Training complete. best_metrics={json.dumps(best_metrics)}", flush=True)


if __name__ == "__main__":
    main()

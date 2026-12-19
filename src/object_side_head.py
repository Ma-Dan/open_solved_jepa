"""Frozen-backbone object-position / motion side-head prototype.

This module attaches an object-centric query decoder on top of the frozen
UnifiedPlatonicJEPA encoder. The backbone (encoder + projector) is never
updated; only the side-head parameters are trainable.

Side-head outputs per learned object slot (K slots):
    pos_cm        : [B, K, 3]   world-frame position in centimeters
    vel_cms       : [B, K, 3]   velocity in centimeters / second
    presence_logit: [B, K]      object-slot existence logit

The spatial tokens come from the frozen ResNet18 feature maps f2 (16x16) and
f3 (8x8) of both cameras, plus the frozen global latent z_t (256-D).
"""

from __future__ import annotations

import glob
import importlib
import importlib.util
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_optional_ml_deps() -> None:
    """Append a sibling py-same-version conda env providing transformers if needed."""
    if importlib.util.find_spec("transformers") is not None:
        return
    major, minor = sys.version_info.major, sys.version_info.minor
    envs_dir = Path(sys.prefix).parent
    candidates: list[tuple[tuple[int, ...], Path]] = []
    for sp in glob.glob(str(envs_dir / "*" / "lib" / f"python{major}.{minor}" / "site-packages")):
        sp_path = Path(sp).resolve()
        if not all((sp_path / name).is_dir() for name in ("transformers", "tokenizers", "safetensors")):
            continue
        versions = []
        for dist in sp_path.glob("transformers-*.dist-info"):
            m = re.search(r"transformers-([0-9][^-]*)\.dist-info", dist.name)
            if m:
                versions.append(tuple(int(x) for x in re.findall(r"\d+", m.group(1))))
        candidates.append((max(versions) if versions else (), sp_path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, sp_path in candidates:
        if str(sp_path) in sys.path:
            continue
        sys.path.append(str(sp_path))
        try:
            importlib.import_module("transformers")
            return
        except Exception:
            sys.path.remove(str(sp_path))
            for mod_name in [m for m in sys.modules if m.split(".")[0] in ("transformers", "tokenizers", "safetensors")]:
                sys.modules.pop(mod_name, None)


# ---------------------------------------------------------------------------
# Frozen base-model feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_frozen_features(
    base_model: nn.Module,
    agentview: torch.Tensor,
    wrist: torch.Tensor,
    proprio: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Replicate UnifiedPlatonicJEPA.encode_single plus spatial maps.

    agentview / wrist: [B, 3, H, W] uint8 or float in [0, 1].
    proprio: [B, 12] normalized proprioception (same normalization as training).
    Returns z [B,256], h [B,256], f2 [2B,128,16,16], f3 [2B,256,8,8].
    The first B rows of f2/f3 are agentview and the last B are wrist.
    """
    enc = base_model.encoder
    both = torch.cat([agentview, wrist], dim=0)
    if both.dtype == torch.uint8:
        x = both.float().div_(255.0)
    else:
        x = both.float()
    x = (x - enc.img_mean) / enc.img_std
    f2, f3 = enc.trunk(x)
    kp = enc.spatial_softmax(enc.kp_reduce(f2))
    ctx = f3.mean(dim=(-2, -1))
    cam_feats = torch.cat([kp, ctx], dim=-1)
    f_av, f_wr = cam_feats.chunk(2, dim=0)
    f_pr = enc.proprio_mlp(proprio.float())
    h = enc.fuse(torch.cat([f_av, f_wr, f_pr], dim=-1))
    z = base_model.projector(h)
    return {"z": z, "h": h, "f2": f2, "f3": f3}


# ---------------------------------------------------------------------------
# Side-head architecture
# ---------------------------------------------------------------------------

@dataclass
class SideHeadConfig:
    d_model: int = 256
    n_layers: int = 3
    n_heads: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1
    num_slots: int = 10
    f2_channels: int = 128
    f3_channels: int = 256
    f2_grid: int = 16
    f3_grid: int = 8
    z_dim: int = 256


class SpatialTokenEmbedding(nn.Module):
    """Project frozen f2/f3 feature maps from both cameras into transformer tokens."""

    def __init__(self, cfg: SideHeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.proj2 = nn.Conv2d(cfg.f2_channels, d, kernel_size=1)
        self.proj3 = nn.Conv2d(cfg.f3_channels, d, kernel_size=1)
        self.pos2 = nn.Parameter(torch.randn(cfg.f2_grid * cfg.f2_grid, d) * 0.02)
        self.pos3 = nn.Parameter(torch.randn(cfg.f3_grid * cfg.f3_grid, d) * 0.02)
        self.cam_emb = nn.Parameter(torch.zeros(2, d))       # agentview / wrist
        self.scale_emb = nn.Parameter(torch.zeros(2, d))     # f2 / f3
        self.out_norm = nn.LayerNorm(d)

    def _tokens(
        self,
        feat: torch.Tensor,
        proj: nn.Conv2d,
        pos: torch.Tensor,
        scale_emb: torch.Tensor,
    ) -> torch.Tensor:
        b2 = feat.shape[0]
        b = b2 // 2
        tok = proj(feat).flatten(2).transpose(1, 2)  # [2B, G, d]
        tok = tok + pos.unsqueeze(0) + scale_emb.view(1, 1, -1)
        av, wr = tok[:b], tok[b:]
        av = av + self.cam_emb[0].view(1, 1, -1)
        wr = wr + self.cam_emb[1].view(1, 1, -1)
        return torch.cat([av, wr], dim=1)

    def forward(self, f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        if f2.shape[-2:] != (self.cfg.f2_grid, self.cfg.f2_grid):
            raise ValueError(f"Expected f2 grid {(self.cfg.f2_grid, self.cfg.f2_grid)}, got {tuple(f2.shape[-2:])}")
        if f3.shape[-2:] != (self.cfg.f3_grid, self.cfg.f3_grid):
            raise ValueError(f"Expected f3 grid {(self.cfg.f3_grid, self.cfg.f3_grid)}, got {tuple(f3.shape[-2:])}")
        t2 = self._tokens(f2, self.proj2, self.pos2, self.scale_emb[0])
        t3 = self._tokens(f3, self.proj3, self.pos3, self.scale_emb[1])
        return self.out_norm(torch.cat([t2, t3], dim=1))


class ObjectPoseMotionSideHead(nn.Module):
    def __init__(self, cfg: SideHeadConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if cfg is None:
            cfg = SideHeadConfig(**kwargs)
        elif kwargs:
            cfg = SideHeadConfig(**{**asdict(cfg), **kwargs})
        self.cfg = cfg
        d = cfg.d_model

        self.spatial = SpatialTokenEmbedding(cfg)
        self.z_proj = nn.Linear(cfg.z_dim, d)
        self.z_norm = nn.LayerNorm(d)
        self.z_type = nn.Parameter(torch.zeros(d))
        self.memory_norm = nn.LayerNorm(d)

        layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.n_layers)
        self.query_embed = nn.Parameter(torch.randn(cfg.num_slots, d) * 0.02)
        self.out_norm = nn.LayerNorm(d)
        self.slot_mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
        )
        self.pos_head = nn.Linear(d, 3)
        self.vel_head = nn.Linear(d, 3)
        self.pres_head = nn.Linear(d, 1)

    def forward(
        self,
        features: dict[str, torch.Tensor] | None = None,
        *,
        f2: torch.Tensor | None = None,
        f3: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if features is not None:
            f2, f3, z = features["f2"], features["f3"], features["z"]
        assert f2 is not None and f3 is not None and z is not None
        b = z.shape[0]
        spatial = self.spatial(f2, f3)
        z_tok = self.z_norm(self.z_proj(z)).unsqueeze(1) + self.z_type.view(1, 1, -1)
        memory = self.memory_norm(torch.cat([z_tok, spatial], dim=1))
        tgt = self.query_embed.unsqueeze(0).expand(b, -1, -1)
        out = self.decoder(tgt, memory)
        out = self.slot_mlp(self.out_norm(out))
        return {
            "pos_cm": self.pos_head(out),
            "vel_cms": self.vel_head(out),
            "presence_logit": self.pres_head(out).squeeze(-1),
        }


# ---------------------------------------------------------------------------
# Checkpoint / inference helpers
# ---------------------------------------------------------------------------

def freeze_base_model(base_model: nn.Module) -> nn.Module:
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    return base_model


def save_side_head(
    path: str,
    side_head: ObjectPoseMotionSideHead,
    *,
    base_checkpoint: str,
    epoch: int,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "state_dict": side_head.state_dict(),
        "config": asdict(side_head.cfg),
        "base_checkpoint": str(base_checkpoint),
        "epoch": int(epoch),
        "metrics": metrics or {},
        "units": {"pos": "cm", "vel": "cm/s"},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_side_head(path: str, device: torch.device | str = "cpu") -> tuple[ObjectPoseMotionSideHead, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    head = ObjectPoseMotionSideHead(cfg=SideHeadConfig(**payload["config"]))
    head.load_state_dict(payload["state_dict"])
    head.to(device).eval()
    return head, payload


def load_base_model_for_side_head(
    base_checkpoint: str,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    # eval_offline imports dataset -> transformers; tolerate minimal envs.
    _ensure_optional_ml_deps()
    # Make sure src/ is on sys.path when imported via another script.
    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from eval_offline import load_trained_model

    model, payload = load_trained_model(Path(base_checkpoint), torch.device(device))
    freeze_base_model(model)
    return model, payload


@torch.no_grad()
def predict_objects_from_obs(
    base_model: nn.Module,
    side_head: ObjectPoseMotionSideHead,
    p_mean: np.ndarray,
    p_std: np.ndarray,
    agentview_hwc: np.ndarray,
    wrist_hwc: np.ndarray,
    proprio_raw: np.ndarray,
    device: torch.device | str,
) -> dict[str, np.ndarray]:
    """Convenience inference for one LIBERO observation (HWC uint8 images)."""
    device = torch.device(device)
    av = torch.from_numpy(np.ascontiguousarray(np.transpose(agentview_hwc, (2, 0, 1))[None])).to(device)
    wr = torch.from_numpy(np.ascontiguousarray(np.transpose(wrist_hwc, (2, 0, 1))[None])).to(device)
    p_mean_t = torch.as_tensor(p_mean, dtype=torch.float32, device=device)
    p_std_t = torch.as_tensor(p_std, dtype=torch.float32, device=device)
    pr = ((torch.from_numpy(np.asarray(proprio_raw, dtype=np.float32)[None]).to(device) - p_mean_t) / p_std_t)
    feats = extract_frozen_features(base_model, av, wr, pr)
    out = side_head(feats)
    pos = out["pos_cm"][0].float().cpu().numpy()
    vel = out["vel_cms"][0].float().cpu().numpy()
    prob = torch.sigmoid(out["presence_logit"][0]).float().cpu().numpy()
    order = np.argsort(-prob)
    return {
        "pos_cm": pos,
        "vel_cms": vel,
        "presence_prob": prob,
        "order": order,
    }

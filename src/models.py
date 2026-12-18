"""Unified JEPA + Official SADL + Pure Zero-Template Centered Tangent Alignment."""

from __future__ import annotations

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:  # pragma: no cover - fallback for minimal envs without timm
    timm = None

SADL_MODEL_DIR = Path(__file__).resolve().parent.parent / "third_party" / "SADL" / "src" / "model"
if str(SADL_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(SADL_MODEL_DIR))

from module import ARPredictor, Embedder, IntentActionActor, MLP  # type: ignore


class _TorchvisionResNet18Stages(nn.Module):
    """Minimal torchvision ResNet18 backbone matching timm features_only (stride-8/16)."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        base = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        # Register only the modules used by out_indices=(2, 3) so state_dict keys
        # match timm's features_only ResNet18 exactly (no layer4/fc parameters).
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.relu = base.relu
        self.maxpool = base.maxpool

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        return [f2, f3]


def _create_resnet18_features(pretrained: bool) -> nn.Module:
    if timm is not None:
        return timm.create_model(
            "resnet18",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3),  # stride 8 (128ch, 16x16) and stride 16 (256ch, 8x8)
        )
    return _TorchvisionResNet18Stages(pretrained=pretrained)


class SpatialSoftmax(nn.Module):
    """2D Spatial Softmax extracting exact (x, y) expected keypoint coordinates."""

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        exp_x = torch.sum(attn * self.pos_x[None, None, :], dim=-1)
        exp_y = torch.sum(attn * self.pos_y[None, None, :], dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class DualViewSpatialEncoder(nn.Module):
    """Encodes LIBERO agentview (128x128) + wrist (128x128) + 12-D proprio -> h_t in R^D."""

    def __init__(self, proprio_dim: int = 12, embed_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        self.trunk = _create_resnet18_features(pretrained)
        self.kp_reduce = nn.Conv2d(128, 64, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(16, 16)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Per camera: 64*2 = 128 spatial keypoints + 256 global pooled context = 384
        # Two cameras: 768 + proprio 128 = 896
        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(384 * 2 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def _encode_single_cam(self, img_u8_or_f: torch.Tensor) -> torch.Tensor:
        if img_u8_or_f.dtype == torch.uint8:
            x = img_u8_or_f.float().div_(255.0)
        else:
            x = img_u8_or_f.float()
        x = (x - self.img_mean) / self.img_std
        f2, f3 = self.trunk(x)
        kp = self.spatial_softmax(self.kp_reduce(f2))  # [N, 128]
        ctx = f3.mean(dim=(-2, -1))  # [N, 256]
        return torch.cat([kp, ctx], dim=-1)  # [N, 384]

    def forward(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """Accepts [B, 3, H, W] or [B, T, 3, H, W] and returns [B, D] or [B, T, D]."""
        has_time = agentview.ndim == 5
        if has_time:
            b, t = agentview.shape[:2]
            av = agentview.flatten(0, 1)
            wr = wrist.flatten(0, 1)
            pr = proprio.flatten(0, 1)
        else:
            av, wr, pr = agentview, wrist, proprio

        # Stack both views into one trunk pass for 2x GPU throughput
        both = torch.cat([av, wr], dim=0)
        cam_feats = self._encode_single_cam(both)
        f_av, f_wr = cam_feats.chunk(2, dim=0)
        f_pr = self.proprio_mlp(pr.float())
        h = self.fuse(torch.cat([f_av, f_wr, f_pr], dim=-1))

        if has_time:
            return h.reshape(b, t, -1)
        return h


class CenteredTangentAlignHead(nn.Module):
    """Pure Zero-Template Centered Tangent Alignment (`centered_siglip_cka_delta`).

    Uses ZERO hand-written antonym templates (`W_lex`) and ZERO hard-coded odd-symmetry
    tricks. Centers frozen SigLIP text embeddings using the training corpus mean `e_mean`
    only (`e_c = e(u) - e_mean`) and maps `(sg(z_t), e_c)` to a physical tangent vector
    `m_hat in T_{z_t} M_z` via a state-conditioned bilinear map that is strictly linear
    in `e_c` for any fixed visual state `z_t`:

        m_hat(z_t, u) = W_lin(e_c) + J_psi(sg(z_t)) @ P_sem(e_c)
    """

    def __init__(
        self,
        siglip_dim: int = 768,
        latent_dim: int = 256,
        fiber_rank: int = 16,
        text_mean: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.siglip_dim = siglip_dim
        self.latent_dim = latent_dim
        self.fiber_rank = fiber_rank

        if text_mean is None:
            text_mean = torch.zeros(siglip_dim)
        self.register_buffer("e_mean", text_mean.float().reshape(siglip_dim))

        # Global bias-free linear map from centered SigLIP e_c -> tangent displacement R^{latent_dim}
        self.text_linear = nn.Linear(siglip_dim, latent_dim, bias=False)

        # Low-rank semantic fiber projection (strictly linear in e_c)
        self.sem_proj = nn.Linear(siglip_dim, fiber_rank, bias=False)

        # Visual-state Jacobian frame J_psi(sg(z_t)) in R^{latent_dim x fiber_rank}
        # Conditioned ONLY on sg(z_t) so multi-phase manipulation adapts to scene state
        # while preserving exact linearity in centered text embedding e_c.
        self.state_frame = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim * fiber_rank),
        )

    def center_siglip(self, e_siglip: torch.Tensor) -> torch.Tensor:
        e = F.normalize(e_siglip.float(), dim=-1)
        return e - self.e_mean.unsqueeze(0)

    def forward(
        self,
        z_t: torch.Tensor,
        e_siglip: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_in = z_t.detach().float() if detach_state else z_t.float()
        e_c = self.center_siglip(e_siglip)
        m_lin = self.text_linear(e_c)  # [B, latent_dim]
        v_sem = self.sem_proj(e_c)     # [B, fiber_rank]
        jac = self.state_frame(z_in).view(-1, self.latent_dim, self.fiber_rank)
        m_state = torch.bmm(jac, v_sem.unsqueeze(-1)).squeeze(-1)
        m_hat = m_lin + m_state
        return m_hat, v_sem


class StaticFrameAlignHead(nn.Module):
    """Baseline (`Endpoint/Frame Alignment`): aligns static frames z_t to SigLIP text e(u)
    and predicts a static virtual endpoint z_goal_txt = MLP(e(u)), m_t = z_goal_txt - z_t.
    """

    def __init__(self, siglip_dim: int = 768, latent_dim: int = 256) -> None:
        super().__init__()
        self.state_to_text = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, siglip_dim),
        )
        self.text_to_endpoint = nn.Sequential(
            nn.Linear(siglip_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

    def project_state(self, z_t: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.state_to_text(z_t.float()), dim=-1)

    def endpoint_intent(self, z_t: torch.Tensor, e_siglip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_goal_txt = self.text_to_endpoint(F.normalize(e_siglip.float(), dim=-1))
        return z_goal_txt - z_t.float(), z_goal_txt


class UnifiedPlatonicJEPA(nn.Module):
    """Unified model supporting `visual_intact`, `frame_align`, and `platonic_intact`."""

    def __init__(
        self,
        proprio_dim: int = 12,
        embed_dim: int = 256,
        chunk_steps: int = 5,
        single_act_dim: int = 7,
        history_size: int = 3,
        siglip_dim: int = 768,
        fiber_rank: int = 16,
        text_mean: torch.Tensor | None = None,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.chunk_steps = chunk_steps
        self.single_act_dim = single_act_dim
        self.action_dim = chunk_steps * single_act_dim
        self.history_size = history_size

        self.encoder = DualViewSpatialEncoder(
            proprio_dim=proprio_dim,
            embed_dim=embed_dim,
            pretrained=pretrained_backbone,
        )
        # Official SADL / INTACT BatchNorm1d 2-layer MLP projector (h_t -> z_t)
        self.projector = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=nn.BatchNorm1d,
        )
        # Official SADL / INTACT Forward Predictor & Action Embedder
        self.action_encoder = Embedder(
            input_dim=self.action_dim,
            emb_dim=embed_dim,
        )
        self.predictor = ARPredictor(
            num_frames=history_size,
            depth=4,
            heads=8,
            mlp_dim=1024,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=embed_dim // 8,
            dropout=0.05,
        )
        self.pred_proj = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=nn.BatchNorm1d,
        )
        # Official SADL / INTACT shared 4-slot IntentActionActor: [z_t, m_t, z_t * m_t, A(a_{t-1})]
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=self.action_dim,
            hidden_dim=1024,
            depth=3,
            dropout=0.0,
            feature_layout="four_slot",
        )

        # Multimodal heads (zero hand-written templates)
        self.tangent_head = CenteredTangentAlignHead(
            siglip_dim=siglip_dim,
            latent_dim=embed_dim,
            fiber_rank=fiber_rank,
            text_mean=text_mean,
        )
        self.frame_head = StaticFrameAlignHead(
            siglip_dim=siglip_dim,
            latent_dim=embed_dim,
        )

    def encode_sequence(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, T, ...] -> (h_seq [B, T, D], z_seq [B, T, D])."""
        h_seq = self.encoder(agentview, wrist, proprio)
        b, t, d = h_seq.shape
        z_seq = self.projector(h_seq.reshape(b * t, d)).reshape(b, t, d)
        return h_seq, z_seq

    def encode_single(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, ...] -> (h [B, D], z [B, D])."""
        h = self.encoder(agentview, wrist, proprio)
        z = self.projector(h)
        return h, z

    def forward_predict(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Predict z_{1..T-1} from causal sliding windows of length <= history_size."""
        b, t, d = z_seq.shape
        act_emb = self.action_encoder(act_seq)  # [B, T, D]
        prefix = min(self.history_size, t - 1)
        starts = list(range(t - prefix))
        contexts = torch.cat([z_seq[:, i : i + prefix] for i in starts], dim=0)
        actions = torch.cat([act_emb[:, i : i + prefix] for i in starts], dim=0)
        raw = self.predictor(contexts, actions)
        proj = self.pred_proj(raw.reshape(-1, d)).reshape_as(raw)
        windows = proj.split(b, dim=0)
        pred = torch.cat([windows[0]] + [w[:, -1:] for w in windows[1:]], dim=1)
        return pred  # [B, T-1, D]

    def action_nll(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        target_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gaussian NLL + L1 diagnostics using official 4-slot IntentActionActor."""
        prev_emb = self.action_encoder(prev_action[:, None, :])[:, 0]
        mean, log_std = self.intent_actor(z.float(), intent.float(), prev_emb.float())
        mean, log_std = mean.float(), log_std.float()
        tgt = target_action.float()
        gauss_nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1_term = F.smooth_l1_loss(mean, tgt, beta=0.02)
        nll = 0.25 * gauss_nll + 2.5 * l1_term
        mae = (mean - tgt).abs().mean().detach()
        return nll, mae

    @torch.inference_mode()
    def act_direct(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
        prev_action: torch.Tensor,
        mode: str,
        e_siglip: torch.Tensor | None = None,
        z_goal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-search Direct action chunk prediction [B, K, 7], returning (actions, z_t, m_t)."""
        _, z_t = self.encode_single(agentview, wrist, proprio)
        if mode == "visual_intact":
            assert z_goal is not None
            m_t = (z_goal.float() - z_t.float()) / 5.0
        elif mode == "frame_align":
            assert e_siglip is not None
            m_t, _ = self.frame_head.endpoint_intent(z_t, e_siglip)
            m_t = m_t / 5.0
        elif mode == "platonic_intact":
            assert e_siglip is not None
            m_t, _ = self.tangent_head(z_t, e_siglip, detach_state=True)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        prev_emb = self.action_encoder(prev_action[:, None, :].float())[:, 0]
        act_flat = self.intent_actor.action_mean(z_t.float(), m_t.float(), prev_emb.float())
        act_chunk = act_flat.view(-1, self.chunk_steps, self.single_act_dim).clamp(-1.0, 1.0)
        return act_chunk, z_t, m_t

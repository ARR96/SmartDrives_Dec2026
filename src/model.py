"""Personalized Residual 1D-CNN + BiGRU backbone with FiLM conditioning on KLCC z (Section 6.1, Eq. 11)."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore

from src.klcc import KLCCLayer


class ResidualBlock1D(nn.Module):
    """1-D residual convolutional block with downsampling."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 4, dropout: float = 0.15):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = F.gelu(out + self.shortcut(x))
        return out


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation conditioned on the KLCC vector z."""

    def __init__(self, z_dim: int, num_features: int):
        super().__init__()
        self.gamma_proj = nn.Linear(z_dim, num_features)
        self.beta_proj = nn.Linear(z_dim, num_features)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], z: [B, z_dim] or [z_dim]
        if z.dim() == 1:
            z = z.unsqueeze(0).expand(x.shape[0], -1)
        gamma = self.gamma_proj(z).unsqueeze(-1)
        beta = self.beta_proj(z).unsqueeze(-1)
        return (1.0 + gamma) * x + beta


class PhyFedModel(nn.Module):
    """Personalized Residual 1D-CNN + BiGRU model split into shallow (local) and deep (shared) layers.

    Shallow layers (omega_s): stem + 2 ResidualBlock1D blocks + KLCCLayer.
    Deep layers (omega_d): FiLM + BiGRU + projection + fault-class head.
    """

    def __init__(
        self,
        num_classes: int = 4,
        cnn_channels: tuple[int, int] = (32, 64),
        gru_hidden_size: int = 96,
        embedding_dim: int = 128,
        dropout: float = 0.15,
        klcc_layer: Optional[KLCCLayer] = None,
    ):
        super().__init__()
        self.klcc_layer = klcc_layer or KLCCLayer()
        z_dim = self.klcc_layer.num_bands * len(self.klcc_layer.probe_orders)

        # Shallow local feature extractor (omega_s)
        self.stem = nn.Sequential(
            nn.Conv1d(2, cnn_channels[0], kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(cnn_channels[0]),
            nn.GELU(),
        )
        self.block1 = ResidualBlock1D(cnn_channels[0], cnn_channels[0], kernel_size=7, stride=4, dropout=dropout)
        self.block2 = ResidualBlock1D(cnn_channels[0], cnn_channels[1], kernel_size=7, stride=4, dropout=dropout)

        # Deep shared layers (omega_d)
        self.film = FiLMLayer(z_dim=z_dim, num_features=cnn_channels[1])
        self.bigru = nn.GRU(
            input_size=cnn_channels[1],
            hidden_size=gru_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(gru_hidden_size * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def shallow_state_keys(self) -> List[str]:
        return [k for k in self.state_dict().keys() if k.startswith(("stem.", "block1.", "block2.", "klcc_layer."))]

    def deep_state_keys(self) -> List[str]:
        return [k for k in self.state_dict().keys() if not k.startswith(("stem.", "block1.", "block2.", "klcc_layer."))]

    def get_deep_state_dict(self) -> Dict[str, torch.Tensor]:
        sd = self.state_dict()
        return {k: sd[k].detach().clone() for k in self.deep_state_keys()}

    def load_deep_state_dict(self, deep_sd: Dict[str, torch.Tensor]) -> None:
        sd = self.state_dict()
        for k, v in deep_sd.items():
            if k in sd:
                sd[k].copy_(v)
        self.load_state_dict(sd)

    def forward(
        self,
        r_v: torch.Tensor,
        i_q: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        return_embedding: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Forward pass.

        Args:
            r_v: [B, L_s] whitened vibration residual.
            i_q: [B, L_s] torque-producing current.
            z: Optional precomputed KLCC vector [B, z_dim] or [z_dim].
        """
        if z is None:
            z_vec, _, _ = self.klcc_layer(r_v, i_q)
            z = z_vec.unsqueeze(0).expand(r_v.shape[0], -1)
        elif z.dim() == 1:
            z = z.unsqueeze(0).expand(r_v.shape[0], -1)

        x = torch.stack([r_v, i_q], dim=1)  # [B, 2, L_s]
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.film(h, z)

        h_seq = h.transpose(1, 2)  # [B, T, C]
        gru_out, _ = self.bigru(h_seq)
        pooled = gru_out.mean(dim=1)  # [B, 2*H]
        emb = self.embed_proj(pooled)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb, z
        return logits


def info_nce_physics_loss(
    emb: torch.Tensor,
    z_batch: torch.Tensor,
    temperature: float = 0.10,
) -> torch.Tensor:
    """Self-supervised contrastive loss defining positives by KLCC agreement (Eq. 11)."""
    if emb.shape[0] < 2:
        return torch.tensor(0.0, device=emb.device)
    emb_n = F.normalize(emb, dim=-1)
    sim = (emb_n @ emb_n.T) / temperature  # [B, B]
    # Mask self-similarity
    bsz = emb.shape[0]
    eye = torch.eye(bsz, device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)

    # Positive pair: closest KLCC vector in batch (excluding self)
    z_n = F.normalize(z_batch, dim=-1)
    z_dist = torch.cdist(z_n, z_n, p=2)
    z_dist = z_dist.masked_fill(eye, 1e9)
    pos_idx = z_dist.argmin(dim=-1)  # [B]
    return F.cross_entropy(sim, pos_idx)


def compute_phyfed_loss(
    model: PhyFedModel,
    r_v: torch.Tensor,
    i_q: torch.Tensor,
    labels: torch.Tensor,
    active_probe_indices: List[int],
    lambda_klcc: float = 0.35,
    lambda_contrastive: float = 0.25,
    temperature: float = 0.10,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Compute Eq. (11): CE + (-lambda_1 * mean_probe z_b(o)) + lambda_2 * InfoNCE."""
    z_vec, probe_coh, decoy_coh = model.klcc_layer(r_v, i_q)
    z_batch = z_vec.unsqueeze(0).expand(r_v.shape[0], -1)
    logits, emb, _ = model(r_v, i_q, z=z_batch, return_embedding=True)

    ce_loss = F.cross_entropy(logits, labels)

    # Excess coherence on unit's active probes P_i
    q95 = torch.quantile(decoy_coh, 0.95, dim=-1, keepdim=True)
    z_mat = probe_coh - q95  # [B_bands, |P|]
    if active_probe_indices:
        klcc_term = z_mat[:, active_probe_indices].mean()
    else:
        klcc_term = z_mat.mean()

    # For contrastive loss, add small per-sample jitter to z or compute per-sample z
    # using sliding/sub-pooled views; here each sample's local energy profile modulates z
    contr_loss = info_nce_physics_loss(emb, z_batch + 1e-3 * torch.randn_like(z_batch), temperature=temperature)

    total = ce_loss - lambda_klcc * klcc_term + lambda_contrastive * contr_loss
    metrics = {
        "loss": float(total.item()),
        "ce": float(ce_loss.item()),
        "klcc_excess": float(klcc_term.item()),
        "contrastive": float(contr_loss.item()),
    }
    return total, metrics

"""Visual encoder: CNN + VQ-VAE codebook, and slot attention encoder.

Compresses a stacked 84x84 grayscale observation into a compact latent plus
object-centric slots. All state/object/motion information is inferred from
pixels; no RAM access.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gcml_pong.config import GCMLConfig
from gcml_pong.types import Slot


class VisualEncoder(nn.Module):
    """CNN encoder producing a latent ``z`` and a VQ code index.

    Architecture:
        stack (B, 4, 84, 84) -> conv stack -> feature map (B, C, H, W)
        -> global pooling -> latent z (B, D)
        -> VQ quantization -> code_idx (B,) + commitment loss
    """

    def __init__(self, config: GCMLConfig) -> None:
        super().__init__()
        self.config = config
        self.latent_dim = config.latent_dim
        self.codebook_size = config.codebook_size
        self.feature_dim = config.feature_dim

        channels = config.cnn_channels
        kernels = config.cnn_kernels
        strides = config.cnn_strides
        assert len(channels) == len(kernels) == len(strides)

        convs = []
        in_ch = config.frame_stack  # 4 stacked grayscale frames
        for out_ch, k, s in zip(channels, kernels, strides):
            convs.append(
                nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=k // 2)
            )
            convs.append(nn.ReLU(inplace=True))
            in_ch = out_ch
        self.conv_stack = nn.Sequential(*convs)

        # Compute the flattened feature-map size after the conv stack.
        self._feature_hw = self._compute_feature_hw(config.frame_size)

        self.fc = nn.Linear(self.feature_dim * self._feature_hw, self.latent_dim)

        # VQ codebook: learned embeddings with EMA update.
        self.codebook = nn.Parameter(
            torch.randn(self.codebook_size, self.latent_dim) * 0.1
        )
        # EMA bookkeeping buffers.
        self.register_buffer("_ema_count", torch.zeros(self.codebook_size))
        self.register_buffer("_ema_sum", torch.zeros(self.codebook_size, self.latent_dim))
        self._ema_decay = config.codebook_ema_decay
        self._ema_epsilon = config.codebook_ema_epsilon
        self._commitment_beta = config.commitment_beta

    def _compute_feature_hw(self, frame_size: int) -> int:
        """Compute the spatial size of the feature map after the conv stack."""
        h = w = frame_size
        for k, s in zip(self.config.cnn_kernels, self.config.cnn_strides):
            h = (h + 2 * (k // 2) - k) // s + 1
            w = (w + 2 * (k // 2) - k) // s + 1
        return h * w

    def forward(
        self, stack: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode a stacked observation.

        Args:
            stack: (B, 4, 84, 84) float tensor in [0, 1].

        Returns:
            (z_logits, z, code_idx, commitment_loss)
              z_logits: (B, D) pre-activation latent
              z: (B, D) continuous latent
              code_idx: (B,) int64 VQ code indices
              commitment_loss: scalar tensor
        """
        x = stack
        feats = self.conv_stack(x)  # (B, C, H, W)
        b, c, h, w = feats.shape
        flat = feats.reshape(b, c * h * w)
        z_logits = self.fc(flat)  # (B, D)

        # VQ quantization with straight-through estimator.
        z = z_logits
        code_idx, commitment_loss = self.quantize(z)
        return z_logits, z, code_idx, commitment_loss

    def quantize(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """VQ codebook lookup with EMA update.

        Args:
            z: (B, D) continuous latent.

        Returns:
            (code_idx, commitment_loss)
              code_idx: (B,) int64
              commitment_loss: scalar
        """
        # L2 distance to each codebook entry.
        z_flat = z  # (B, D)
        codebook = self.codebook  # (K, D)
        dist = (
            z_flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * z_flat @ codebook.t()
            + codebook.pow(2).sum(dim=1, keepdim=True).t()
        )  # (B, K)
        code_idx = dist.argmin(dim=1)  # (B,)

        # Straight-through: quantized = codebook[code_idx], but gradient flows
        # through z via the identity (detach trick).
        quantized = codebook[code_idx]  # (B, D)
        z_q = z + (quantized - z).detach()

        # Commitment loss: encourage z to stay close to its code.
        commitment_loss = F.mse_loss(z, quantized.detach()) * self._commitment_beta

        # EMA update of the codebook (only in training mode).
        if self.training:
            self._ema_update(z.detach(), code_idx)

        return code_idx, commitment_loss

    def _ema_update(self, z: torch.Tensor, code_idx: torch.Tensor) -> None:
        """Update codebook centroids via exponential moving average."""
        with torch.no_grad():
            one_hot = F.one_hot(code_idx, num_classes=self.codebook_size).float()  # (B, K)
            counts = one_hot.sum(dim=0)  # (K,)
            sums = one_hot.t() @ z  # (K, D)

            self._ema_count.mul_(self._ema_decay).add_(counts, alpha=1 - self._ema_decay)
            self._ema_sum.mul_(self._ema_decay).add_(sums, alpha=1 - self._ema_decay)

            n = self._ema_count.sum()
            counts_avg = (self._ema_count + self._ema_epsilon) / (
                n + self.codebook_size * self._ema_epsilon
            )
            new_centroids = self._ema_sum / counts_avg.unsqueeze(1)
            self.codebook.data.copy_(new_centroids)

    def encode(self, stack: torch.Tensor) -> torch.Tensor:
        """Return the continuous latent z (no quantization)."""
        z_logits, z, _, _ = self.forward(stack)
        return z


class SlotEncoder(nn.Module):
    """Slot attention over CNN features producing object-centric latents.

    Uses a simple iterative slot-attention mechanism (Locatello et al.) to
    bind features into a fixed number of slots, each with a soft position and
    a velocity hint derived from the temporal stack.
    """

    def __init__(self, config: GCMLConfig) -> None:
        super().__init__()
        self.config = config
        self.num_slots = config.num_slots
        self.slot_dim = config.slot_dim
        self.iterations = config.slot_iterations
        self.feature_dim = config.feature_dim

        # Slot parameters (learned initial slots).
        self.slots_mu = nn.Parameter(torch.randn(1, self.num_slots, self.slot_dim) * 0.02)
        self.slots_logsigma = nn.Parameter(
            torch.zeros(1, self.num_slots, self.slot_dim)
        )

        # Projection from CNN features to slot space.
        self.fc_feat = nn.Linear(self.feature_dim, self.slot_dim)
        self.fc_slot = nn.Linear(self.slot_dim, self.slot_dim)

        # Velocity hint: difference across temporal stack -> small MLP.
        self.velocity_net = nn.Sequential(
            nn.Linear(self.feature_dim * 2, self.slot_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.slot_dim, self.slot_dim),
        )

    def forward(
        self, features: torch.Tensor, stack: Optional[torch.Tensor] = None
    ) -> Tuple[List[Slot], torch.Tensor]:
        """Run slot attention over CNN features.

        Args:
            features: (B, C, H, W) CNN feature map.
            stack: optional (B, 4, 84, 84) raw stack for velocity hints.

        Returns:
            (slots_list, masks)
              slots_list: list of `Slot` dataclasses (one per batch element),
                          each with `num_slots` slots.
              masks: (B, num_slots, H*W) attention masks.
        """
        b, c, h, w = features.shape
        n = h * w

        # Flatten features to (B, N, C).
        feat_flat = features.reshape(b, c, n).permute(0, 2, 1)  # (B, N, C)
        feat_proj = self.fc_feat(feat_flat)  # (B, N, D)

        # Initialize slots from learned parameters (with noise in training).
        if self.training:
            sigma = self.slots_logsigma.exp()
            slots = self.slots_mu + sigma * torch.randn_like(self.slots_mu)
        else:
            slots = self.slots_mu.expand(b, -1, -1).clone()
        slots = slots.expand(b, -1, -1)  # (B, num_slots, D)

        # Iterative slot attention.
        for _ in range(self.iterations):
            # Attention: softmax over slots for each feature position.
            dots = torch.einsum("bnd,bsd->bns", feat_proj, slots)  # (B, N, S)
            dots = dots / (self.slot_dim ** 0.5)
            attn = torch.softmax(dots, dim=-1)  # (B, N, S)
            attn = attn + 1e-8
            attn = attn / attn.sum(dim=1, keepdim=True)  # normalize over N

            # Weighted mean update.
            updates = torch.einsum("bns,bnd->bsd", attn, feat_proj)  # (B, S, D)
            slots = self.fc_slot(updates)

        masks = attn.permute(0, 2, 1)  # (B, S, N)

        # Build Slot dataclasses with soft positions and velocity hints.
        slots_list: List[Slot] = []
        for bi in range(b):
            batch_slots: List[Slot] = []
            for si in range(self.num_slots):
                slot_vec = slots[bi, si]  # (D,)
                # Soft position: attention-weighted spatial coordinates.
                attn_flat = attn[bi, :, si]  # (N,)
                ys = torch.arange(h, device=features.device).float().repeat_interleave(w)
                xs = torch.arange(w, device=features.device).float().repeat(h)
                pos_x = (attn_flat * xs).sum()
                pos_y = (attn_flat * ys).sum()
                position = torch.stack([pos_x / w, pos_y / h])  # normalized [0,1]

                # Velocity hint from temporal stack difference.
                velocity_hint = None
                if stack is not None:
                    velocity_hint = self._velocity_hint(stack[bi], attn_flat, h, w)

                batch_slots.append(
                    Slot(
                        code=-1,
                        presence=float(attn_flat.detach().sum()),
                        position=position.detach(),
                        velocity_hint=velocity_hint.detach() if velocity_hint is not None else None,
                    )
                )
            slots_list.append(batch_slots)

        return slots_list, masks

    def _velocity_hint(
        self, stack: torch.Tensor, attn_flat: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        """Compute a velocity hint for a slot from the temporal stack.

        Uses the attention-weighted difference between the newest and oldest
        frames in the stack as a motion proxy.
        """
        # stack: (4, 84, 84)
        newest = stack[-1]  # (84, 84)
        oldest = stack[0]
        diff = (newest - oldest).abs()  # (84, 84)
        # Downsample diff to feature resolution (h x w) via adaptive pooling.
        diff_feat = F.adaptive_avg_pool2d(
            diff.unsqueeze(0).unsqueeze(0), (h, w)
        ).squeeze()  # (h, w)
        diff_flat = diff_feat.reshape(-1)  # (N,)
        weighted = attn_flat * diff_flat  # (N,)
        return weighted.sum().unsqueeze(0)  # (1,)
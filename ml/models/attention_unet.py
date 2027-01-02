"""
Lightweight Attention U-Net (Oktay et al., MIDL 2018) with pixel-level predictive entropy H.

Designed for real-time 2D ultrasound brachial plexus & vascular segmentation on edge nodes
and clean ONNX / TensorRT export (standard Conv2d + BatchNorm2d + ReLU + bilinear Upsample).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_predictive_entropy(
    tensor: torch.Tensor,
    from_logits: bool = True,
    normalize: bool = True,
    eps: float = 1e-7,
    num_classes: Optional[int] = None,
) -> torch.Tensor:
    """
    Compute pixel-wise Shannon predictive entropy H from segmentation logits or probabilities.

    For binary segmentation (C == 1), treats output as Bernoulli distribution (p, 1 - p):
        H(p) = -(p * log(p) + (1 - p) * log(1 - p)) [/ log(2) if normalize]

    For multi-class segmentation (C >= 2):
        H(p) = -sum_c p_c * log(p_c) [/ log(C) if normalize]

    Args:
        tensor: Logits or probabilities of shape (B, C, H, W).
        from_logits: If True, applies sigmoid (C == 1) or softmax (C >= 2).
        normalize: If True, normalizes entropy into [0, 1] (matching APG entropy_caution_threshold).
        eps: Numerical clamping floor for log stability.
        num_classes: Optional static Python int channel count to avoid JIT/ONNX TracerWarning.

    Returns:
        Entropy map of shape (B, 1, H, W).
    """
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(tensor.shape)}")

    c_count = num_classes if num_classes is not None else tensor.shape[1]
    if c_count == 1:
        probs = torch.sigmoid(tensor) if from_logits else tensor
        p = torch.clamp(probs, min=eps, max=1.0 - eps)
        entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
        if normalize:
            entropy = entropy / math.log(2.0)
        return entropy

    probs = F.softmax(tensor, dim=1) if from_logits else tensor
    p = torch.clamp(probs, min=eps, max=1.0)
    entropy = -torch.sum(p * torch.log(p), dim=1, keepdim=True)
    if normalize:
        entropy = entropy / math.log(float(c_count))
    return entropy


class ConvBlock(nn.Module):
    """Two consecutive 3x3 Conv-BN-ReLU layers with optional spatial Dropout2d."""

    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """
    Additive soft attention gate (Oktay et al., 2018).
    Suppresses irrelevant ultrasound background clutter and highlights salient nerve/vessel regions.
    """

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class _UpAttentionStage(nn.Module):
    """Bilinear upsample + AttentionGate + skip concatenation + ConvBlock."""

    def __init__(self, g_channels: int, skip_channels: int, out_channels: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.attn = AttentionGate(
            f_g=g_channels,
            f_l=skip_channels,
            f_int=max(skip_channels // 2, 8),
        )
        self.conv = ConvBlock(g_channels + skip_channels, out_channels, dropout_p=dropout_p)

    def forward(self, g: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g_up = self.up(g)
        if not torch.jit.is_tracing() and g_up.shape[2:] != skip.shape[2:]:
            g_up = F.interpolate(g_up, size=skip.shape[2:], mode="bilinear", align_corners=False)
        gated_skip = self.attn(g_up, skip)
        return self.conv(torch.cat([gated_skip, g_up], dim=1))


class AttentionUNet(nn.Module):
    """
    Lightweight Attention U-Net for 2D ultrasound anatomical segmentation.

    Default configuration (`base_channels=32, depth=4`) uses channels [32, 64, 128, 256]
    (~2.1M parameters), suitable for <10 ms ONNX/TensorRT edge inference.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError(f"depth must be >= 2, got {depth}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.depth = depth
        self.dropout_p = dropout_p

        channels = [base_channels * (2**i) for i in range(depth)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoders = nn.ModuleList()
        prev_ch = in_channels
        for idx, ch in enumerate(channels):
            stage_drop = dropout_p if (dropout_p > 0.0 and idx >= depth - 2) else 0.0
            self.encoders.append(ConvBlock(prev_ch, ch, dropout_p=stage_drop))
            prev_ch = ch

        self.decoders = nn.ModuleList()
        for idx in range(depth - 1, 0, -1):
            stage_drop = dropout_p if (dropout_p > 0.0 and idx == depth - 1) else 0.0
            self.decoders.append(
                _UpAttentionStage(
                    g_channels=channels[idx],
                    skip_channels=channels[idx - 1],
                    out_channels=channels[idx - 1],
                    dropout_p=stage_drop,
                )
            )

        self.head = nn.Conv2d(channels[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        h = x
        for idx, enc in enumerate(self.encoders):
            h = enc(h)
            if idx < self.depth - 1:
                skips.append(h)
                h = self.pool(h)

        for dec, skip in zip(self.decoders, reversed(skips)):
            h = dec(h, skip)

        return self.head(h)

    @torch.no_grad()
    def predict_with_entropy(
        self,
        x: torch.Tensor,
        mc_samples: int = 1,
        normalize_entropy: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Run deterministic or MC-Dropout inference and return pixel-level predictive entropy H.

        Args:
            x: Input ultrasound batch (B, C_in, H, W).
            mc_samples: Number of stochastic passes. 1 = single deterministic pass; >1 = MC-Dropout.
            normalize_entropy: Normalize pixel entropy H into [0, 1].

        Returns:
            Dictionary with keys:
              - "logits": mean logits (B, C, H, W) (deterministic pass or logit of mean prob)
              - "probs": predicted probabilities (B, C, H, W)
              - "entropy": pixel-level predictive entropy H (B, 1, H, W)
              - "epistemic_mi": mutual information H(E[p]) - E[H(p)] (B, 1, H, W)
        """
        was_training = self.training
        try:
            self.eval()
            if mc_samples <= 1:
                logits = self.forward(x)
                probs = torch.sigmoid(logits) if self.num_classes == 1 else F.softmax(logits, dim=1)
                entropy = compute_predictive_entropy(logits, from_logits=True, normalize=normalize_entropy)
                return {
                    "logits": logits,
                    "probs": probs,
                    "entropy": entropy,
                    "epistemic_mi": torch.zeros_like(entropy),
                }

            # Enable only Dropout2d layers while keeping BatchNorm2d in eval mode
            for m in self.modules():
                if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                    m.train()

            prob_sum: torch.Tensor | None = None
            logit_sum: torch.Tensor | None = None
            expected_entropy_sum: torch.Tensor | None = None

            for _ in range(mc_samples):
                logits_t = self.forward(x)
                probs_t = torch.sigmoid(logits_t) if self.num_classes == 1 else F.softmax(logits_t, dim=1)
                ent_t = compute_predictive_entropy(probs_t, from_logits=False, normalize=normalize_entropy)

                logit_sum = logits_t if logit_sum is None else (logit_sum + logits_t)
                prob_sum = probs_t if prob_sum is None else (prob_sum + probs_t)
                expected_entropy_sum = ent_t if expected_entropy_sum is None else (expected_entropy_sum + ent_t)

            assert prob_sum is not None and logit_sum is not None and expected_entropy_sum is not None
            mean_probs = prob_sum / float(mc_samples)
            mean_logits = logit_sum / float(mc_samples)
            expected_entropy = expected_entropy_sum / float(mc_samples)
            total_entropy = compute_predictive_entropy(mean_probs, from_logits=False, normalize=normalize_entropy)
            epistemic_mi = torch.clamp(total_entropy - expected_entropy, min=0.0)
            return {
                "logits": mean_logits,
                "probs": mean_probs,
                "entropy": total_entropy,
                "epistemic_mi": epistemic_mi,
            }
        finally:
            self.train(was_training)

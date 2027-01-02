"""
Differentiable soft-clDice topological loss from:
  Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation",
  CVPR 2021 (https://arxiv.org/abs/2003.07311).

Preserves centerline connectivity for tubular structures (nerve roots and aberrant vessels)
during ultrasound segmentation training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Differentiable morphological min-pooling erosion using cross structuring elements."""
    if img.ndim == 4:
        p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
        p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
        return torch.min(p1, p2)
    if img.ndim == 5:
        p1 = -F.max_pool3d(-img, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0))
        p2 = -F.max_pool3d(-img, kernel_size=(1, 3, 1), stride=(1, 1, 1), padding=(0, 1, 0))
        p3 = -F.max_pool3d(-img, kernel_size=(1, 1, 3), stride=(1, 1, 1), padding=(0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)
    raise ValueError(f"soft_erode expects 4D or 5D tensor, got shape {tuple(img.shape)}")


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Differentiable morphological max-pooling dilation."""
    if img.ndim == 4:
        return F.max_pool2d(img, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    if img.ndim == 5:
        return F.max_pool3d(img, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
    raise ValueError(f"soft_dilate expects 4D or 5D tensor, got shape {tuple(img.shape)}")


def soft_open(img: torch.Tensor) -> torch.Tensor:
    """Differentiable morphological opening: dilate(erode(img))."""
    return soft_dilate(soft_erode(img))


def soft_skel(img: torch.Tensor, num_iters: int = 10) -> torch.Tensor:
    """
    Iterative differentiable soft-skeletonization (Algorithm 1, Shit et al., CVPR 2021).

    Args:
        img: Probability or binary mask tensor in [0, 1] of shape (B, C, H, W) or (B, C, D, H, W).
        num_iters: Number of morphological thinning iterations (roughly max half-width in pixels).

    Returns:
        Soft skeleton tensor in [0, 1] with the same shape as `img`.
    """
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(num_iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftSkeletonize(nn.Module):
    """Module wrapper around `soft_skel`."""

    def __init__(self, num_iters: int = 10) -> None:
        super().__init__()
        self.num_iters = num_iters

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return soft_skel(img, num_iters=self.num_iters)


def _prepare_probs_and_targets(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    from_logits: bool,
    exclude_background: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align prediction probabilities and target masks to (B, C_fg, ...) in [0, 1]."""
    num_classes = y_pred.shape[1]
    if num_classes == 1:
        probs = torch.sigmoid(y_pred) if from_logits else y_pred
        if y_true.ndim == y_pred.ndim - 1:
            target = y_true.unsqueeze(1)
        else:
            target = y_true
        target = target.to(dtype=probs.dtype)
        return probs, target

    probs = F.softmax(y_pred, dim=1) if from_logits else y_pred
    if y_true.ndim == y_pred.ndim - 1:
        target = F.one_hot(y_true.long(), num_classes=num_classes)
        perm = (0, y_pred.ndim - 1, *range(1, y_pred.ndim - 1))
        target = target.permute(*perm).to(dtype=probs.dtype)
    else:
        target = y_true.to(dtype=probs.dtype)

    if exclude_background:
        probs = probs[:, 1:]
        target = target[:, 1:]
    return probs, target


def cldice_metric(
    y_pred_probs: torch.Tensor,
    y_true: torch.Tensor,
    num_iters: int = 10,
    smooth: float = 1.0,
    exclude_background: bool = True,
) -> torch.Tensor:
    """Compute scalar soft-clDice similarity score in [0, 1] (higher is better)."""
    probs, target = _prepare_probs_and_targets(
        y_pred_probs, y_true, from_logits=False, exclude_background=exclude_background
    )
    skel_pred = soft_skel(probs, num_iters=num_iters)
    skel_true = soft_skel(target, num_iters=num_iters)

    spatial_dims = tuple(range(2, probs.ndim))
    tprec = (torch.sum(skel_pred * target, dim=spatial_dims) + smooth) / (
        torch.sum(skel_pred, dim=spatial_dims) + smooth
    )
    tsens = (torch.sum(skel_true * probs, dim=spatial_dims) + smooth) / (
        torch.sum(skel_true, dim=spatial_dims) + smooth
    )
    cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
    return cl_dice.mean()


class SoftclDiceLoss(nn.Module):
    """
    Soft-clDice topological loss: 1 - clDice(V_P, V_L) (Shit et al., CVPR 2021).
    """

    def __init__(
        self,
        num_iters: int = 10,
        smooth: float = 1.0,
        from_logits: bool = True,
        exclude_background: bool = True,
    ) -> None:
        super().__init__()
        self.num_iters = num_iters
        self.smooth = smooth
        self.from_logits = from_logits
        self.exclude_background = exclude_background

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        probs, target = _prepare_probs_and_targets(
            y_pred, y_true, from_logits=self.from_logits, exclude_background=self.exclude_background
        )
        score = cldice_metric(
            probs,
            target,
            num_iters=self.num_iters,
            smooth=self.smooth,
            exclude_background=False,  # already sliced in _prepare_probs_and_targets
        )
        return 1.0 - score


class SoftDiceclDiceLoss(nn.Module):
    """
    Combined overlap + topology loss (Shit et al., CVPR 2021, Eq. 5) with optional BCE/CE term:
        L = (1 - alpha) * L_soft_dice + alpha * L_soft_clDice + bce_weight * L_bce_or_ce
    """

    def __init__(
        self,
        alpha: float = 0.3,
        bce_weight: float = 0.5,
        num_iters: int = 10,
        smooth: float = 1.0,
        from_logits: bool = True,
        exclude_background: bool = True,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.bce_weight = bce_weight
        self.num_iters = num_iters
        self.smooth = smooth
        self.from_logits = from_logits
        self.exclude_background = exclude_background
        self.soft_cldice = SoftclDiceLoss(
            num_iters=num_iters,
            smooth=smooth,
            from_logits=from_logits,
            exclude_background=exclude_background,
        )

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        probs, target = _prepare_probs_and_targets(
            y_pred, y_true, from_logits=self.from_logits, exclude_background=self.exclude_background
        )
        spatial_dims = tuple(range(2, probs.ndim))
        inter = torch.sum(probs * target, dim=spatial_dims)
        denom = torch.sum(probs, dim=spatial_dims) + torch.sum(target, dim=spatial_dims)
        dice_score = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        cldice_loss = self.soft_cldice(y_pred, y_true)
        total = (1.0 - self.alpha) * dice_loss + self.alpha * cldice_loss

        if self.bce_weight > 0.0:
            if y_pred.shape[1] == 1:
                tgt = y_true.unsqueeze(1) if y_true.ndim == y_pred.ndim - 1 else y_true
                tgt = tgt.to(dtype=y_pred.dtype)
                if self.from_logits:
                    bce = F.binary_cross_entropy_with_logits(y_pred, tgt)
                else:
                    bce = F.binary_cross_entropy(torch.clamp(y_pred, 1e-6, 1.0 - 1e-6), tgt)
            else:
                if y_true.ndim == y_pred.ndim:
                    cls_target = torch.argmax(y_true, dim=1)
                else:
                    cls_target = y_true.long()
                if self.from_logits:
                    bce = F.cross_entropy(y_pred, cls_target)
                else:
                    bce = F.nll_loss(torch.log(torch.clamp(y_pred, 1e-6, 1.0)), cls_target)
            total = total + self.bce_weight * bce

        return total

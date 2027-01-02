"""
Training script for lightweight Attention U-Net with Shit et al. (CVPR 2021) soft-clDice
topological loss, Subject-ID anti-leakage split for Kaggle Brachial Plexus Ultrasound,
and pixel-level predictive entropy H evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.data.kaggle_bp import (  # noqa: E402
    KaggleBrachialPlexusDataset,
    SyntheticNerveDataset,
    discover_kaggle_bp_samples,
    split_by_subject_id,
)
from ml.export_onnx import export_attention_unet_to_onnx  # noqa: E402
from ml.losses.cldice import SoftDiceclDiceLoss, cldice_metric  # noqa: E402
from ml.models.attention_unet import AttentionUNet  # noqa: E402


@dataclass
class TrainConfig:
    data_dir: Optional[str] = None
    synthetic: bool = False
    output_dir: str = "ml/runs/attn_unet_bp"
    epochs: int = 20
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base_channels: int = 32
    depth: int = 4
    dropout: float = 0.1
    img_height: int = 256
    img_width: int = 256
    val_ratio: float = 0.2
    num_folds: Optional[int] = None
    fold: int = 0
    cldice_alpha: float = 0.3
    cldice_iters: int = 10
    bce_weight: float = 0.5
    mc_samples: int = 1
    entropy_caution_threshold: float = 0.42
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    export_onnx: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_binary_segmentation_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[float, float]:
    """Compute batch-averaged binary Dice and IoU, handling empty-GT/empty-Pred cleanly."""
    preds = (probs >= threshold).to(dtype=torch.float32)
    gt = (targets >= 0.5).to(dtype=torch.float32)

    inter = torch.sum(preds * gt, dim=(1, 2, 3))
    pred_sum = torch.sum(preds, dim=(1, 2, 3))
    gt_sum = torch.sum(gt, dim=(1, 2, 3))
    union = pred_sum + gt_sum - inter

    both_empty = (pred_sum == 0) & (gt_sum == 0)
    dice = torch.where(both_empty, torch.ones_like(inter), (2.0 * inter + eps) / (pred_sum + gt_sum + eps))
    iou = torch.where(both_empty, torch.ones_like(inter), (inter + eps) / (union + eps))
    return float(dice.mean().item()), float(iou.mean().item())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        bs = images.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: AttentionUNet,
    loader: DataLoader[Tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    mc_samples: int = 1,
    cldice_iters: int = 10,
    entropy_caution_threshold: float = 0.42,
) -> Dict[str, float]:
    """
    Evaluate segmentation accuracy, soft-clDice topology score, and pixel-level predictive entropy H.
    """
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_cldice = 0.0
    total_entropy_mean = 0.0
    total_entropy_p95 = 0.0
    total_uncertain_ratio = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        out = model.predict_with_entropy(images, mc_samples=mc_samples, normalize_entropy=True)
        logits = out["logits"]
        probs = out["probs"]
        entropy_map = out["entropy"]  # (B, 1, H, W) in [0, 1]

        loss = criterion(logits, masks)
        dice, iou = compute_binary_segmentation_metrics(probs, masks)
        cl_score = float(cldice_metric(probs, masks, num_iters=cldice_iters).item())

        ent_flat = entropy_map.flatten(start_dim=1)
        ent_mean = float(ent_flat.mean(dim=1).mean().item())
        ent_p95 = float(torch.quantile(ent_flat, 0.95, dim=1).mean().item())
        uncertain_ratio = float((ent_flat > entropy_caution_threshold).float().mean().item())

        bs = images.shape[0]
        total_loss += float(loss.item()) * bs
        total_dice += dice * bs
        total_iou += iou * bs
        total_cldice += cl_score * bs
        total_entropy_mean += ent_mean * bs
        total_entropy_p95 += ent_p95 * bs
        total_uncertain_ratio += uncertain_ratio * bs
        total_samples += bs

    denom = max(total_samples, 1)
    return {
        "val_loss": round(total_loss / denom, 5),
        "val_dice": round(total_dice / denom, 5),
        "val_iou": round(total_iou / denom, 5),
        "val_cldice": round(total_cldice / denom, 5),
        "val_entropy_mean": round(total_entropy_mean / denom, 5),
        "val_entropy_p95": round(total_entropy_p95 / denom, 5),
        "val_uncertain_pixel_ratio": round(total_uncertain_ratio / denom, 5),
    }


def run_training(cfg: TrainConfig) -> Dict[str, Any]:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_size = (cfg.img_height, cfg.img_width)

    if cfg.synthetic:
        train_ds, val_ds, train_subjects, val_subjects = SyntheticNerveDataset.create_splits(
            num_subjects=10,
            frames_per_subject=6,
            image_size=image_size,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
        )
    else:
        if cfg.data_dir is None:
            raise ValueError("Provide --data-dir for Kaggle BP dataset or pass --synthetic for dry run.")
        records = discover_kaggle_bp_samples(Path(cfg.data_dir))
        train_recs, val_recs, train_subjects, val_subjects = split_by_subject_id(
            records,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
            num_folds=cfg.num_folds,
            fold=cfg.fold,
        )
        train_ds = KaggleBrachialPlexusDataset(
            train_recs, image_size=image_size, augment=True, seed=cfg.seed
        )
        val_ds = KaggleBrachialPlexusDataset(
            val_recs, image_size=image_size, augment=False, seed=cfg.seed
        )

    if not set(train_subjects).isdisjoint(set(val_subjects)):
        raise RuntimeError("Subject ID leakage detected between train and validation sets.")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    model = AttentionUNet(
        in_channels=1,
        num_classes=1,
        base_channels=cfg.base_channels,
        depth=cfg.depth,
        dropout_p=cfg.dropout,
    ).to(device)

    criterion = SoftDiceclDiceLoss(
        alpha=cfg.cldice_alpha,
        bce_weight=cfg.bce_weight,
        num_iters=cfg.cldice_iters,
        from_logits=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    best_score = -1.0
    best_ckpt_path = output_dir / "best.pt"
    last_ckpt_path = output_dir / "last.pt"
    history: List[Dict[str, Any]] = []

    model_config = {
        "in_channels": 1,
        "num_classes": 1,
        "base_channels": cfg.base_channels,
        "depth": cfg.depth,
        "dropout_p": cfg.dropout,
        "image_size": [cfg.img_height, cfg.img_width],
    }

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            mc_samples=cfg.mc_samples,
            cldice_iters=cfg.cldice_iters,
            entropy_caution_threshold=cfg.entropy_caution_threshold,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        row: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "elapsed_sec": round(elapsed, 2),
            **val_metrics,
        }
        history.append(row)
        print(
            f"[Epoch {epoch:03d}/{cfg.epochs:03d}] "
            f"train_loss={row['train_loss']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | "
            f"dice={row['val_dice']:.4f} | "
            f"cldice={row['val_cldice']:.4f} | "
            f"H_mean={row['val_entropy_mean']:.4f} (p95={row['val_entropy_p95']:.4f})"
        )

        score = 0.7 * val_metrics["val_dice"] + 0.3 * val_metrics["val_cldice"]
        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "train_config": asdict(cfg),
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "metrics": row,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if score >= best_score:
            best_score = score
            torch.save(ckpt_payload, best_ckpt_path)

    metrics_path = output_dir / "metrics.json"
    summary: Dict[str, Any] = {
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }

    if cfg.export_onnx:
        best_model, ckpt_size = AttentionUNet(
            in_channels=1,
            num_classes=1,
            base_channels=cfg.base_channels,
            depth=cfg.depth,
            dropout_p=cfg.dropout,
        ), image_size
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        best_model.load_state_dict(best_ckpt["model_state_dict"])
        onnx_summary = export_attention_unet_to_onnx(
            best_model,
            output_path=output_dir / "best.onnx",
            image_size=ckpt_size,
            include_entropy=True,
            verify_ort=True,
        )
        summary["onnx"] = onnx_summary

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train lightweight Attention U-Net with soft-clDice on Kaggle BP ultrasound."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Kaggle BP dataset root or train/ directory")
    parser.add_argument("--synthetic", action="store_true", help="Run on zero-dependency synthetic nerve data")
    parser.add_argument("--output-dir", type=str, default="ml/runs/attn_unet_bp")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--img-size", type=int, nargs=2, default=[256, 256], metavar=("H", "W"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--num-folds", type=int, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cldice-alpha", type=float, default=0.3)
    parser.add_argument("--cldice-iters", type=int, default=10)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--mc-samples", type=int, default=1, help=">1 enables MC-Dropout entropy during eval")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        data_dir=args.data_dir,
        synthetic=args.synthetic,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        base_channels=args.base_channels,
        depth=args.depth,
        dropout=args.dropout,
        img_height=args.img_size[0],
        img_width=args.img_size[1],
        val_ratio=args.val_ratio,
        num_folds=args.num_folds,
        fold=args.fold,
        cldice_alpha=args.cldice_alpha,
        cldice_iters=args.cldice_iters,
        bce_weight=args.bce_weight,
        mc_samples=args.mc_samples,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        export_onnx=args.export_onnx,
    )


def main() -> None:
    cfg = parse_args()
    summary = run_training(cfg)
    print(
        f"Training complete. Train subjects={len(summary['train_subjects'])}, "
        f"Val subjects={len(summary['val_subjects'])}, Best ckpt={summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()

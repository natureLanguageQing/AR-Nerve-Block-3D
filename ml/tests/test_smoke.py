"""
Zero-data-dependency synthetic smoke tests for AR-Nerve-Block-3D ML pipeline:
  1. Lightweight Attention U-Net forward pass & gradient flow through attention gates
  2. Pixel-level predictive entropy H (binary, multi-class, and MC-Dropout)
  3. Shit et al. (CVPR 2021) soft-skeletonization & soft-clDice topological loss
  4. Kaggle BP dataset discovery, RLE mask decoding & Subject-ID anti-leakage splits
  5. End-to-end 1-epoch synthetic training run with checkpointing & entropy metrics
  6. ONNX export & ONNX Runtime shape + numerical parity verification
"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.data.kaggle_bp import (  # noqa: E402
    KaggleBrachialPlexusDataset,
    discover_kaggle_bp_samples,
    parse_kaggle_bp_filename,
    rle_decode,
    split_by_subject_id,
)
from ml.export_onnx import export_attention_unet_to_onnx  # noqa: E402
from ml.losses.cldice import (  # noqa: E402
    SoftDiceclDiceLoss,
    SoftclDiceLoss,
    cldice_metric,
    soft_skel,
)
from ml.models.attention_unet import AttentionUNet, compute_predictive_entropy  # noqa: E402
from ml.train import TrainConfig, run_training  # noqa: E402


class TestMLSmoke(unittest.TestCase):
    def test_attention_unet_forward_and_gradients(self) -> None:
        torch.manual_seed(0)
        model_bin = AttentionUNet(in_channels=1, num_classes=1, base_channels=16, depth=4, dropout_p=0.1)
        x = torch.randn(2, 1, 64, 96, requires_grad=True)
        logits = model_bin(x)
        self.assertEqual(tuple(logits.shape), (2, 1, 64, 96))
        self.assertTrue(torch.isfinite(logits).all())

        loss = logits.pow(2).mean()
        loss.backward()
        # Verify gradients flow through attention gate weights
        attn_grad = model_bin.decoders[0].attn.psi[0].weight.grad
        self.assertIsNotNone(attn_grad)
        self.assertGreater(float(attn_grad.abs().sum().item()), 0.0)

        # Multi-class forward check
        model_mc = AttentionUNet(in_channels=1, num_classes=3, base_channels=16, depth=4, dropout_p=0.0)
        x_mc = torch.randn(2, 1, 128, 128)
        logits_mc = model_mc(x_mc)
        self.assertEqual(tuple(logits_mc.shape), (2, 3, 128, 128))

    def test_pixel_predictive_entropy(self) -> None:
        # Confident logits -> near-zero normalized entropy
        confident = torch.full((1, 1, 16, 16), 12.0)
        h_conf = compute_predictive_entropy(confident, from_logits=True, normalize=True)
        self.assertEqual(tuple(h_conf.shape), (1, 1, 16, 16))
        self.assertLess(float(h_conf.max().item()), 0.01)

        # Maximally uncertain logits (0 -> p=0.5) -> normalized entropy ~ 1.0
        uncertain = torch.zeros((1, 1, 16, 16))
        h_unc = compute_predictive_entropy(uncertain, from_logits=True, normalize=True)
        self.assertAlmostEqual(float(h_unc.mean().item()), 1.0, places=4)

        # Multi-class uniform logits -> normalized entropy ~ 1.0
        mc_uniform = torch.zeros((2, 4, 8, 8))
        h_mc = compute_predictive_entropy(mc_uniform, from_logits=True, normalize=True)
        self.assertEqual(tuple(h_mc.shape), (2, 1, 8, 8))
        self.assertAlmostEqual(float(h_mc.mean().item()), 1.0, places=4)

        # MC-Dropout predict_with_entropy wrapper
        model = AttentionUNet(in_channels=1, num_classes=1, base_channels=16, depth=4, dropout_p=0.2)
        model.eval()
        out = model.predict_with_entropy(torch.randn(2, 1, 64, 96), mc_samples=4)
        self.assertEqual(tuple(out["probs"].shape), (2, 1, 64, 96))
        self.assertEqual(tuple(out["entropy"].shape), (2, 1, 64, 96))
        self.assertEqual(tuple(out["epistemic_mi"].shape), (2, 1, 64, 96))
        self.assertGreaterEqual(float(out["entropy"].min().item()), 0.0)
        self.assertLessEqual(float(out["entropy"].max().item()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(out["epistemic_mi"].min().item()), 0.0)
        self.assertFalse(model.training)

    def test_soft_cldice_loss_and_topology_sensitivity(self) -> None:
        # Synthetic tubular structure (horizontal vessel)
        gt = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
        gt[:, :, 29:34, 8:56] = 1.0

        skel = soft_skel(gt, num_iters=8)
        self.assertEqual(tuple(skel.shape), (1, 1, 64, 64))
        self.assertGreaterEqual(float(skel.min().item()), 0.0)
        self.assertLessEqual(float(skel.max().item()), 1.0 + 1e-6)
        self.assertGreater(float(skel.sum().item()), 5.0)

        # Identical prediction vs broken-connectivity prediction
        pred_intact = gt.clone()
        pred_broken = gt.clone()
        pred_broken[:, :, :, 28:36] = 0.0  # sever tube centerline in the middle

        cl_loss_fn = SoftclDiceLoss(num_iters=8, smooth=1e-3, from_logits=False)
        loss_intact = float(cl_loss_fn(pred_intact, gt).item())
        loss_broken = float(cl_loss_fn(pred_broken, gt).item())
        self.assertLess(loss_intact, 0.05)
        self.assertGreater(loss_broken, loss_intact + 0.08)
        self.assertGreater(float(cldice_metric(pred_intact, gt, num_iters=8, smooth=1e-3).item()), 0.95)

        # Combined loss with empty target mask + gradient flow check
        model = AttentionUNet(in_channels=1, num_classes=1, base_channels=16, depth=4, dropout_p=0.0)
        x = torch.randn(2, 1, 64, 64)
        targets = torch.cat([gt, torch.zeros_like(gt)], dim=0)  # 1 positive + 1 empty slice
        criterion = SoftDiceclDiceLoss(alpha=0.3, bce_weight=0.5, num_iters=8, from_logits=True)
        logits = model(x)
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_sum = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_sum, 0.0)

    def test_subject_id_anti_leakage_split_and_kaggle_loader(self) -> None:
        self.assertEqual(parse_kaggle_bp_filename("12_45.tif"), (12, 45))
        self.assertIsNone(parse_kaggle_bp_filename("12_45_mask.tif"))

        # Test RLE decode (Fortran column-major order, 1-indexed)
        decoded = rle_decode("1 3 5 2", shape=(4, 3))
        self.assertEqual(decoded.shape, (4, 3))
        self.assertEqual(int(decoded.sum()), 5)
        self.assertEqual(decoded[:, 0].tolist(), [1, 1, 1, 0])
        self.assertEqual(decoded[:, 1].tolist(), [1, 1, 0, 0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            train_dir.mkdir(parents=True)

            # Create 6 synthetic subjects x 4 frames each (5 with *_mask.tif, 1 via train_masks.csv RLE)
            csv_rows = []
            for subj in range(1, 7):
                for frame in range(1, 5):
                    img_arr = np.full((84, 116), fill_value=80 + subj * 10, dtype=np.uint8)
                    Image.fromarray(img_arr, mode="L").save(train_dir / f"{subj}_{frame}.tif")
                    if subj < 6:
                        mask_arr = np.zeros((84, 116), dtype=np.uint8)
                        mask_arr[20:40, 30:60] = 255
                        Image.fromarray(mask_arr, mode="L").save(train_dir / f"{subj}_{frame}_mask.tif")
                    else:
                        csv_rows.append({"subject": subj, "img": frame, "pixels": "100 15"})

            with (root / "train_masks.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["subject", "img", "pixels"])
                writer.writeheader()
                writer.writerows(csv_rows)

            records = discover_kaggle_bp_samples(root)
            self.assertEqual(len(records), 24)

            # Holdout subject split
            tr, va, tr_subj, va_subj = split_by_subject_id(records, val_ratio=0.33, seed=42)
            self.assertTrue(set(tr_subj).isdisjoint(set(va_subj)))
            self.assertEqual({r.subject_id for r in tr}, set(tr_subj))
            self.assertEqual({r.subject_id for r in va}, set(va_subj))
            self.assertEqual(len(tr) + len(va), len(records))

            # K-fold subject split covers all subjects with zero leakage
            seen_val_subjects = set()
            for fold in range(3):
                ftr, fva, ftr_s, fva_s = split_by_subject_id(records, num_folds=3, fold=fold, seed=7)
                self.assertTrue(set(ftr_s).isdisjoint(set(fva_s)))
                self.assertEqual({r.subject_id for r in ftr}, set(ftr_s))
                self.assertEqual({r.subject_id for r in fva}, set(fva_s))
                seen_val_subjects.update(fva_s)
            self.assertEqual(seen_val_subjects, {1, 2, 3, 4, 5, 6})

            ds = KaggleBrachialPlexusDataset(tr, image_size=(64, 96), augment=True, seed=42)
            img_t, mask_t = ds[0]
            self.assertEqual(tuple(img_t.shape), (1, 64, 96))
            self.assertEqual(tuple(mask_t.shape), (1, 64, 96))
            self.assertGreaterEqual(float(img_t.min().item()), 0.0)
            self.assertLessEqual(float(img_t.max().item()), 1.0)
            self.assertTrue(set(mask_t.unique().tolist()).issubset({0.0, 1.0}))

    def test_synthetic_training_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                synthetic=True,
                output_dir=tmp,
                epochs=1,
                batch_size=8,
                lr=1e-3,
                base_channels=16,
                depth=4,
                dropout=0.1,
                img_height=64,
                img_width=96,
                cldice_alpha=0.3,
                cldice_iters=6,
                mc_samples=2,
                seed=42,
                device="cpu",
                export_onnx=False,
            )
            summary = run_training(cfg)
            self.assertTrue((Path(tmp) / "best.pt").exists())
            self.assertTrue((Path(tmp) / "last.pt").exists())
            self.assertTrue((Path(tmp) / "metrics.json").exists())
            self.assertTrue(set(summary["train_subjects"]).isdisjoint(set(summary["val_subjects"])))
            last_row = summary["history"][-1]
            self.assertTrue(np.isfinite(last_row["train_loss"]))
            self.assertTrue(0.0 <= last_row["val_entropy_mean"] <= 1.0)
            self.assertTrue(0.0 <= last_row["val_dice"] <= 1.0)
            self.assertTrue(0.0 <= last_row["val_cldice"] <= 1.0)

    def test_onnx_export_and_ort_parity(self) -> None:
        torch.manual_seed(123)
        model = AttentionUNet(in_channels=1, num_classes=1, base_channels=16, depth=4, dropout_p=0.1)
        model.eval()

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "attn_unet_smoke.onnx"
            summary = export_attention_unet_to_onnx(
                model=model,
                output_path=onnx_path,
                image_size=(64, 96),
                opset_version=17,
                dynamic_batch=True,
                dynamic_hw=False,
                include_entropy=True,
                verify_ort=True,
            )
            self.assertTrue(onnx_path.exists())
            self.assertTrue(summary["ort_verified"])
            self.assertLess(summary["max_abs_diff_primary"], 1e-4)
            self.assertLess(summary["max_abs_diff_entropy"], 1e-4)

            # Verify dynamic batch inference shapes directly with onnxruntime
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            for batch in (1, 3):
                x = np.random.default_rng(batch).random((batch, 1, 64, 96), dtype=np.float32)
                probs, entropy = sess.run(["probs", "entropy"], {"bmode": x})
                self.assertEqual(probs.shape, (batch, 1, 64, 96))
                self.assertEqual(entropy.shape, (batch, 1, 64, 96))
                self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
                self.assertTrue(np.all((entropy >= 0.0) & (entropy <= 1.0 + 1e-6)))


if __name__ == "__main__":
    unittest.main()

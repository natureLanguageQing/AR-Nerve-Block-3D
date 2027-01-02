# `ml/` — Ultrasound Nerve Segmentation Training & ONNX Export

Implements the real AI segmentation training and deployment pipeline for **AR-Nerve-Block-3D**:

- **Model (`ml/models/attention_unet.py`)**: Lightweight Attention U-Net (Oktay et al., MIDL 2018) with optional spatial Dropout2d (MC-Dropout) and normalized pixel-level predictive Shannon entropy $H \in [0, 1]$ aligned with `configs/priors/*.yaml` (`entropy_caution_threshold: 0.42`).
- **Topology Loss (`ml/losses/cldice.py`)**: Differentiable morphological soft-skeletonization (`soft_skel`) and `SoftclDiceLoss` / `SoftDiceclDiceLoss` from **Shit et al. (CVPR 2021)** to preserve nerve and aberrant-vessel centerline connectivity.
- **Anti-Leakage Dataset Loader (`ml/data/kaggle_bp.py`)**: Supports **Kaggle Ultrasound Nerve Segmentation (Brachial Plexus)** (`*_mask.tif` and `train_masks.csv` RLE masks) with strict **Subject-ID group splitting** (`split_by_subject_id`) so slices from the same patient never leak across train and validation sets.
- **ONNX Export (`ml/export_onnx.py`)**: Exports a unified graph emitting both `probs` and pixel-wise `entropy`, validated with `onnx.checker` and `onnxruntime` numerical parity checks.

## Quickstart

```bash
# 1. Install ML dependencies
pip install -r ml/requirements.txt

# 2. Run zero-data-dependency synthetic smoke test
python3 -m unittest discover -s ml/tests -t . -v

# 3. Dry-run training + ONNX export on synthetic B-mode data
python3 -m ml.train --synthetic --epochs 3 --batch-size 8 --img-size 64 96 --export-onnx

# 4. Train on Kaggle Ultrasound Nerve Segmentation dataset
python3 -m ml.train \
  --data-dir /path/to/ultrasound-nerve-segmentation \
  --epochs 30 \
  --batch-size 16 \
  --img-size 256 256 \
  --cldice-alpha 0.3 \
  --val-ratio 0.2 \
  --export-onnx

# 5. Export an existing checkpoint to ONNX
python3 -m ml.export_onnx --checkpoint ml/runs/attn_unet_bp/best.pt --output ml/runs/attn_unet_bp/best.onnx
```

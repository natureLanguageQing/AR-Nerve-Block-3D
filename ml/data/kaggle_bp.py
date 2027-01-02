"""
Kaggle Ultrasound Nerve Segmentation (Brachial Plexus) dataset loader with strict
Subject-ID anti-leakage splitting, RLE mask decoding, and a synthetic fallback generator.

Expected Kaggle directory layout (`ultrasound-nerve-segmentation`):
    data_dir/
      train/
        1_1.tif
        1_1_mask.tif
        ...
      train_masks.csv   (optional; columns: subject,img,pixels)
"""

from __future__ import annotations

import csv
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_FRAME_RE = re.compile(r"^(\d+)_(\d+)\.(tif|tiff|png|jpg|jpeg)$", re.IGNORECASE)


@dataclass(frozen=True)
class SampleRecord:
    """Metadata for a single ultrasound frame in the Brachial Plexus dataset."""

    subject_id: int
    image_id: int
    image_path: Path
    mask_path: Optional[Path] = None
    rle_pixels: Optional[str] = None


T = TypeVar("T")


def parse_kaggle_bp_filename(filename: str) -> Optional[Tuple[int, int]]:
    """
    Parse `(subject_id, image_id)` from Kaggle BP filenames like `12_45.tif`.
    Returns None for mask files (`12_45_mask.tif`) or non-matching names.
    """
    match = _FRAME_RE.match(filename)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def rle_decode(mask_rle: Optional[str], shape: Tuple[int, int] = (420, 580)) -> np.ndarray:
    """
    Decode Kaggle run-length encoded (RLE) mask into a binary uint8 array of `shape` (H, W).
    Kaggle Ultrasound Nerve Segmentation uses 1-indexed column-major (Fortran) pixel order.
    """
    height, width = shape
    mask = np.zeros(height * width, dtype=np.uint8)
    if mask_rle is None:
        return mask.reshape((height, width), order="F")
    rle_str = str(mask_rle).strip()
    if not rle_str or rle_str.lower() == "nan":
        return mask.reshape((height, width), order="F")

    tokens = rle_str.split()
    if len(tokens) % 2 != 0:
        raise ValueError(f"Malformed RLE string with odd token count ({len(tokens)})")

    starts = np.asarray(tokens[0::2], dtype=np.int64) - 1
    lengths = np.asarray(tokens[1::2], dtype=np.int64)
    for start, length in zip(starts, lengths):
        end = min(int(start + length), height * width)
        if start >= 0 and end > start:
            mask[int(start) : end] = 1
    return mask.reshape((height, width), order="F")


def _load_rle_table(csv_path: Path) -> Dict[Tuple[int, int], str]:
    table: Dict[Tuple[int, int], str] = {}
    if not csv_path.exists():
        return table
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            subj = int(row["subject"])
            img = int(row["img"])
            pixels = (row.get("pixels") or "").strip()
            table[(subj, img)] = pixels
    return table


def discover_kaggle_bp_samples(data_dir: Path) -> List[SampleRecord]:
    """
    Discover training frames and masks under `data_dir` (either dataset root or `train/` dir).
    Supports both `*_mask.tif` mask files and `train_masks.csv` RLE annotations.
    """
    root = Path(data_dir)
    train_dir = root / "train" if (root / "train").is_dir() else root
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    rle_csv = root / "train_masks.csv"
    if not rle_csv.exists():
        rle_csv = train_dir.parent / "train_masks.csv"
    rle_table = _load_rle_table(rle_csv)

    records: List[SampleRecord] = []
    for path in sorted(train_dir.iterdir()):
        if not path.is_file():
            continue
        parsed = parse_kaggle_bp_filename(path.name)
        if parsed is None:
            continue
        subj_id, img_id = parsed
        mask_candidate = path.with_name(f"{subj_id}_{img_id}_mask{path.suffix}")
        if not mask_candidate.exists():
            # Check common mask extensions
            mask_candidate = None
            for ext in (".tif", ".tiff", ".png"):
                alt = train_dir / f"{subj_id}_{img_id}_mask{ext}"
                if alt.exists():
                    mask_candidate = alt
                    break

        rle_pixels = rle_table.get((subj_id, img_id))
        if mask_candidate is None and (subj_id, img_id) not in rle_table:
            raise FileNotFoundError(
                f"Missing mask for {path.name}: expected {subj_id}_{img_id}_mask.* or entry in train_masks.csv"
            )
        records.append(
            SampleRecord(
                subject_id=subj_id,
                image_id=img_id,
                image_path=path,
                mask_path=mask_candidate,
                rle_pixels=rle_pixels,
            )
        )

    if not records:
        raise RuntimeError(f"No Kaggle BP frames (`<subject>_<img>.tif`) found in {train_dir}")
    records.sort(key=lambda r: (r.subject_id, r.image_id))
    return records


def _get_subject_id(record: object) -> int:
    if isinstance(record, dict):
        return int(record["subject_id"])
    return int(getattr(record, "subject_id"))


def split_by_subject_id(
    records: Sequence[T],
    val_ratio: float = 0.2,
    seed: int = 42,
    num_folds: Optional[int] = None,
    fold: int = 0,
) -> Tuple[List[T], List[T], List[int], List[int]]:
    """
    Strictly partition dataset records by `subject_id` so no patient/subject spans train & val.

    Args:
        records: Sequence of SampleRecord or dicts/objects with `.subject_id`.
        val_ratio: Fraction of subjects assigned to validation (ignored if `num_folds` is set).
        seed: Deterministic RNG seed for subject shuffling.
        num_folds: Optional number of subject-grouped folds (>= 2).
        fold: Validation fold index in `[0, num_folds)`.

    Returns:
        (train_records, val_records, train_subject_ids, val_subject_ids)
    """
    grouped: Dict[int, List[T]] = {}
    for rec in records:
        sid = _get_subject_id(rec)
        grouped.setdefault(sid, []).append(rec)

    subjects = sorted(grouped.keys())
    if len(subjects) < 2:
        raise ValueError(f"Need at least 2 distinct subjects for train/val split, got {len(subjects)}")

    rng = random.Random(seed)
    rng.shuffle(subjects)

    if num_folds is not None:
        if num_folds < 2:
            raise ValueError(f"num_folds must be >= 2, got {num_folds}")
        if not 0 <= fold < num_folds:
            raise ValueError(f"fold must be in [0, {num_folds}), got {fold}")
        if len(subjects) < num_folds:
            raise ValueError(f"Cannot create {num_folds} folds from only {len(subjects)} subjects")
        val_subjects_set = {s for idx, s in enumerate(subjects) if idx % num_folds == fold}
    else:
        if not 0.0 < val_ratio < 1.0:
            raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
        n_val = max(1, min(len(subjects) - 1, int(round(len(subjects) * val_ratio))))
        val_subjects_set = set(subjects[:n_val])

    train_subjects = sorted(s for s in subjects if s not in val_subjects_set)
    val_subjects = sorted(val_subjects_set)

    # Anti-leakage invariant check
    if not set(train_subjects).isdisjoint(val_subjects_set):
        raise RuntimeError("Subject ID leakage detected between train and val splits")

    train_records: List[T] = []
    val_records: List[T] = []
    for sid in train_subjects:
        train_records.extend(grouped[sid])
    for sid in val_subjects:
        val_records.extend(grouped[sid])

    return train_records, val_records, train_subjects, val_subjects


class KaggleBrachialPlexusDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset for Kaggle Ultrasound Nerve Segmentation (Brachial Plexus)."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        normalize: str = "minmax",
        seed: int = 42,
    ) -> None:
        if normalize not in ("minmax", "zscore"):
            raise ValueError(f"Unknown normalize mode: {normalize}")
        self.records = list(records)
        self.image_size = image_size  # (H, W)
        self.augment = augment
        self.normalize = normalize
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _load_image_and_mask(self, rec: SampleRecord) -> Tuple[np.ndarray, np.ndarray]:
        with Image.open(rec.image_path) as img_pil:
            gray = img_pil.convert("L")
            orig_w, orig_h = gray.size
            if rec.mask_path is not None:
                with Image.open(rec.mask_path) as m_pil:
                    mask_pil = m_pil.convert("L")
            else:
                mask_arr = rle_decode(rec.rle_pixels, shape=(orig_h, orig_w)) * 255
                mask_pil = Image.fromarray(mask_arr, mode="L")

            target_h, target_w = self.image_size
            if (orig_h, orig_w) != (target_h, target_w):
                gray = gray.resize((target_w, target_h), Image.Resampling.BILINEAR)
                mask_pil = mask_pil.resize((target_w, target_h), Image.Resampling.NEAREST)

            img_np = np.asarray(gray, dtype=np.float32) / 255.0
            mask_np = (np.asarray(mask_pil, dtype=np.float32) > 127.5).astype(np.float32)
            return img_np, mask_np

    def _apply_augment(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        # Ultrasound gain / contrast jitter
        gain = float(self.rng.uniform(0.85, 1.15))
        bias = float(self.rng.uniform(-0.06, 0.06))
        img = np.clip(img * gain + bias, 0.0, 1.0)

        # Mild multiplicative + additive speckle perturbation
        if self.rng.random() < 0.5:
            noise = self.rng.normal(0.0, 0.025, size=img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)

        return img, mask

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        img, mask = self._load_image_and_mask(rec)
        if self.augment:
            img, mask = self._apply_augment(img, mask)

        if self.normalize == "zscore":
            std = float(img.std())
            img = (img - float(img.mean())) / max(std, 1e-6)

        img_t = torch.from_numpy(img).unsqueeze(0).contiguous()
        mask_t = torch.from_numpy(mask).unsqueeze(0).contiguous()
        return img_t, mask_t


def _generate_synthetic_records(
    num_subjects: int = 10,
    frames_per_subject: int = 6,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Build deterministic subject-tagged synthetic metadata records."""
    rng = np.random.default_rng(seed)
    records: List[Dict[str, object]] = []
    for subj in range(1, num_subjects + 1):
        base_cx = float(rng.uniform(0.32, 0.68))
        base_cy = float(rng.uniform(0.32, 0.62))
        has_nerve_prob = 0.75
        for frame in range(1, frames_per_subject + 1):
            records.append(
                {
                    "subject_id": subj,
                    "image_id": frame,
                    "cx": base_cx + float(rng.uniform(-0.04, 0.04)),
                    "cy": base_cy + float(rng.uniform(-0.04, 0.04)),
                    "angle": float(rng.uniform(-0.35, 0.35)),
                    "empty": bool(rng.random() > has_nerve_prob),
                    "seed": int(seed * 1000 + subj * 100 + frame),
                }
            )
    return records


class SyntheticNerveDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """
    Zero-external-data synthetic B-mode nerve ultrasound dataset for smoke tests and dry runs.
    Generates hypoechoic brachial plexus nerve structures with hyperechoic rims and speckle.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, object]],
        image_size: Tuple[int, int] = (64, 96),
    ) -> None:
        self.records = list(records)
        self.image_size = image_size

    @classmethod
    def create_splits(
        cls,
        num_subjects: int = 10,
        frames_per_subject: int = 6,
        image_size: Tuple[int, int] = (64, 96),
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> Tuple["SyntheticNerveDataset", "SyntheticNerveDataset", List[int], List[int]]:
        records = _generate_synthetic_records(num_subjects, frames_per_subject, seed=seed)
        train_rec, val_rec, train_subj, val_subj = split_by_subject_id(
            records, val_ratio=val_ratio, seed=seed
        )
        return (
            cls(train_rec, image_size=image_size),
            cls(val_rec, image_size=image_size),
            train_subj,
            val_subj,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        h, w = self.image_size
        rng = np.random.default_rng(int(rec["seed"]))

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = xx / max(w - 1, 1)
        yn = yy / max(h - 1, 1)

        # Depth attenuation + ultrasound speckle + fascial bands
        speckle = rng.normal(0.0, 0.06, size=(h, w)).astype(np.float32)
        bmode = 0.42 - 0.14 * yn + speckle
        fascia1 = 0.22 * np.exp(-(((yn - 0.22 - 0.05 * xn) / 0.04) ** 2))
        fascia2 = 0.18 * np.exp(-(((yn - 0.78 + 0.04 * xn) / 0.05) ** 2))
        bmode = bmode + fascia1 + fascia2

        mask = np.zeros((h, w), dtype=np.float32)
        if not bool(rec["empty"]):
            cx = float(rec["cx"])
            cy = float(rec["cy"])
            ang = float(rec["angle"])
            dx = xn - cx
            dy = yn - cy
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            # Slightly elongated tubular nerve cross-section
            r_norm = np.sqrt((u / 0.13) ** 2 + (v / 0.075) ** 2)
            inside = r_norm <= 1.0
            rim = (r_norm > 0.85) & (r_norm <= 1.25)
            bmode = np.where(inside, 0.14 + 0.04 * speckle, bmode)
            bmode = np.where(rim, np.minimum(bmode + 0.24, 0.96), bmode)
            mask = inside.astype(np.float32)

        bmode = np.clip(bmode, 0.0, 1.0).astype(np.float32)
        return torch.from_numpy(bmode).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0)

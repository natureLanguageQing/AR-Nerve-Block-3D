"""
Export Attention U-Net (with pixel-level predictive entropy H) to ONNX and verify
with `onnx.checker` and `onnxruntime` numerical parity checks.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.models.attention_unet import AttentionUNet, compute_predictive_entropy  # noqa: E402


class AttentionUNetOnnxWrapper(nn.Module):
    """ONNX-friendly wrapper emitting segmentation probabilities and pixel-wise predictive entropy H."""

    def __init__(self, model: AttentionUNet, include_entropy: bool = True) -> None:
        super().__init__()
        self.model = model
        self.include_entropy = include_entropy

    def forward(self, x: torch.Tensor) -> Any:
        logits = self.model(x)
        if not self.include_entropy:
            return logits
        probs = torch.sigmoid(logits) if self.model.num_classes == 1 else F.softmax(logits, dim=1)
        entropy = compute_predictive_entropy(
            logits,
            from_logits=True,
            normalize=True,
            num_classes=self.model.num_classes,
        )
        return probs, entropy


def build_model_from_checkpoint(
    checkpoint_path: Optional[Path] = None,
    in_channels: int = 1,
    num_classes: int = 1,
    base_channels: int = 32,
    depth: int = 4,
    dropout_p: float = 0.1,
) -> Tuple[AttentionUNet, Tuple[int, int]]:
    """Instantiate AttentionUNet and load weights/metadata from checkpoint if provided."""
    image_size = (256, 256)
    state_dict = None

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
        in_channels = int(cfg.get("in_channels", in_channels))
        num_classes = int(cfg.get("num_classes", num_classes))
        base_channels = int(cfg.get("base_channels", base_channels))
        depth = int(cfg.get("depth", depth))
        dropout_p = float(cfg.get("dropout_p", dropout_p))
        if "image_size" in cfg:
            sz = cfg["image_size"]
            image_size = (int(sz[0]), int(sz[1]))
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = AttentionUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
        depth=depth,
        dropout_p=dropout_p,
    )
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model.eval()
    return model, image_size


def export_attention_unet_to_onnx(
    model: AttentionUNet,
    output_path: Path,
    image_size: Tuple[int, int] = (256, 256),
    opset_version: int = 17,
    dynamic_batch: bool = True,
    dynamic_hw: bool = False,
    include_entropy: bool = True,
    verify_ort: bool = True,
) -> Dict[str, Any]:
    """
    Export `AttentionUNet` to ONNX and optionally verify shapes & numerical parity via ONNX Runtime.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    wrapper = AttentionUNetOnnxWrapper(model_cpu, include_entropy=include_entropy).eval()

    h, w = int(image_size[0]), int(image_size[1])
    dummy = torch.randn(1, model_cpu.in_channels, h, w, dtype=torch.float32)

    input_names = ["bmode"]
    output_names = ["probs", "entropy"] if include_entropy else ["logits"]

    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None
    if dynamic_batch or dynamic_hw:
        axes: Dict[int, str] = {}
        if dynamic_batch:
            axes[0] = "batch"
        if dynamic_hw:
            axes[2] = "height"
            axes[3] = "width"
        dynamic_axes = {name: dict(axes) for name in input_names + output_names}

    export_kwargs: Dict[str, Any] = {
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, dummy, str(output_path), **export_kwargs)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    summary: Dict[str, Any] = {
        "onnx_path": str(output_path),
        "opset_version": opset_version,
        "input_shape": [1, model_cpu.in_channels, h, w],
        "output_names": output_names,
        "param_count": sum(p.numel() for p in model_cpu.parameters()),
        "file_size_mb": round(output_path.stat().st_size / (1024.0 * 1024.0), 3),
    }

    if verify_ort:
        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        test_batches = [1, 2] if dynamic_batch else [1]
        max_diff_probs = 0.0
        max_diff_entropy = 0.0
        last_shapes: Dict[str, Tuple[int, ...]] = {}

        for batch in test_batches:
            test_x = torch.rand(batch, model_cpu.in_channels, h, w, dtype=torch.float32)
            with torch.no_grad():
                pt_out = wrapper(test_x)
            ort_out = session.run(output_names, {"bmode": test_x.numpy()})

            if include_entropy:
                pt_probs, pt_ent = pt_out
                ort_probs, ort_ent = ort_out
                max_diff_probs = max(max_diff_probs, float(np.max(np.abs(pt_probs.numpy() - ort_probs))))
                max_diff_entropy = max(max_diff_entropy, float(np.max(np.abs(pt_ent.numpy() - ort_ent))))
                last_shapes = {"probs": tuple(ort_probs.shape), "entropy": tuple(ort_ent.shape)}
            else:
                max_diff_probs = max(max_diff_probs, float(np.max(np.abs(pt_out.numpy() - ort_out[0]))))
                last_shapes = {"logits": tuple(ort_out[0].shape)}

        summary["ort_verified"] = True
        summary["last_output_shapes"] = last_shapes
        summary["max_abs_diff_primary"] = round(max_diff_probs, 7)
        if include_entropy:
            summary["max_abs_diff_entropy"] = round(max_diff_entropy, 7)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Attention U-Net to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained .pt checkpoint")
    parser.add_argument("--output", type=Path, default=Path("ml/runs/attention_unet_bp.onnx"), help="Output .onnx path")
    parser.add_argument("--img-size", type=int, nargs=2, default=None, metavar=("H", "W"), help="Override spatial size")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-dynamic-batch", action="store_true")
    parser.add_argument("--dynamic-hw", action="store_true")
    parser.add_argument("--logits-only", action="store_true", help="Export raw logits instead of (probs, entropy)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, ckpt_img_size = build_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
        depth=args.depth,
    )
    img_size = (args.img_size[0], args.img_size[1]) if args.img_size is not None else ckpt_img_size
    summary = export_attention_unet_to_onnx(
        model=model,
        output_path=args.output,
        image_size=img_size,
        opset_version=args.opset,
        dynamic_batch=not args.no_dynamic_batch,
        dynamic_hw=args.dynamic_hw,
        include_entropy=not args.logits_only,
        verify_ort=True,
    )
    print(f"Exported ONNX model: {summary}")


if __name__ == "__main__":
    main()

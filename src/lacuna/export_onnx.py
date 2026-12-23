"""Export Dual-Head mmBERT to ONNX + Selective Dynamic INT8 Quantization & Parity Check."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoTokenizer

from lacuna.model import DualHeadLacuna


def export_to_onnx(ckpt_dir: Path) -> tuple[Path, Path]:
    ckpt_dir = Path(ckpt_dir)
    model = DualHeadLacuna.load_checkpoint(ckpt_dir, device="cpu")
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    sample = tokenizer(
        "DATABASE_URL=postgres://admin:secret@db.internal:5432/prod",
        return_tensors="pt",
    )
    input_ids = sample["input_ids"]
    attention_mask = sample["attention_mask"]

    fp32_path = ckpt_dir / "model_fp32.onnx"
    int8_path = ckpt_dir / "model_int8.onnx"

    print(f"[ONNX] Exporting {ckpt_dir} -> {fp32_path} ...")
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (input_ids, attention_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["span_logits", "rubric_logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "span_logits": {0: "batch", 1: "seq"},
                "rubric_logits": {0: "batch"},
            },
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )

    print(f"[ONNX] Applying dynamic INT8 quantization (MatMul/Gemm) -> {int8_path} ...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # Verify numerical parity vs PyTorch FP32
    with torch.inference_mode():
        pt_span, pt_rubric = model(input_ids, attention_mask)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for label, path in [("ONNX FP32", fp32_path), ("ONNX INT8", int8_path)]:
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        ort_span, ort_rubric = sess.run(
            None,
            {
                "input_ids": input_ids.numpy().astype(np.int64),
                "attention_mask": attention_mask.numpy().astype(np.int64),
            },
        )
        dt = (time.perf_counter() - t0) * 1000.0
        span_diff = float(np.max(np.abs(pt_span.numpy() - ort_span)))
        rubric_diff = float(np.max(np.abs(pt_rubric.numpy() - ort_rubric)))
        size_mb = path.stat().st_size / (1024 * 1024)
        print(
            f"  [{label}] size={size_mb:.1f}MB | sample_ms={dt:.1f}ms | "
            f"max_span_diff={span_diff:.4f} | max_rubric_diff={rubric_diff:.4f}"
        )

    return fp32_path, int8_path


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[2]
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "checkpoints" / "gen_5"
    export_to_onnx(target)

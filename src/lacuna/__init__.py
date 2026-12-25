"""Lacuna: Fast 100% Pure-Neural Multilingual Secret Scanner & Redactor.

Zero-PyTorch default runtime: uses `onnxruntime` + Rust `tokenizers` + pure-NumPy Linear-Chain CRF
(`mmBERT-base`, ~308 MB INT8 model, ~35 MB dependencies, ~6-15 ms CPU inference, zero regex, zero heuristics).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lacuna.redactor import AuditFinding, RedactionVault, LacunaDecision
from lacuna.taxonomy import ActionMode, DetectedSpan, PolicyConfig

__version__ = "1.3.0"

_LAZY_ONNX_EXPORTS = {
    "OnnxCRFEngine",
    "default_cache_dir",
    "default_onnx_bundle_dir",
    "download_model_bundle",
    "resolve_onnx_model_dir",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_ONNX_EXPORTS:
        from lacuna import onnx_crf_engine

        val = getattr(onnx_crf_engine, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Lacuna:
    """High-level ergonomic entrypoint for Lacuna.

    Defaults to the zero-PyTorch ONNX + NumPy CRF engine (`backend="onnx"`, ~308 MB INT8 `mmBERT-base`,
    ~6-15 ms on Apple Silicon CPU). Pass `backend="torch"`
    (requires `pip install lacuna-scanner[torch]`) to run on Apple Silicon MPS or NVIDIA CUDA GPUs.
    """

    def __init__(
        self,
        checkpoint_dir: Path | str | None = None,
        backend: str = "onnx",
        device: str | None = None,
        onnx_file: str | None = None,
        tier2_checkpoint_dir: Path | str | None = None,
    ) -> None:
        use_torch = backend == "torch" or (device in ("mps", "cuda")) or (tier2_checkpoint_dir is not None)
        if not use_torch:
            from lacuna.onnx_crf_engine import OnnxCRFEngine

            self._engine: Any = OnnxCRFEngine(model_dir=checkpoint_dir, onnx_file=onnx_file)
            self.backend = "onnx"
            self.device = self._engine.device
        else:
            from lacuna.pure_neural_engine import PureNeuralCascadeEngine, default_checkpoint_dir

            ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else default_checkpoint_dir()
            t2 = Path(tier2_checkpoint_dir) if tier2_checkpoint_dir is not None else None
            self._engine = PureNeuralCascadeEngine(tier1_ckpt=ckpt, tier2_ckpt=t2, device=device)
            self.backend = "torch"
            self.device = str(self._engine.device)

    def scan(
        self,
        text: str,
        policy: PolicyConfig | None = None,
        *,
        context: str | None = None,
    ) -> LacunaDecision:
        return self._engine.scan(text, policy, context=context)

    def redact(
        self,
        text: str,
        block_on_critical: bool = False,
        *,
        context: str | None = None,
    ) -> LacunaDecision:
        return self._engine.redact(text, block_on_critical=block_on_critical, context=context)


__all__ = [
    "ActionMode",
    "AuditFinding",
    "DetectedSpan",
    "OnnxCRFEngine",
    "PolicyConfig",
    "RedactionVault",
    "Lacuna",
    "LacunaDecision",
    "__version__",
    "default_cache_dir",
    "default_onnx_bundle_dir",
    "download_model_bundle",
    "resolve_onnx_model_dir",
]

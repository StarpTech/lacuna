"""Offline Multi-Family Teacher: Single-Pass google/gemma-4-E2B-it (Text Backbone) + LoRA Rubric Head.

Loads ONLY the text weights (`model.language_model.*`) of `google/gemma-4-E2B-it` directly via
meta-device `assign=True` (~0.5 s load, zero vision/audio tower memory overhead), injects LoRA
adapters, and pools causal hidden states via Attention Pool + Last-Token Pool into our 4-class
rubric head for soft-logit Knowledge Distillation into the tiny runtime `mmBERT-small + CRF` Guard.
Never loaded at runtime!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding

from lacuna.qwen_verifier import _inject_lora, _merge_lora_inplace
from lacuna.taxonomy import RUBRIC_FLAGS


def load_gemma4_text_backbone(model_id: str = "google/gemma-4-E2B-it") -> Gemma4TextModel:
    """Fast (~0.5s) text-only loader for multimodal Gemma-4 checkpoints (strips `model.language_model.`)."""
    cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg.use_cache = False

    with torch.device("meta"):
        backbone = Gemma4TextModel(text_cfg)

    sf_path = hf_hub_download(model_id, "model.safetensors")
    sd: dict[str, torch.Tensor] = {}
    prefix = "model.language_model."
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        has_prefix = any(k.startswith(prefix) for k in keys)
        for k in keys:
            if has_prefix:
                if k.startswith(prefix):
                    sd[k[len(prefix) :]] = f.get_tensor(k)
            else:
                sd[k] = f.get_tensor(k)

    missing, _ = backbone.load_state_dict(sd, strict=False, assign=True)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} text weights when loading {model_id}: {missing[:8]}")

    # Re-materialize non-persistent buffers (rotary inv_freq + embedding scales) on CPU
    backbone.rotary_emb = Gemma4TextRotaryEmbedding(text_cfg)
    backbone.embed_tokens.register_buffer(
        "embed_scale",
        torch.tensor(float(text_cfg.hidden_size) ** 0.5, dtype=torch.bfloat16),
        persistent=False,
    )
    if hasattr(backbone, "embed_tokens_per_layer") and hasattr(text_cfg, "hidden_size_per_layer_input"):
        backbone.embed_tokens_per_layer.register_buffer(
            "embed_scale",
            torch.tensor(float(text_cfg.hidden_size_per_layer_input) ** 0.5, dtype=torch.bfloat16),
            persistent=False,
        )

    for name, buf in backbone.named_buffers():
        if buf.device.type == "meta":
            raise RuntimeError(f"Unmaterialized meta buffer left in Gemma4TextModel: {name}")
    return backbone


class Gemma4RubricTeacher(nn.Module):
    """Single-pass google/gemma-4-E2B-it text-backbone LoRA rubric teacher for offline distillation."""

    LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def __init__(
        self,
        model_id: str = "google/gemma-4-E2B-it",
        num_rubric_labels: int = len(RUBRIC_FLAGS),
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.num_rubric_labels = num_rubric_labels
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha

        self.backbone = load_gemma4_text_backbone(model_id)
        if use_lora:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            _inject_lora(self.backbone, self.LORA_TARGETS, r=lora_r, alpha=lora_alpha)

        hidden = int(self.backbone.config.hidden_size)
        self.attn_pool = nn.Linear(hidden, 1)
        self.rubric_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_rubric_labels),
        )
        self.register_buffer("rubric_temperature", torch.tensor(1.0))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        seq = out.last_hidden_state.float()

        mask_bool = attention_mask.bool()
        attn_scores = self.attn_pool(seq).squeeze(-1).masked_fill(~mask_bool, -1e4)
        attn_w = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
        attn_pooled = torch.sum(seq * attn_w, dim=1)

        last_idx = mask_bool.long().sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(seq.size(0), device=seq.device)
        last_pooled = seq[batch_idx, last_idx]

        logits = self.rubric_head(torch.cat([attn_pooled, last_pooled], dim=-1))
        return logits / self.rubric_temperature

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pos_weight = torch.tensor([1.4, 1.8, 1.4, 1.4], device=logits.device, dtype=torch.float32)
        return F.binary_cross_entropy_with_logits(logits.float(), targets.float(), pos_weight=pos_weight)

    def merge_lora(self) -> None:
        if self.use_lora:
            _merge_lora_inplace(self.backbone)
            self.use_lora = False

    def save_checkpoint(self, out_dir: Path, extra_meta: dict[str, Any] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        trainable_state = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if ("lora_" in k) or k.startswith(("attn_pool.", "rubric_head.", "rubric_temperature"))
        }
        torch.save(trainable_state, out_dir / "gemma4_adapter_state.pt")
        meta = {
            "arch": "Gemma4RubricTeacher",
            "model_id": self.model_id,
            "num_rubric_labels": self.num_rubric_labels,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "rubric_temperature": float(self.rubric_temperature.item()),
        }
        if extra_meta:
            meta.update(extra_meta)
        (out_dir / "gemma4_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(
        cls, ckpt_dir: Path, device: torch.device | str = "cpu", merge_for_inference: bool = True
    ) -> "Gemma4RubricTeacher":
        meta = json.loads((ckpt_dir / "gemma4_config.json").read_text(encoding="utf-8"))
        model = cls(
            model_id=meta["model_id"],
            num_rubric_labels=meta["num_rubric_labels"],
            use_lora=True,
            lora_r=meta["lora_r"],
            lora_alpha=meta["lora_alpha"],
        )
        state = torch.load(ckpt_dir / "gemma4_adapter_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
        if merge_for_inference:
            model.merge_lora()
        model.to(device)
        model.eval()
        return model

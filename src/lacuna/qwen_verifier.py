"""Tier-2 Pure Neural Escalation Judge: Single-Pass Qwen3-0.6B with Built-in LoRA + Rubric Head.

Runs ZERO autoregressive generation—a single prefill forward pass (~15-35ms on M5 Pro MPS)
over causal hidden states pooled via Attention Pooling + Last-Token Pooling into our 4-class
rubric head. Supports merging LoRA weights back into base Linear layers for zero-overhead inference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from lacuna.taxonomy import RUBRIC_FLAGS


class LoRALinear(nn.Module):
    """Minimal, self-contained LoRA wrapper with exact `merge()` support."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return base_out + delta * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta_w = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.data = self.base.weight.data + delta_w.to(self.base.weight.dtype)
        return self.base


def _inject_lora(module: nn.Module, target_names: tuple[str, ...], r: int, alpha: float) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in target_names:
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
            replaced += 1
        else:
            replaced += _inject_lora(child, target_names, r, alpha)
    return replaced


def _merge_lora_inplace(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merged_linear())
        else:
            _merge_lora_inplace(child)


class Qwen3RubricVerifier(nn.Module):
    """Single-pass Qwen3-0.6B causal rubric classifier (Attention Pool + Last-Token Pool -> 4 logits)."""

    LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-0.6B",
        num_rubric_labels: int = len(RUBRIC_FLAGS),
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        dropout: float = 0.1,
        from_config_only: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.num_rubric_labels = num_rubric_labels
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha

        if from_config_only:
            cfg = AutoConfig.from_pretrained(model_id)
            cfg.use_cache = False
            self.backbone = AutoModel.from_config(cfg)
        else:
            self.backbone = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16)
            self.backbone.config.use_cache = False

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
        seq = out.last_hidden_state.float()  # (B, L, H)

        mask_bool = attention_mask.bool()
        # 1. Attention pool over all non-pad tokens (catches secrets anywhere in long prompts!)
        attn_scores = self.attn_pool(seq).squeeze(-1).masked_fill(~mask_bool, -1e4)
        attn_w = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
        attn_pooled = torch.sum(seq * attn_w, dim=1)

        # 2. Causal last-token representation (aggregates full prompt reasoning!)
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
        """Save only trainable adapter + head weights (~12 MB) for fast disk storage & reload."""
        out_dir.mkdir(parents=True, exist_ok=True)
        trainable_state = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if ("lora_" in k) or k.startswith(("attn_pool.", "rubric_head.", "rubric_temperature"))
        }
        torch.save(trainable_state, out_dir / "qwen_adapter_state.pt")
        meta = {
            "arch": "Qwen3RubricVerifier",
            "model_id": self.model_id,
            "num_rubric_labels": self.num_rubric_labels,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "rubric_temperature": float(self.rubric_temperature.item()),
        }
        if extra_meta:
            meta.update(extra_meta)
        (out_dir / "qwen_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(
        cls, ckpt_dir: Path, device: torch.device | str = "cpu", merge_for_inference: bool = True
    ) -> "Qwen3RubricVerifier":
        meta = json.loads((ckpt_dir / "qwen_config.json").read_text(encoding="utf-8"))
        model = cls(
            model_id=meta["model_id"],
            num_rubric_labels=meta["num_rubric_labels"],
            use_lora=True,
            lora_r=meta["lora_r"],
            lora_alpha=meta["lora_alpha"],
        )
        state = torch.load(ckpt_dir / "qwen_adapter_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
        if merge_for_inference:
            model.merge_lora()
        model.to(device)
        model.eval()
        return model

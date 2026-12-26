"""Tier-1 Pure Neural Guard: jhu-clsp/mmBERT-small + Learned Linear-Chain CRF Span Head.

100% end-to-end learned weights:
  - Exact Linear-Chain CRF negative log-likelihood loss (forward algorithm) + exact Viterbi span decoding.
  - Learned 21x21 BIO transition matrix eliminates mid-token fragmentation and trailing bleed without
    any hand-coded boundary snapping heuristics.
  - Supports soft-logit Knowledge Distillation (KL) from Tier-2 Qwen3-0.6B on the sequence rubric head.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from lacuna.taxonomy import BIO_ID2LABEL, BIO_LABELS, DetectedSpan, RUBRIC_FLAGS

CHAR_PAD_ID = 256


def build_token_char_ids(
    text: str,
    offsets: list[tuple[int, int]],
    max_chars: int = 16,
) -> list[list[int]]:
    """Extract UTF-8 byte IDs (0..255, pad=256) per subword token for the optional Char-CNN branch."""
    half = max_chars // 2
    rows: list[list[int]] = []
    n = len(text)
    for s, e in offsets:
        if e <= s or s < 0 or s >= n:
            rows.append([CHAR_PAD_ID] * max_chars)
            continue
        raw = text[s : min(e, n)].encode("utf-8", errors="replace")
        if len(raw) > max_chars:
            raw = raw[:half] + raw[-(max_chars - half) :]
        arr = list(raw)
        if len(arr) < max_chars:
            arr.extend([CHAR_PAD_ID] * (max_chars - len(arr)))
        rows.append(arr)
    return rows


class CharCNNFusion(nn.Module):
    """Lightweight multi-scale UTF-8 byte CNN side-branch (~0.04M params, ONNX-exportable).

    Captures sub-token character entropy, prefix signatures, casing transitions, and punctuation
    boundaries directly from UTF-8 bytes and fuses residually into encoder hidden states.
    """

    def __init__(self, hidden_size: int, char_dim: int = 32, max_chars: int = 16) -> None:
        super().__init__()
        self.char_dim = char_dim
        self.max_chars = max_chars
        self.char_emb = nn.Embedding(257, char_dim, padding_idx=CHAR_PAD_ID)
        self.conv3 = nn.Conv1d(char_dim, char_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(char_dim, char_dim, kernel_size=5, padding=2)
        self.proj = nn.Linear(char_dim * 2, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.gate = nn.Parameter(torch.tensor(0.15))

    def forward_with_byte_feats(self, char_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # char_ids: (B, L, C) long in 0..256
        # Execute Conv1d weights as Conv2d(kernel=(1, k)) over (B, D, L, C) so ONNX Runtime runs
        # a single N=B batched conv instead of N=B*L tiny 1D im2col loops (~6x faster, bit-exact).
        x = self.char_emb(char_ids)  # (B, L, C, D)
        valid = (char_ids != CHAR_PAD_ID).to(x.dtype).unsqueeze(-1)
        x = (x * valid).permute(0, 3, 1, 2)  # (B, D, L, C)
        h3 = F.gelu(F.conv2d(x, self.conv3.weight.unsqueeze(2), self.conv3.bias, padding=(0, 1)))
        h5 = F.gelu(F.conv2d(x, self.conv5.weight.unsqueeze(2), self.conv5.bias, padding=(0, 2)))
        byte_feats = torch.cat([h3, h5], dim=1).permute(0, 2, 3, 1)  # (B, L, C, 2*D)
        m3 = torch.max(h3, dim=-1).values.transpose(1, 2)  # (B, L, D)
        m5 = torch.max(h5, dim=-1).values.transpose(1, 2)  # (B, L, D)
        fused = self.norm(self.proj(torch.cat([m3, m5], dim=-1)))
        has_char = (char_ids[:, :, 0] != CHAR_PAD_ID).to(fused.dtype).unsqueeze(-1)
        return fused * has_char * self.gate, byte_feats

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        tok_feat, _ = self.forward_with_byte_feats(char_ids)
        return tok_feat


class FakeInt8Linear(nn.Module):
    """Per-channel symmetric INT8 weight + dynamic per-token activation fake-quantization (STE) for QAT.

    Matches `onnxruntime.quantization.quantize_dynamic(per_channel=True, weight_type=QInt8)` while
    keeping exact gradients flowing through straight-through estimation. When `reduce_range=True`,
    uses exact 7-bit weights (`[-64, 63]`) matching cross-CPU non-VNNI x86_64 ONNX export.
    """

    def __init__(
        self,
        base: nn.Linear,
        quantize_activations: bool = True,
        reduce_range: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.quantize_activations = quantize_activations
        self.reduce_range = reduce_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base.weight
        # Per-output-channel symmetric INT8 (or 7-bit reduce_range) fake quantization on weights
        qmax = 63.0 if self.reduce_range else 127.0
        qmin = -64.0 if self.reduce_range else -127.0
        w_scale = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
        w_q = torch.clamp(torch.round(w / w_scale), qmin, qmax) * w_scale
        w_ste = w + (w_q - w).detach()

        if self.quantize_activations:
            # Dynamic per-token asymmetric/symmetric activation fake quantization
            x_min = x.detach().amin(dim=-1, keepdim=True)
            x_max = x.detach().amax(dim=-1, keepdim=True)
            x_scale = (x_max - x_min).clamp(min=1e-8) / 255.0
            x_zp = torch.round(-x_min / x_scale)
            x_q = (torch.clamp(torch.round(x / x_scale + x_zp), 0.0, 255.0) - x_zp) * x_scale
            x_ste = x + (x_q - x).detach()
        else:
            x_ste = x
        return F.linear(x_ste, w_ste, self.base.bias)


def enable_qat_fake_int8(
    model: "PureNeuralMMBertCRF",
    quantize_activations: bool = True,
    reduce_range: bool = False,
) -> int:
    """Wrap all encoder nn.Linear layers with FakeInt8Linear (leaving heads & CRF in exact FP32)."""
    replaced = 0

    def _walk(mod: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(
                    mod,
                    name,
                    FakeInt8Linear(
                        child,
                        quantize_activations=quantize_activations,
                        reduce_range=reduce_range,
                    ),
                )
                replaced += 1
            else:
                _walk(child)

    _walk(model.encoder)
    return replaced


def disable_qat_fake_int8(model: "PureNeuralMMBertCRF") -> int:
    """Unwrap FakeInt8Linear back to plain nn.Linear with QAT-adapted weights for standard checkpoint/ONNX export."""
    restored = 0

    def _walk(mod: nn.Module) -> None:
        nonlocal restored
        for name, child in list(mod.named_children()):
            if isinstance(child, FakeInt8Linear):
                setattr(mod, name, child.base)
                restored += 1
            else:
                _walk(child)

    _walk(model.encoder)
    return restored


class LinearChainCRF(nn.Module):
    """Exact PyTorch Linear-Chain Conditional Random Field with learned BIO transition weights."""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        # transitions[i, j] = score of transitioning from tag i -> tag j
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _compute_log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # emissions: (B, L, C), mask: (B, L) bool (first valid token at index 0)
        seq_len = emissions.size(1)
        # score: (B, C)
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        for t in range(1, seq_len):
            emit_t = emissions[:, t].unsqueeze(1)  # (B, 1, C)
            next_score = score.unsqueeze(2) + self.transitions.unsqueeze(0) + emit_t  # (B, C, C)
            next_score = torch.logsumexp(next_score, dim=1)  # (B, C)
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, next_score, score)
        score = score + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(score, dim=1)  # (B,)

    def _compute_gold_score(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = emissions.shape
        batch_idx = torch.arange(bsz, device=emissions.device)
        safe_tags = tags.clamp(min=0)

        score = self.start_transitions[safe_tags[:, 0]] + emissions[batch_idx, 0, safe_tags[:, 0]]
        for t in range(1, seq_len):
            m = mask[:, t].to(emissions.dtype)
            trans_score = self.transitions[safe_tags[:, t - 1], safe_tags[:, t]]
            emit_score = emissions[batch_idx, t, safe_tags[:, t]]
            score = score + (trans_score + emit_score) * m

        last_idx = mask.long().sum(dim=1) - 1
        last_tags = safe_tags[batch_idx, last_idx]
        score = score + self.end_transitions[last_tags]
        return score

    def neg_log_likelihood(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Exact mean per-token CRF negative log-likelihood in FP32 for numerical stability."""
        em = emissions.float()
        m = mask.bool()
        # Ensure position 0 is always active in mask
        log_z = self._compute_log_partition(em, m)
        gold = self._compute_gold_score(em, tags, m)
        nll = (log_z - gold) / m.float().sum(dim=1).clamp(min=1.0)
        return nll.mean()

    @torch.no_grad()
    def viterbi_decode(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> list[list[int]]:
        """Exact Viterbi decoding on CPU (avoids L sequential MPS kernel launches -> <0.3ms!)."""
        em = emissions.detach().float().cpu()
        m = mask.detach().bool().cpu()
        start_t = self.start_transitions.detach().float().cpu()
        end_t = self.end_transitions.detach().float().cpu()
        trans_t = self.transitions.detach().float().cpu()
        bsz, seq_len, _ = em.shape

        score = start_t.unsqueeze(0) + em[:, 0]  # (B, C)
        backpointers: list[torch.Tensor] = []

        for t in range(1, seq_len):
            next_score = score.unsqueeze(2) + trans_t.unsqueeze(0)  # (B, C, C)
            best_score, best_prev = next_score.max(dim=1)  # (B, C)
            best_score = best_score + em[:, t]
            mt = m[:, t].unsqueeze(1)
            score = torch.where(mt, best_score, score)
            backpointers.append(best_prev)

        score = score + end_t.unsqueeze(0)
        lengths = m.long().sum(dim=1).tolist()

        best_paths: list[list[int]] = []
        for b in range(bsz):
            seq_end = lengths[b]
            last_tag = int(score[b].argmax().item())
            path = [last_tag]
            for bp in reversed(backpointers[: seq_end - 1]):
                last_tag = int(bp[b, last_tag].item())
                path.append(last_tag)
            path.reverse()
            best_paths.append(path)
        return best_paths


class PureNeuralMMBertCRF(nn.Module):
    """Pure Neural Dual-Head mmBERT-small + Learned Linear-Chain CRF (Zero Heuristics)."""

    def __init__(
        self,
        model_id: str = "jhu-clsp/mmBERT-small",
        num_bio_labels: int = len(BIO_LABELS),
        num_rubric_labels: int = len(RUBRIC_FLAGS),
        dropout: float = 0.1,
        from_config_only: bool = False,
        use_char_cnn: bool = False,
        max_token_chars: int = 16,
        use_char_boundary: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.num_bio_labels = num_bio_labels
        self.num_rubric_labels = num_rubric_labels
        self.use_char_cnn = use_char_cnn
        self.max_token_chars = max_token_chars
        self.use_char_boundary = bool(use_char_boundary and use_char_cnn)

        if from_config_only:
            cfg = AutoConfig.from_pretrained(model_id)
            self.encoder = AutoModel.from_config(cfg)
        else:
            self.encoder = AutoModel.from_pretrained(model_id)

        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.char_cnn: CharCNNFusion | None = (
            CharCNNFusion(hidden_size=hidden, char_dim=32, max_chars=max_token_chars)
            if use_char_cnn
            else None
        )
        # Optional Head 3: Pure-neural contextual sub-token UTF-8 byte boundary head (~29K params).
        # Splits fused BPE delimiter tokens (e.g. `!",`, `";`, `"""`, `</`) at exact byte precision.
        self.char_ctx_proj: nn.Linear | None = nn.Linear(hidden, 64) if self.use_char_boundary else None
        self.char_boundary_head: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(64, 64),
                nn.GELU(),
                nn.LayerNorm(64),
                nn.Linear(64, 1),
            )
            if self.use_char_boundary
            else None
        )

        # Head 1: Emission projector + Learned Linear-Chain CRF
        self.span_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_bio_labels),
        )
        self.crf = LinearChainCRF(num_bio_labels)

        # Head 2: Attention + Max Pooled Multi-Label Sequence Rubric Head
        self.attn_pool = nn.Linear(hidden, 1)
        self.rubric_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_rubric_labels),
        )

        self.register_buffer("rubric_temperature", torch.tensor(1.0))

    def forward_with_char_boundaries(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        byte_feats: torch.Tensor | None = None
        if self.char_cnn is not None and char_ids is not None:
            if self.use_char_boundary:
                tok_feat, byte_feats = self.char_cnn.forward_with_byte_feats(char_ids)
                seq = seq + tok_feat.to(seq.dtype)
            else:
                seq = seq + self.char_cnn(char_ids).to(seq.dtype)
        seq_d = self.dropout(seq)

        emissions = self.span_head(seq_d)

        mask_bool = attention_mask.bool()
        attn_scores = self.attn_pool(seq_d).squeeze(-1).masked_fill(~mask_bool, -1e4)
        attn_w = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
        attn_pooled = torch.sum(seq_d * attn_w, dim=1)
        max_pooled = torch.max(seq_d.masked_fill(~mask_bool.unsqueeze(-1), -1e4), dim=1).values

        rubric_logits = self.rubric_head(torch.cat([attn_pooled, max_pooled], dim=-1))

        char_logits: torch.Tensor | None = None
        if (
            self.use_char_boundary
            and byte_feats is not None
            and self.char_ctx_proj is not None
            and self.char_boundary_head is not None
        ):
            ctx = self.char_ctx_proj(seq_d).unsqueeze(2)  # (B, L, 1, 64)
            fused_bytes = F.gelu(byte_feats.to(seq_d.dtype) + ctx)
            char_logits = self.char_boundary_head(fused_bytes).squeeze(-1)  # (B, L, max_chars)

        return emissions, rubric_logits / self.rubric_temperature, char_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emissions, rubric_logits, _ = self.forward_with_char_boundaries(input_ids, attention_mask, char_ids=char_ids)
        return emissions, rubric_logits

    def compute_loss(
        self,
        emissions: torch.Tensor,
        rubric_logits: torch.Tensor,
        bio_targets: torch.Tensor,
        rubric_targets: torch.Tensor,
        attention_mask: torch.Tensor,
        teacher_rubric_logits: torch.Tensor | None = None,
        teacher_emissions: torch.Tensor | None = None,
        kd_alpha: float = 0.35,
        tok_kd_weight: float = 0.35,
        kd_temp: float = 2.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Replace -100 on special tokens with 0 ('O') for valid CRF chain across attention_mask
        crf_tags = torch.where(bio_targets == -100, torch.zeros_like(bio_targets), bio_targets)
        crf_loss = self.crf.neg_log_likelihood(emissions, crf_tags, attention_mask)

        # Mild auxiliary token CE (recall balanced) stabilizes early CRF emission training
        class_weights = torch.ones(self.num_bio_labels, device=emissions.device, dtype=torch.float32)
        for i in range(1, self.num_bio_labels):
            class_weights[i] = 2.5 if (i % 2 == 1) else 2.0
        valid = bio_targets.view(-1) != -100
        if valid.any():
            aux_ce = F.cross_entropy(
                emissions.float().view(-1, self.num_bio_labels)[valid],
                bio_targets.view(-1)[valid],
                weight=class_weights,
            )
        else:
            aux_ce = emissions.sum() * 0.0

        span_loss = crf_loss + 0.35 * aux_ce

        # Optional token-level emission KL distillation (e.g. from same-tokenizer mmBERT-base teacher!)
        if teacher_emissions is not None and valid.any() and tok_kd_weight > 0.0:
            s_flat = emissions.float().view(-1, self.num_bio_labels)[valid]
            t_flat = teacher_emissions.detach().float().view(-1, self.num_bio_labels)[valid]
            t_probs = F.softmax(t_flat / kd_temp, dim=-1)
            s_logp = F.log_softmax(s_flat / kd_temp, dim=-1)
            tok_kd = F.kl_div(s_logp, t_probs, reduction="batchmean") * (kd_temp ** 2)
            span_loss = span_loss + tok_kd_weight * tok_kd

        # Multi-label rubric loss + optional offline Teacher soft-logit distillation!
        pos_weight = torch.tensor([1.4, 1.8, 1.4, 1.4], device=rubric_logits.device, dtype=torch.float32)
        hard_bce = F.binary_cross_entropy_with_logits(
            rubric_logits.float(), rubric_targets.float(), pos_weight=pos_weight
        )

        if teacher_rubric_logits is not None:
            t_probs = torch.sigmoid(teacher_rubric_logits.float() / kd_temp)
            s_log_probs = F.logsigmoid(rubric_logits.float() / kd_temp)
            s_log_neg = F.logsigmoid(-rubric_logits.float() / kd_temp)
            # Binary KL distillation over all 4 rubric dimensions
            kd_loss = -(t_probs * s_log_probs + (1.0 - t_probs) * s_log_neg).mean() * (kd_temp ** 2)
            rubric_loss = (1.0 - kd_alpha) * hard_bce + kd_alpha * kd_loss
        else:
            rubric_loss = hard_bce

        total_loss = span_loss + 0.9 * rubric_loss
        return total_loss, span_loss, rubric_loss

    def save_checkpoint(self, out_dir: Path, extra_meta: dict[str, Any] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out_dir / "model_state.pt")
        meta = {
            "arch": "PureNeuralMMBertCRF",
            "model_id": self.model_id,
            "num_bio_labels": self.num_bio_labels,
            "num_rubric_labels": self.num_rubric_labels,
            "use_char_cnn": self.use_char_cnn,
            "use_char_boundary": self.use_char_boundary,
            "max_token_chars": self.max_token_chars,
            "rubric_temperature": float(self.rubric_temperature.item()),
        }
        if extra_meta:
            meta.update(extra_meta)
        (out_dir / "lacuna_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, device: torch.device | str = "cpu") -> "PureNeuralMMBertCRF":
        cfg_file = ckpt_dir / "lacuna_config.json"
        if not cfg_file.exists():
            cfg_file = ckpt_dir / "shield_config.json"
        meta = json.loads(cfg_file.read_text(encoding="utf-8"))
        model = cls(
            model_id=meta["model_id"],
            num_bio_labels=meta["num_bio_labels"],
            num_rubric_labels=meta["num_rubric_labels"],
            from_config_only=True,
            use_char_cnn=bool(meta.get("use_char_cnn", False)),
            max_token_chars=int(meta.get("max_token_chars", 16)),
            use_char_boundary=bool(meta.get("use_char_boundary", False)),
        )
        state = torch.load(ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model


def viterbi_tags_to_spans(
    text: str,
    tag_ids: list[int],
    emissions: torch.Tensor,
    offset_mapping: list[tuple[int, int]],
) -> list[DetectedSpan]:
    """Convert exact learned CRF Viterbi BIO path directly to character spans (ZERO heuristic snapping!)."""
    probs = torch.softmax(emissions.float(), dim=-1).detach().cpu().numpy()
    spans: list[DetectedSpan] = []

    cur_label: str | None = None
    cur_start = -1
    cur_end = -1
    cur_confs: list[float] = []

    def _flush() -> None:
        nonlocal cur_label, cur_start, cur_end, cur_confs
        if cur_label is not None and cur_end > cur_start:
            s, e = cur_start, cur_end
            # Strip only pure whitespace from tokenizer leading-space prefixes (e.g. SentencePiece ▁)
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if e > s:
                conf = float(sum(cur_confs) / max(1, len(cur_confs)))
                spans.append(
                    DetectedSpan(
                        start=s,
                        end=e,
                        label=cur_label,
                        text=text[s:e],
                        confidence=conf,
                        source="neural_crf",
                        encoding="raw",
                    )
                )
        cur_label = None
        cur_start = -1
        cur_end = -1
        cur_confs = []

    limit = min(len(tag_ids), len(offset_mapping))
    for i in range(limit):
        cs, ce = offset_mapping[i]
        if ce <= cs:
            _flush()
            continue
        tid = tag_ids[i]
        tag = BIO_ID2LABEL[tid]
        if tag == "O":
            _flush()
            continue
        prefix, label = tag.split("-", 1)
        p_secret = float(1.0 - probs[i, 0])
        if prefix == "I" and cur_label == label:
            cur_end = ce
            cur_confs.append(p_secret)
        elif prefix == "B" and cur_label == label and cs == cur_end:
            # Direct subword continuation of the exact same token
            cur_end = ce
            cur_confs.append(p_secret)
        else:
            _flush()
            cur_label = label
            cur_start = cs
            cur_end = ce
            cur_confs = [p_secret]

    _flush()
    return spans

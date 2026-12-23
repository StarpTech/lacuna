"""Dual-Head Multilingual Encoder (jhu-clsp/mmBERT-small / mmBERT-base) for <50ms Prompt DLP.

Single forward pass outputs:
  1. Token-level BIO logits (B, L, 21) -> exact character spans for surgical reversible redaction.
  2. Attention+Max-pooled sequence rubric logits (B, 4) -> Block/Redact policy & placeholder suppression.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from lacuna.taxonomy import (
    BIO_ID2LABEL,
    BIO_LABELS,
    DetectedSpan,
    RUBRIC_FLAGS,
)


class DualHeadLacuna(nn.Module):
    def __init__(
        self,
        model_id: str = "jhu-clsp/mmBERT-small",
        num_bio_labels: int = len(BIO_LABELS),
        num_rubric_labels: int = len(RUBRIC_FLAGS),
        dropout: float = 0.1,
        from_config_only: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.num_bio_labels = num_bio_labels
        self.num_rubric_labels = num_rubric_labels

        if from_config_only:
            cfg = AutoConfig.from_pretrained(model_id)
            self.encoder = AutoModel.from_config(cfg)
        else:
            self.encoder = AutoModel.from_pretrained(model_id)

        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)

        # Head 1: Token-level BIO Span Tagging
        self.span_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_bio_labels),
        )

        # Head 2: Needle-in-a-haystack Attention Pooling + Max Pooling -> Multi-label Rubric Head
        self.attn_pool = nn.Linear(hidden, 1)
        self.rubric_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_rubric_labels),
        )

        # Post-hoc temperature scaling buffers (updated during calibration)
        self.register_buffer("span_temperature", torch.tensor(1.0))
        self.register_buffer("rubric_temperature", torch.tensor(1.0))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(out.last_hidden_state)  # (B, L, H)

        # Head 1: Token BIO logits
        span_logits = self.span_head(seq)  # (B, L, num_bio)

        # Head 2: Masked Attention Pool + Masked Max Pool
        mask_bool = attention_mask.bool()
        attn_scores = self.attn_pool(seq).squeeze(-1)  # (B, L)
        attn_scores = attn_scores.masked_fill(~mask_bool, -1e4)
        attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)  # (B, L, 1)
        attn_pooled = torch.sum(seq * attn_weights, dim=1)  # (B, H)

        seq_masked = seq.masked_fill(~mask_bool.unsqueeze(-1), -1e4)
        max_pooled = torch.max(seq_masked, dim=1).values  # (B, H)

        pooled = torch.cat([attn_pooled, max_pooled], dim=-1)  # (B, 2H)
        rubric_logits = self.rubric_head(pooled)  # (B, num_rubric)

        return span_logits / self.span_temperature, rubric_logits / self.rubric_temperature

    def compute_loss(
        self,
        span_logits: torch.Tensor,
        rubric_logits: torch.Tensor,
        bio_targets: torch.Tensor,
        rubric_targets: torch.Tensor,
        focal_gamma: float = 1.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Asymmetric Focal Token Loss + Weighted Multi-Label Rubric BCE."""
        device = span_logits.device
        # Class weights: balanced recall emphasis without 1-token false-positive spikes
        class_weights = torch.ones(self.num_bio_labels, device=device, dtype=span_logits.dtype)
        for i in range(1, self.num_bio_labels):
            class_weights[i] = 3.0 if (i % 2 == 1) else 2.2

        flat_logits = span_logits.view(-1, self.num_bio_labels)
        flat_targets = bio_targets.view(-1)
        valid = flat_targets != -100

        if valid.any():
            v_logits = flat_logits[valid]
            v_targets = flat_targets[valid]
            ce = F.cross_entropy(v_logits, v_targets, weight=class_weights, reduction="none")
            with torch.no_grad():
                pt = torch.exp(-F.cross_entropy(v_logits, v_targets, reduction="none"))
            focal_factor = (1.0 - pt).pow(focal_gamma)
            span_loss = (focal_factor * ce).mean()
        else:
            span_loss = span_logits.sum() * 0.0

        # Rubric BCE: strong weight on PLACEHOLDER_OR_BENIGN_DECOY to crush developer false positives
        pos_weight = torch.tensor([1.2, 2.2, 1.4, 1.4], device=device, dtype=rubric_logits.dtype)
        rubric_loss = F.binary_cross_entropy_with_logits(
            rubric_logits, rubric_targets.to(rubric_logits.dtype), pos_weight=pos_weight
        )

        total_loss = span_loss + 0.9 * rubric_loss
        return total_loss, span_loss, rubric_loss

    def save_checkpoint(self, out_dir: Path, extra_meta: dict[str, Any] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out_dir / "model_state.pt")
        meta = {
            "model_id": self.model_id,
            "num_bio_labels": self.num_bio_labels,
            "num_rubric_labels": self.num_rubric_labels,
            "span_temperature": float(self.span_temperature.item()),
            "rubric_temperature": float(self.rubric_temperature.item()),
        }
        if extra_meta:
            meta.update(extra_meta)
        (out_dir / "lacuna_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, device: torch.device | str = "cpu") -> "DualHeadLacuna":
        meta = json.loads((ckpt_dir / "lacuna_config.json").read_text(encoding="utf-8"))
        model = cls(
            model_id=meta["model_id"],
            num_bio_labels=meta["num_bio_labels"],
            num_rubric_labels=meta["num_rubric_labels"],
            from_config_only=True,
        )
        state = torch.load(ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model


# Characters allowed inside an atomic single-token credential/secret value (used for boundary snapping)
_ATOMIC_SECRET_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_+-/.:@?&=~%$#!*"
)
# Characters that strictly terminate an atomic secret value boundary
_HARD_DELIM_CHARS = frozenset(" \t\r\n'\"`,;()[]{}<>\\|")
_MULTIWORD_LABELS = frozenset({"PRIVATE_KEY_MATERIAL", "WEB_PII_SENSITIVE"})


def _snap_atomic_span(text: str, start: int, end: int, label: str) -> tuple[int, int]:
    """Snap a predicted credential span cleanly to its atomic value boundaries (zero partial-secret leaks)."""
    n = len(text)
    s, e = max(0, start), min(n, end)

    # Trim outer whitespace and accidental wrapping punctuation
    while s < e and (text[s].isspace() or text[s] in "\"'`([{<,;"):
        s += 1
    while e > s and (text[e - 1].isspace() or text[e - 1] in "\"'`)]}>,;"):
        e -= 1

    # Preserve multi-line PEM blocks, PII (space-separated cards), and JS string concat/join expressions
    span_str = text[s:e]
    if label in _MULTIWORD_LABELS or "BEGIN " in span_str or "+" in span_str or ".join(" in span_str:
        return s, e

    # Guard against trailing plain-word bleed (e.g. "prism_matrix_613#A first" -> "prism_matrix_613#A")
    if " " in span_str:
        parts = span_str.split()
        # If first chunk looks like an atomic credential/URI and trailing chunk is plain prose word, keep first chunk
        if len(parts) >= 2 and parts[-1].isalpha() and parts[-1].islower():
            first_end = s + len(parts[0])
            e = first_end
            span_str = text[s:e]

    # Snap outward within the same atomic value token (stop at whitespace, quotes, or key=value assignment '=')
    # Left expansion: stop at hard delimiters, or at '=' / ':' followed by space or key name
    while s > 0:
        ch = text[s - 1]
        if ch in _HARD_DELIM_CHARS or ch not in _ATOMIC_SECRET_CHARS:
            break
        # Stop at '=' or ':' assignment operator (e.g., KEY=secret or key: secret), UNLESS part of URI '://'
        if ch == "=":
            break
        if ch == ":" and not text[max(0, s - 1) : min(n, s + 3)].startswith("://"):
            # Allow ':' inside DB URI user:pass@host, otherwise stop at key:value colon
            if "://" not in text[max(0, s - 24) : min(n, e + 24)]:
                break
        s -= 1

    # Right expansion: stop at hard delimiters or trailing sentence period
    while e < n:
        ch = text[e]
        if ch in _HARD_DELIM_CHARS or ch not in _ATOMIC_SECRET_CHARS:
            break
        if ch == "." and (e + 1 == n or text[e + 1].isspace()):
            break
        e += 1

    # Final trim of any stray trailing punctuation (e.g. trailing colon or slash only if unmatched)
    while e > s and text[e - 1] in ".,;:\"'`":
        if text[e - 1] == "=":  # Keep base64 '=' padding!
            break
        e -= 1

    return s, e


def decode_bio_spans(
    text: str,
    span_probs: torch.Tensor,
    offset_mapping: list[tuple[int, int]],
    min_confidence: float = 0.50,
    encoding: str = "raw",
) -> list[DetectedSpan]:
    """Decode token-level BIO probabilities (L, 21) via `1 - P(O)` cohesion + atomic boundary snapping.

    Solves multi-class probability fragmentation (where competing secret classes split mass and let 'O'
    win argmax mid-token) and guarantees contiguous secret tokens are never half-redacted.
    """
    probs_np = span_probs.detach().cpu().numpy()
    num_tokens = min(len(offset_mapping), probs_np.shape[0])

    # 1. Identify active secret tokens via binary secret probability: P(secret) = 1 - P(O)
    active_tokens: list[tuple[int, int, int, float]] = []  # (tok_idx, char_s, char_e, p_secret)
    for idx in range(num_tokens):
        char_s, char_e = offset_mapping[idx]
        if char_e <= char_s:
            continue
        p_secret = float(1.0 - probs_np[idx, 0])
        if p_secret >= min_confidence:
            active_tokens.append((idx, char_s, char_e, p_secret))

    if not active_tokens:
        return []

    # 2. Group contiguous tokens (including bridging 1-3 char internal non-whitespace token gaps inside
    #    the same atomic secret value, so a single uncertain subword never shatters one secret into two!)
    groups: list[list[tuple[int, int, int, float]]] = [[active_tokens[0]]]
    for item in active_tokens[1:]:
        prev_end = groups[-1][-1][2]
        cur_start = item[1]
        gap = text[prev_end:cur_start] if cur_start >= prev_end else ""
        # Merge if directly adjacent OR separated only by <=3 internal atomic chars (no hard delimiters)
        same_atomic_gap = (
            cur_start <= prev_end + 3
            and not any(ch in _HARD_DELIM_CHARS for ch in gap)
            and "=" not in gap
        )
        # Also allow single space inside PEM blocks or space-separated credit cards or JS '+' concat
        is_concat_gap = gap.strip() in ("+", '+"', '"+', '" + "', "' + '", '", "', "', '")
        if same_atomic_gap or is_concat_gap:
            groups[-1].append(item)
        else:
            groups.append([item])

    # 3. Assign unified span-level class by summing class probability mass across all tokens in the group,
    #    then snap cleanly to atomic value boundaries.
    spans: list[DetectedSpan] = []
    num_classes = (probs_np.shape[1] - 1) // 2
    for grp in groups:
        raw_s = grp[0][1]
        raw_e = grp[-1][2]
        conf = float(sum(t[3] for t in grp) / len(grp))

        # Sum B-c + I-c probability mass across every token in the span to pick the most consistent label
        class_scores = [0.0] * num_classes
        for tok_idx, _, _, _ in grp:
            for c in range(num_classes):
                class_scores[c] += float(probs_np[tok_idx, 1 + 2 * c] + probs_np[tok_idx, 2 + 2 * c])
        best_c = int(max(range(num_classes), key=lambda c: class_scores[c]))
        label = BIO_ID2LABEL[1 + 2 * best_c].split("-", 1)[1]

        s, e = _snap_atomic_span(text, raw_s, raw_e, label)
        if (e - s) >= 4 and conf >= min_confidence:
            spans.append(
                DetectedSpan(
                    start=s,
                    end=e,
                    label=label,
                    text=text[s:e],
                    confidence=conf,
                    source="neural",
                    encoding=encoding,
                )
            )

    return spans

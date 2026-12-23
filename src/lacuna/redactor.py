"""Surgical reversible span redactor, Block/Redact/Audit policy engine, and zero-leak SHA-256 auditing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

from lacuna.taxonomy import (
    ActionMode,
    DetectedSpan,
    PolicyConfig,
    SEVERITY_RANK,
    Severity,
)


def merge_overlapping_spans(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Resolve overlapping spans by keeping higher severity, higher confidence, then longer span."""
    if not spans:
        return []
    ordered = sorted(
        spans,
        key=lambda s: (
            -SEVERITY_RANK[s.severity],
            -s.confidence,
            -(s.end - s.start),
            s.start,
        ),
    )
    kept: list[DetectedSpan] = []
    for cand in ordered:
        if cand.start >= cand.end:
            continue
        overlaps = any(not (cand.end <= k.start or cand.start >= k.end) for k in kept)
        if not overlaps:
            kept.append(cand)
    return sorted(kept, key=lambda s: s.start)


def join_window_spans(text: str, spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Join the parts of one secret that overlapping windows found separately."""
    joined: list[DetectedSpan] = []
    last_by_label: dict[str, int] = {}
    for sp in sorted(spans, key=lambda s: (s.start, s.end)):
        i = last_by_label.get(sp.label)
        if i is not None and sp.start < joined[i].end:
            prev = joined[i]
            end = max(prev.end, sp.end)
            joined[i] = replace(
                prev, end=end, text=text[prev.start:end], confidence=max(prev.confidence, sp.confidence)
            )
        else:
            last_by_label[sp.label] = len(joined)
            joined.append(sp)
    return joined


@dataclass
class RedactionVault:
    """In-memory reversible vault mapping `<REDACTED_LABEL_N>` <-> original secret value."""

    token_to_secret: dict[str, str] = field(default_factory=dict)
    secret_to_token: dict[str, str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def register(self, label: str, secret_value: str) -> str:
        existing = self.secret_to_token.get(secret_value)
        if existing is not None:
            return existing
        count = self._counters.get(label, 0) + 1
        self._counters[label] = count
        token = f"<REDACTED_{label}_{count}>"
        self.token_to_secret[token] = secret_value
        self.secret_to_token[secret_value] = token
        return token

    def restore(self, text: str) -> str:
        restored = text
        for token, secret in self.token_to_secret.items():
            restored = restored.replace(token, secret)
        return restored


@dataclass(frozen=True)
class AuditFinding:
    label: str
    severity: str
    start: int
    end: int
    confidence: float
    source: str
    encoding: str
    secret_sha256_prefix: str  # Never logs raw secret text!


@dataclass
class LacunaDecision:
    action: str  # "allow" | "redact" | "block" | "audit_flagged"
    sanitized_text: str
    spans: list[DetectedSpan]
    rubric_probs: dict[str, float]
    audit_findings: list[AuditFinding]
    vault: RedactionVault
    latency_ms: float = 0.0
    blocked_reason: str | None = None


def _hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:16]


def apply_policy(
    original_text: str,
    spans: list[DetectedSpan],
    rubric_probs: dict[str, float],
    policy: PolicyConfig | None = None,
) -> LacunaDecision:
    cfg = policy or PolicyConfig()
    filtered = [s for s in spans if s.confidence >= cfg.min_span_confidence]
    merged = merge_overlapping_spans(filtered)

    vault = RedactionVault()
    audit_findings = [
        AuditFinding(
            label=s.label,
            severity=s.severity.value,
            start=s.start,
            end=s.end,
            confidence=round(s.confidence, 4),
            source=s.source,
            encoding=s.encoding,
            secret_sha256_prefix=_hash_secret(s.text),
        )
        for s in merged
    ]

    has_secret = bool(merged) or rubric_probs.get("HAS_REAL_SECRET", 0.0) >= cfg.min_real_secret_prob
    if not has_secret:
        return LacunaDecision(
            action="allow",
            sanitized_text=original_text,
            spans=[],
            rubric_probs=rubric_probs,
            audit_findings=[],
            vault=vault,
        )

    if cfg.mode == ActionMode.AUDIT:
        return LacunaDecision(
            action="audit_flagged",
            sanitized_text=original_text,
            spans=merged,
            rubric_probs=rubric_probs,
            audit_findings=audit_findings,
            vault=vault,
        )

    should_block = cfg.mode == ActionMode.BLOCK or (
        cfg.block_on_critical
        and (
            any(s.label in cfg.block_labels or s.severity == Severity.CRITICAL for s in merged)
            or rubric_probs.get("CRITICAL_BLOCK_TRIGGER", 0.0) >= 0.70
        )
    )
    if should_block:
        labels = sorted({s.label for s in merged}) or ["CONTEXTUAL_SECRET"]
        return LacunaDecision(
            action="block",
            sanitized_text="",
            spans=merged,
            rubric_probs=rubric_probs,
            audit_findings=audit_findings,
            vault=vault,
            blocked_reason=f"Blocked sensitive content: {', '.join(labels)}",
        )

    # Register placeholders left-to-right so numbering matches reading order (<REDACTED_LABEL_1>, _2, ...),
    # then apply surgical reversible redaction right-to-left so character offsets stay exact.
    placeholders = [vault.register(sp.label, original_text[sp.start:sp.end]) for sp in merged]
    redacted = original_text
    for sp, placeholder in zip(reversed(merged), reversed(placeholders)):
        redacted = redacted[: sp.start] + placeholder + redacted[sp.end :]

    return LacunaDecision(
        action="redact",
        sanitized_text=redacted,
        spans=merged,
        rubric_probs=rubric_probs,
        audit_findings=audit_findings,
        vault=vault,
    )

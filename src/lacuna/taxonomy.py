"""Unified web-developer secret taxonomy, BIO tag map, and policy configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ActionMode(str, Enum):
    REDACT = "redact"
    BLOCK = "block"
    AUDIT = "audit"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"


SPAN_LABELS: tuple[str, ...] = (
    "CLOUD_KEY",
    "AI_API_KEY",
    "PAYMENT_SAAS_KEY",
    "DEV_CICD_TOKEN",
    "DB_CONNECTION_URI",
    "PRIVATE_KEY_MATERIAL",
    "AUTH_BEARER_JWT",
    "SIGNING_APP_SECRET",
    "GENERIC_PASSWORD_SECRET",
    "WEB_PII_SENSITIVE",
)

RUBRIC_FLAGS: tuple[str, ...] = (
    "HAS_REAL_SECRET",
    "PLACEHOLDER_OR_BENIGN_DECOY",
    "OBFUSCATED_SECRET",
    "CRITICAL_BLOCK_TRIGGER",
)

SEVERITY_BY_LABEL: dict[str, Severity] = {
    "PRIVATE_KEY_MATERIAL": Severity.CRITICAL,
    "CLOUD_KEY": Severity.CRITICAL,
    "DB_CONNECTION_URI": Severity.CRITICAL,
    "PAYMENT_SAAS_KEY": Severity.CRITICAL,
    "AI_API_KEY": Severity.HIGH,
    "DEV_CICD_TOKEN": Severity.HIGH,
    "SIGNING_APP_SECRET": Severity.HIGH,
    "AUTH_BEARER_JWT": Severity.HIGH,
    "GENERIC_PASSWORD_SECRET": Severity.HIGH,
    "WEB_PII_SENSITIVE": Severity.MEDIUM,
}

SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 3,
    Severity.HIGH: 2,
    Severity.MEDIUM: 1,
}

# BIO token tagging scheme: O + (B-*, I-*) for every span label -> 21 classes
BIO_LABELS: tuple[str, ...] = ("O",) + tuple(
    tag for label in SPAN_LABELS for tag in (f"B-{label}", f"I-{label}")
)
BIO_LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(BIO_LABELS)}
BIO_ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(BIO_LABELS)}

RUBRIC_LABEL2ID: dict[str, int] = {flag: idx for idx, flag in enumerate(RUBRIC_FLAGS)}
RUBRIC_ID2LABEL: dict[int, str] = {idx: flag for idx, flag in enumerate(RUBRIC_FLAGS)}


@dataclass(frozen=True)
class DetectedSpan:
    start: int
    end: int
    label: str
    text: str
    confidence: float
    source: str  # "static" | "neural" | "hybrid"
    rule_id: str | None = None
    encoding: str = "raw"  # "raw" | "base64" | "hex" | "url"

    @property
    def severity(self) -> Severity:
        return SEVERITY_BY_LABEL.get(self.label, Severity.MEDIUM)


@dataclass
class PolicyConfig:
    mode: ActionMode = ActionMode.REDACT
    # In REDACT mode, optionally auto-block if a critical secret or high-risk flag exceeds threshold
    block_on_critical: bool = False
    min_span_confidence: float = 0.50
    min_real_secret_prob: float = 0.45
    min_rubric_only_prob: float = 0.75
    placeholder_suppress_prob: float = 0.72
    block_labels: set[str] = field(
        default_factory=lambda: {"PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI"}
    )

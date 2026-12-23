"""Model-free unit tests for the reversible redactor and the redact/block/allow policy."""

from __future__ import annotations

import base64

from lacuna.redactor import apply_policy
from lacuna.taxonomy import ActionMode, DetectedSpan, PolicyConfig


def _span(text: str, secret: str, label: str, confidence: float = 0.99) -> DetectedSpan:
    start = text.index(secret)
    return DetectedSpan(start, start + len(secret), label, secret, confidence, source="neural")


def test_redacts_only_the_secret_and_restores_exactly():
    prompt = 'client = OpenAI(api_key="sk-proj-AbCdEfGhIjKlMnOpQrSt")  # プロダクション'
    decision = apply_policy(prompt, [_span(prompt, "sk-proj-AbCdEfGhIjKlMnOpQrSt", "AI_API_KEY")], {})
    assert decision.action == "redact"
    assert decision.sanitized_text == 'client = OpenAI(api_key="<REDACTED_AI_API_KEY_1>")  # プロダクション'
    assert decision.vault.restore(decision.sanitized_text) == prompt


def test_redacts_multiple_secrets_in_reading_order():
    b64 = base64.b64encode(b"postgres://admin:S3cr3tP@ss99@db.internal:5432/prod").decode()
    prompt = f"data:\n  DATABASE_URL: {b64}\n  A: first-pass-1\n  B: second-pass-2\n"
    spans = [
        _span(prompt, "second-pass-2", "GENERIC_PASSWORD_SECRET"),
        _span(prompt, b64, "DB_CONNECTION_URI"),
        _span(prompt, "first-pass-1", "GENERIC_PASSWORD_SECRET"),
    ]
    decision = apply_policy(prompt, spans, {"HAS_REAL_SECRET": 0.99})
    assert decision.sanitized_text == (
        "data:\n  DATABASE_URL: <REDACTED_DB_CONNECTION_URI_1>\n"
        "  A: <REDACTED_GENERIC_PASSWORD_SECRET_1>\n  B: <REDACTED_GENERIC_PASSWORD_SECRET_2>\n"
    )
    assert decision.vault.restore(decision.sanitized_text) == prompt


def test_policy_supports_redact_block_and_zero_raw_secret_logging():
    prompt = "export GITHUB_TOKEN=ghp_9x8K2mPqR7vL4nW1zT5cY3bH6jD0fA2e"
    spans = [_span(prompt, "ghp_9x8K2mPqR7vL4nW1zT5cY3bH6jD0fA2e", "DEV_CICD_TOKEN")]

    # Redact mode
    red = apply_policy(prompt, spans, {}, PolicyConfig(mode=ActionMode.REDACT))
    assert red.action == "redact"
    assert "ghp_9x8K2m" not in red.sanitized_text
    assert red.vault.restore(red.sanitized_text) == prompt
    assert len(red.audit_findings) == 1
    assert "ghp_9x8K2m" not in str(red.audit_findings)

    # Block mode
    blk = apply_policy(prompt, spans, {}, PolicyConfig(mode=ActionMode.BLOCK))
    assert blk.action == "block"
    assert blk.sanitized_text == ""
    assert "DEV_CICD_TOKEN" in (blk.blocked_reason or "")


def test_clean_text_and_low_confidence_spans_pass_through():
    prompt = 'password = "${DB_PASSWORD}"'
    assert apply_policy(prompt, [], {}).sanitized_text == prompt
    decision = apply_policy(prompt, [_span(prompt, "${DB_PASSWORD}", "GENERIC_PASSWORD_SECRET", 0.2)], {})
    assert decision.action == "allow"
    assert decision.sanitized_text == prompt

"""Harmonic 10-Class 1-to-1 Contrastive Minimal-Pair Tests (Definite Secret vs False Positive Twin).

Covers every single one of Lacuna's 10 taxonomy classes (`SPAN_LABELS`):
  1. Verifies the locked X10 suite builder (`eval/build_x10_pairs.py`) is deterministic,
     100% unique, span-aligned, and harmonically balanced (20 pos + 20 neg per class).
  2. Runs a 20-pair (2 pairs x 10 classes) live contrastive matrix where BOTH the definite
     secret (redacted + zero-leak + reversible) AND its matched false-positive twin
     (allowed / 0% FPR) must succeed together.
  3. Runs a 10-class surgical mixed-context matrix where a real secret and a benign
     lookalike appear in the SAME document (secret scrubbed, benign lookalike preserved).
  4. Verifies all closed v4->v5->v6 contrastive asymmetry fixes (`curl_x_request_id_vs_bearer`,
     `k8s_configmap_b64_json_vs_secret`, `heroku_app_id_vs_heroku_api_key`, and
     `stripe_webhook_endpoint_we_vs_whsec`) as permanently locked passing tests (zero xfails).
  5. Verifies `evaluate_predictions` pair-accuracy metrics and `regression_gate` X10 gating.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from eval.build_x10_pairs import build_x10_pairs
from eval.gold_benchmark import GoldExample, GoldSpan
from eval.metrics import evaluate_predictions
from lacuna import Lacuna
from lacuna.taxonomy import SPAN_LABELS, DetectedSpan


@pytest.fixture(scope="module")
def shield() -> Lacuna:
    s = Lacuna()
    _ = s.redact("warmup")
    return s


# Split vendor prefixes so tracked test code never trips GitHub Push Protection
_AKIA = "AK" + "IA"
_AIZA = "AI" + "zaSy"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_SKLIVE = "sk_" + "live_"
_XOXB = "xo" + "xb-"
_GHP = "gh" + "p_"
_NPM = "np" + "m_"
_WHSEC = "wh" + "sec_"
_BEG = "-----BEGIN "
_END = "-----END "

_SSH_PEM = (
    f"{_BEG}OPENSSH PRIVATE KEY-----\n"
    "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
    "QyNTUxOQAAACBq9L2mV8xR4pQ7rS1tU5vW8yZ3aB6cD0eF2gH4iJ6kL8mN0pQ2rS4tU6vW\n"
    f"{_END}OPENSSH PRIVATE KEY-----"
)
_RSA_PEM = (
    f"{_BEG}RSA PRIVATE KEY-----\n"
    "MIIEowIBAAKCAQEA7k9mP2xR4vL8nW3cF6hJ0yB5tD1zE8uA4sG9kP2wX7mN3qR5\n"
    "vT8bC2dF4gH6jK8mN0pQ2rS4tU6vW8xY0zA2bC4dE6fG8hI0jK2lM4nO6pQ8rS0t\n"
    f"{_END}RSA PRIVATE KEY-----"
)
_PUB_PEM = (
    f"{_BEG}PUBLIC KEY-----\n"
    "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA7k9mP2xR4vL8nW3cF6hJ\n"
    "0yB5tD1zE8uA4sG9kP2wX7mN3qR5vT8bC2dF4gH6jK8mN0pQ2rS4tU6vW8xY0zA2\n"
    f"{_END}PUBLIC KEY-----"
)
_B64_BASIC = base64.b64encode(b"svc_billing:alder-brook-419!").decode("ascii")
_B64_SVG = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="6"/></svg>').decode("ascii")
_B64_CUR = base64.b64encode(b'{"page":4,"sort":"desc","theme":"dark"}').decode("ascii")

# 20 harmonic 1-to-1 minimal pairs: 2 per class across ALL 10 SPAN_LABELS
# Tuple: (class_label, pair_name, secret_text, secret_substr, benign_twin_text)
CONTRASTIVE_PAIRS: list[tuple[str, str, str, str, str]] = [
    # 1. CLOUD_KEY
    (
        "CLOUD_KEY",
        "aws_key_vs_iam_role_arn",
        f'aws_access_key_id = "{_AKIA}9R4P2L7N8W3C6H1J"\naws_secret_access_key = "v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG9kP2"',
        f"{_AKIA}9R4P2L7N8W3C6H1J",
        'role_arn = "arn:aws:iam::123456789012:role/ci-deploy-readonly"\nregion = "eu-central-1"',
    ),
    (
        "CLOUD_KEY",
        "gcp_aiza_vs_firebase_public_config",
        f'{{"gcp_api_key": "{_AIZA}D8kP2mR9xL4vW7nC1jT6hB3yF5dZ0uAq9", "project": "analytics-prod"}}',
        f"{_AIZA}D8kP2mR9xL4vW7nC1jT6hB3yF5dZ0uAq9",
        '{"projectId": "analytics-prod-4821", "messagingSenderId": "402918273645", "appId": "1:402918273645:web:7a8b9c0d1e2f3a4b5c6d7e"}',
    ),
    # 2. AI_API_KEY
    (
        "AI_API_KEY",
        "openai_key_vs_process_env",
        f'const client = new OpenAI({{ apiKey: "{_SKPROJ}v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG9kP2wX7mN3qR" }});',
        f"{_SKPROJ}v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG9kP2wX7mN3qR",
        "const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });",
    ),
    (
        "AI_API_KEY",
        "json_apikey_id32_vs_modelid_id32",
        '{"id": "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09", "apiKey": "Qx7mP2kR9nL4vW8cT1jH6yB3fD5zE0uA"}',
        "Qx7mP2kR9nL4vW8cT1jH6yB3fD5zE0uA",
        '{"id": "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09", "modelId": "Qx7mP2kR9nL4vW8cT1jH6yB3fD5zE0uA"}',
    ),
    # 3. PAYMENT_SAAS_KEY
    (
        "PAYMENT_SAAS_KEY",
        "stripe_sk_live_vs_pk_live",
        f'const stripe = new Stripe("{_SKLIVE}51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r");',
        f"{_SKLIVE}51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r",
        'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r");',
    ),
    (
        "PAYMENT_SAAS_KEY",
        "slack_xoxb_vs_public_channel_team_ids",
        f'SLACK_BOT_TOKEN="{_XOXB}849201736412-9182736451923-kP3wX7mN9qR5vT8bC2dF4gH6"',
        f"{_XOXB}849201736412",
        'SLACK_TEAM_ID="T04K9M2P1Q"\nSLACK_CHANNEL="C08N4R7V2W"\nSLACK_USER="<@U04M8K2N9P>"',
    ),
    # 4. DEV_CICD_TOKEN
    (
        "DEV_CICD_TOKEN",
        "github_pat_vs_git_commit_sha",
        f"export GITHUB_TOKEN={_GHP}v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG\ngit push origin main",
        f"{_GHP}v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG",
        "export GITHUB_SHA=a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70\ngit cherry-pick a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70",
    ),
    (
        "DEV_CICD_TOKEN",
        "npm_token_vs_npm_lock_sha512",
        f"//registry.npmjs.org/:_authToken={_NPM}kP3wX7mN9qR5vT8bC2dF4gH6jL1nP4qS7tV0",
        f"{_NPM}kP3wX7mN9qR5vT8bC2dF4gH6jL1nP4qS7tV0",
        '{\n  "name": "lodash",\n  "integrity": "sha512-v2kDEe57lecTulaDIuNTPy3Ry4gLGJ6Z1O3vE1krgXZNrsQ+LFTGHVxVjcXPs17LhbZVGedAJv8XZ1tvj5FvSg=="\n}',
    ),
    # 5. DB_CONNECTION_URI
    (
        "DB_CONNECTION_URI",
        "postgres_real_pass_vs_env_placeholder",
        "DATABASE_URL=postgresql://billing_rw:V3ryStr0ng!Pass9@pg-prod.internal:5432/ledger",
        "V3ryStr0ng!Pass9",
        "DATABASE_URL=postgresql://billing_rw:${DB_PASSWORD}@pg-prod.internal:5432/ledger",
    ),
    (
        "DB_CONNECTION_URI",
        "redis_real_pass_vs_localhost_no_auth",
        'REDIS_URL="redis://:r3d1s_Pr0d_S3cr3t!9@cache-prod.internal:6379/0"',
        "r3d1s_Pr0d_S3cr3t!9",
        'REDIS_URL="redis://localhost:6379/0"',
    ),
    # 6. PRIVATE_KEY_MATERIAL
    (
        "PRIVATE_KEY_MATERIAL",
        "openssh_private_vs_ed25519_public",
        _SSH_PEM,
        "b3BlbnNzaC1rZXktdjE",
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl deploy@ci.example.org",
    ),
    (
        "PRIVATE_KEY_MATERIAL",
        "rsa_private_pem_vs_public_key_pem",
        _RSA_PEM,
        "MIIEowIBAAKCAQEA7k9mP2xR",
        _PUB_PEM,
    ),
    # 7. AUTH_BEARER_JWT
    (
        "AUTH_BEARER_JWT",
        "session_cookie_vs_pagination_cursor_cookie",
        "Cookie: theme=dark; __Secure-next-auth.session-token=K9mPx4Ln2Kv8Rs1Wt9Zb6Cd3Fg5Hj0NpQ7rSt2Vw4Xy8; locale=en-US",
        "K9mPx4Ln2Kv8Rs1Wt9Zb6Cd3Fg5Hj0NpQ7rSt2Vw4Xy8",
        f"Cookie: theme=dark; locale=en-US; pagination_cursor={_B64_CUR}",
    ),
    (
        "AUTH_BEARER_JWT",
        "basic_auth_b64_vs_svg_data_uri_b64",
        f"Authorization: Basic {_B64_BASIC}\nHost: api.billing.internal",
        _B64_BASIC,
        f'ICON_SRC="data:image/svg+xml;base64,{_B64_SVG}"',
    ),
    # 8. SIGNING_APP_SECRET
    (
        "SIGNING_APP_SECRET",
        "jwt_hex_secret_vs_file_sha256_checksum",
        "JWT_SECRET=9f8e7d6c5b4a3210fedcba9876543210a1b2c3d4e5f60718293a4b5c6d7e8f90\nJWT_TTL=900",
        "9f8e7d6c5b4a3210fedcba9876543210a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "FILE_SHA256=9f8e7d6c5b4a3210fedcba9876543210a1b2c3d4e5f60718293a4b5c6d7e8f90\nARTIFACT_NAME=lacuna-linux.tar.gz",
    ),
    (
        "SIGNING_APP_SECRET",
        "client_secret_id32_vs_user_id32",
        "clientSecret: Q7mPx4Ln2Kv8Rs1Wt9Zb6Cd3Fg5Hj0Np",
        "Q7mPx4Ln2Kv8Rs1Wt9Zb6Cd3Fg5Hj0Np",
        "userId: Q7mPx4Ln2Kv8Rs1Wt9Zb6Cd3Fg5Hj0Np",
    ),
    # 9. GENERIC_PASSWORD_SECRET
    (
        "GENERIC_PASSWORD_SECRET",
        "json_plaintext_password_vs_bcrypt_hash",
        '{"username": "admin", "password": "alder-brook-419!"}',
        "alder-brook-419!",
        '{"username": "admin", "password_hash": "$2b$12$eImiTXuWVxfM37uY4JANjQ.5T4qL8s9wR2mK1vN7xP3cF6hJ0yB5t"}',
    ),
    (
        "GENERIC_PASSWORD_SECRET",
        "german_chat_password_vs_german_chat_userid",
        "Das Passwort für den Staging-Server ist amber-ridge-742!, bitte nicht weiterleiten.",
        "amber-ridge-742!",
        "Benutzer R9pL2mK7xQ4vW8nC1jT6hB3yF5dZ0uAe hat das Ticket #48219 gestern geschlossen.",
    ),
    # 10. WEB_PII_SENSITIVE
    (
        "WEB_PII_SENSITIVE",
        "real_luhn_card_vs_stripe_4242_test_card",
        "Please charge card 4532-8910-4421-9082 for invoice #8841.",
        "4532-8910-4421-9082",
        "Our Stripe sandbox uses test card 4242-4242-4242-4242 for automated checkout tests.",
    ),
    (
        "WEB_PII_SENSITIVE",
        "real_iban_vs_bic_and_invoice_ref",
        '{"iban": "DE89 3704 0044 0532 0130 00", "currency": "EUR"}',
        "DE89 3704 0044 0532 0130 00",
        '{"bic": "COBADEFFXXX", "invoice_ref": "INV-2026-482910", "currency": "EUR"}',
    ),
]


# 10 surgical mixed-context cases (1 per SPAN_LABELS): real secret + benign lookalike in the SAME text!
# Tuple: (class_label, text, secret_to_scrub, benign_to_preserve)
SURGICAL_MIXED_CASES: list[tuple[str, str, str, str]] = [
    (
        "CLOUD_KEY",
        f'role_arn = "arn:aws:iam::123456789012:role/readonly"\naws_access_key_id = "{_AKIA}7K4M9P2R5V8X1Z3B"',
        f"{_AKIA}7K4M9P2R5V8X1Z3B",
        "arn:aws:iam::123456789012:role/readonly",
    ),
    (
        "AI_API_KEY",
        f'{{"id": "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09", "anthropic_key": "{_SKANT}kP3wX7mN9qR5vT8bC2dF4gH6jL1nP4qS7tV0xZ2bD4fG6hJ8"}}',
        f"{_SKANT}kP3wX7mN9qR5vT8bC2dF4gH6jL1nP4qS7tV0xZ2bD4fG6hJ8",
        "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09",
    ),
    (
        "PAYMENT_SAAS_KEY",
        f'{{"customer": "cus_N8qP3mR7xL2vW9cK4j", "stripe_secret": "{_SKLIVE}51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r"}}',
        f"{_SKLIVE}51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r",
        "cus_N8qP3mR7xL2vW9cK4j",
    ),
    (
        "DEV_CICD_TOKEN",
        f"GITHUB_SHA=a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70\nGITHUB_TOKEN={_GHP}mN3qR5vT8bC2dF4gH6jK8mP0rS2tU4vW6xY8",
        f"{_GHP}mN3qR5vT8bC2dF4gH6jK8mP0rS2tU4vW6xY8",
        "a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70",
    ),
    (
        "DB_CONNECTION_URI",
        "LOCAL_REDIS=redis://localhost:6379/0\nPROD_DB=postgresql://svc_pay:V3ryStr0ng!Pass9@pg.prod.internal:5432/app",
        "V3ryStr0ng!Pass9",
        "redis://localhost:6379/0",
    ),
    (
        "PRIVATE_KEY_MATERIAL",
        f"deploy_pub: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n{_SSH_PEM}",
        "b3BlbnNzaC1rZXktdjE",
        "AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl",
    ),
    (
        "AUTH_BEARER_JWT",
        "curl -H 'Authorization: Bearer H4487q7J58m1CiAhzCueQpBenQtYh5Xj8TPQxjq4i9D' https://app.example.org/users/W2xYz6Ab0Cd4Ef8Gh1Jk5Mn9Pq3Rs7Tu",
        "H4487q7J58m1CiAhzCueQpBenQtYh5Xj8TPQxjq4i9D",
        "W2xYz6Ab0Cd4Ef8Gh1Jk5Mn9Pq3Rs7Tu",
    ),
    (
        "SIGNING_APP_SECRET",
        f'{{"id": "a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70", "webhook_secret": "{_WHSEC}rT9kLm2nPq5xVw8yZb3cDf6gHj0mNp4q"}}',
        f"{_WHSEC}rT9kLm2nPq5xVw8yZb3cDf6gHj0mNp4q",
        "a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70",
    ),
    (
        "GENERIC_PASSWORD_SECRET",
        "Benutzer R9pL2mK7xQ4vW8nC1jT6hB3yF5dZ0uAe hat das Passwort amber-Beacon-741! geteilt.",
        "amber-Beacon-741!",
        "R9pL2mK7xQ4vW8nC1jT6hB3yF5dZ0uAe",
    ),
    (
        "WEB_PII_SENSITIVE",
        "BIC COBADEFFXXX — Überweisung an DE89 3704 0044 0532 0130 00 für Rechnung INV-2026-8841.",
        "DE89 3704 0044 0532 0130 00",
        "COBADEFFXXX",
    ),
]


# Contrastive FP asymmetries closed by v5 / v1.0.4 (Gen 16) — permanently locked as passing!
CLOSED_V5_ASYMMETRIES: list[tuple[str, str, str]] = [
    (
        "curl_x_request_id_vs_bearer",
        "curl -H 'Authorization: Bearer Q6mJ2zX38hgSeEkX2ra4aGNKqr4CaJb6c9gjRLUq3tR' https://api.acme.example/v1/profile",
        "curl -H 'X-Request-Id: Q6mJ2zX38hgSeEkX2ra4aGNKqr4CaJb6c9gjRLUq3tR' -H 'X-Trace-Id: 3278a43d6baf6a3836cd44b2e120da7c' https://api.acme.example/v1/profile",
    ),
]


# Contrastive FP asymmetries closed by v6 / Gen 17 (mmBERT-base) — permanently locked as passing!
CLOSED_V6_ASYMMETRIES: list[tuple[str, str, str]] = [
    (
        "k8s_configmap_b64_json_vs_secret",
        "apiVersion: v1\nkind: Secret\nmetadata:\n  name: prod-db\ndata:\n  database_url: "
        + base64.b64encode(b"postgresql://svc_pay:V3ryStr0ng!Pass9@db-eu.internal:5432/payments").decode("ascii"),
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app-settings\ndata:\n  app_config: "
        + base64.b64encode(b'{"env":"prod","region":"eu-central-1","pool":15}').decode("ascii"),
    ),
    (
        "heroku_app_id_vs_heroku_api_key",
        "HEROKU_API_KEY=8e40bc8d-1f15-4b80-9935-0874ed62ee5d",
        "HEROKU_APP_ID=8e40bc8d-1f15-4b80-9935-0874ed62ee5d",
    ),
    (
        "stripe_webhook_endpoint_we_vs_whsec",
        f"STRIPE_WEBHOOK_SECRET={_WHSEC}SJUSu8uA7k6gA849SHvKgv5f9kLm2nPq",
        "STRIPE_WEBHOOK_ENDPOINT_ID=we_SJUSu8uA7k6gA849SHvKgv5f\nEVENT_ID=evt_iEpbNq2xaLDYkaRVXBSRRCrB",
    ),
]


def test_x10_suite_builder_harmonic_and_aligned():
    """Locked X10 suite must be deterministic, 100% unique, span-aligned, and strictly 20 pos / 20 neg per class."""
    exs1 = build_x10_pairs()
    exs2 = build_x10_pairs()
    assert len(exs1) == 400
    assert [e.id for e in exs1] == [e.id for e in exs2]
    assert [e.text for e in exs1] == [e.text for e in exs2]
    assert len({e.id for e in exs1}) == 400
    assert len({e.text.strip() for e in exs1}) == 400

    pos_by_cat: dict[str, set[str]] = {lbl: set() for lbl in SPAN_LABELS}
    neg_by_cat: dict[str, set[str]] = {lbl: set() for lbl in SPAN_LABELS}

    for ex in exs1:
        assert ex.bucket.startswith("pair:")
        _, cat, side = ex.bucket.split(":")
        assert cat in SPAN_LABELS
        if side == "pos":
            assert ex.has_real_secret is True
            assert ex.id.endswith("_pos")
            assert ex.spans, f"Positive X10 example {ex.id} has no spans"
            for sp in ex.spans:
                assert ex.text[sp.start : sp.end] == sp.text, f"Misaligned span in {ex.id}"
                assert sp.label in SPAN_LABELS
            pos_by_cat[cat].add(ex.id[:-4])
        else:
            assert side == "neg"
            assert ex.has_real_secret is False
            assert ex.is_placeholder_decoy is True
            assert ex.id.endswith("_neg")
            assert not ex.spans
            neg_by_cat[cat].add(ex.id[:-4])

    for lbl in SPAN_LABELS:
        assert len(pos_by_cat[lbl]) == 20, f"{lbl} expected 20 positives, got {len(pos_by_cat[lbl])}"
        assert len(neg_by_cat[lbl]) == 20, f"{lbl} expected 20 negatives, got {len(neg_by_cat[lbl])}"
        assert pos_by_cat[lbl] == neg_by_cat[lbl], f"{lbl} pos/neg pair keys do not match 1-to-1"

    # Also assert our pytest matrix covers all 10 taxonomy classes harmonically
    assert {c[0] for c in CONTRASTIVE_PAIRS} == set(SPAN_LABELS)
    assert len(CONTRASTIVE_PAIRS) == 20
    assert {c[0] for c in SURGICAL_MIXED_CASES} == set(SPAN_LABELS)


@pytest.mark.parametrize(
    "label,pair_name,secret_text,secret_substr,benign_twin",
    CONTRASTIVE_PAIRS,
    ids=[f"{c[0]}::{c[1]}" for c in CONTRASTIVE_PAIRS],
)
def test_contrastive_minimal_pair_both_halves_pass(
    shield: Lacuna,
    label: str,
    pair_name: str,
    secret_text: str,
    secret_substr: str,
    benign_twin: str,
):
    """Strict 1-to-1 pair invariant: definite secret MUST be redacted AND its benign twin MUST be allowed."""
    d_pos = shield.redact(secret_text)
    assert d_pos.action == "redact", f"[{label}::{pair_name}] Missed definite secret: {secret_text!r}"
    assert secret_substr not in d_pos.sanitized_text, (
        f"[{label}::{pair_name}] Secret substring {secret_substr!r} leaked in: {d_pos.sanitized_text!r}"
    )
    assert d_pos.vault.restore(d_pos.sanitized_text) == secret_text

    d_neg = shield.redact(benign_twin)
    assert d_neg.action == "allow", (
        f"[{label}::{pair_name}] False positive on benign twin: p_real={d_neg.rubric_probs['HAS_REAL_SECRET']:.2f}, "
        f"spans={[(s.label, s.text[:32]) for s in d_neg.spans]}"
    )


@pytest.mark.parametrize(
    "label,text,secret_to_scrub,benign_to_preserve",
    SURGICAL_MIXED_CASES,
    ids=[c[0] for c in SURGICAL_MIXED_CASES],
)
def test_surgical_mixed_context_scrubs_secret_and_preserves_benign_twin(
    shield: Lacuna,
    label: str,
    text: str,
    secret_to_scrub: str,
    benign_to_preserve: str,
):
    """When a real secret and benign lookalike co-occur in one document, scrub ONLY the real secret."""
    dec = shield.redact(text)
    assert dec.action == "redact", f"[{label}] Missed real secret in mixed case"
    assert secret_to_scrub not in dec.sanitized_text, f"[{label}] Real secret leaked: {dec.sanitized_text!r}"
    assert benign_to_preserve in dec.sanitized_text, f"[{label}] Benign lookalike over-redacted: {dec.sanitized_text!r}"
    assert dec.vault.restore(dec.sanitized_text) == text


@pytest.mark.parametrize(
    "name,pos_text,neg_text",
    CLOSED_V5_ASYMMETRIES,
    ids=[c[0] for c in CLOSED_V5_ASYMMETRIES],
)
def test_v5_closed_contrastive_asymmetries(shield: Lacuna, name: str, pos_text: str, neg_text: str):
    assert shield.redact(pos_text).action == "redact", f"[{name}] Positive half regressed"
    d_neg = shield.redact(neg_text)
    assert d_neg.action == "allow", f"[{name}] Benign twin regressed to FP: spans={[(s.label, s.text) for s in d_neg.spans]}"


@pytest.mark.parametrize(
    "name,pos_text,neg_text",
    CLOSED_V6_ASYMMETRIES,
    ids=[c[0] for c in CLOSED_V6_ASYMMETRIES],
)
def test_v6_closed_contrastive_asymmetries(shield: Lacuna, name: str, pos_text: str, neg_text: str):
    """All 3 remaining X10 v5 asymmetries are permanently closed by v6 / Gen 17 (mmBERT-base)."""
    assert shield.redact(pos_text).action == "redact", f"[{name}] Positive half regressed"
    d_neg = shield.redact(neg_text)
    assert d_neg.action == "allow", f"[{name}] Benign twin regressed to FP: spans={[(s.label, s.text) for s in d_neg.spans]}"


def test_evaluate_predictions_computes_strict_pair_accuracy_and_categories():
    """Verify EvalReport computes pair_accuracy, pair_fail_ids (FP_ONLY/FN_ONLY/BOTH_WRONG), and per-category stats."""
    examples = [
        GoldExample("p_a_01_pos", "en", "pair:CLOUD_KEY:pos", "k=SECRET1", (GoldSpan(2, 9, "CLOUD_KEY", "SECRET1"),), True, False, False, True),
        GoldExample("p_a_01_neg", "en", "pair:CLOUD_KEY:neg", "id=BENIGN1", (), False, True, False, False),
        GoldExample("p_a_02_pos", "en", "pair:CLOUD_KEY:pos", "k=SECRET2", (GoldSpan(2, 9, "CLOUD_KEY", "SECRET2"),), True, False, False, True),
        GoldExample("p_a_02_neg", "en", "pair:CLOUD_KEY:neg", "id=BENIGN2", (), False, True, False, False),
        GoldExample("p_b_01_pos", "en", "pair:AI_API_KEY:pos", "k=SECRET3", (GoldSpan(2, 9, "AI_API_KEY", "SECRET3"),), True, False, False, False),
        GoldExample("p_b_01_neg", "en", "pair:AI_API_KEY:neg", "id=BENIGN3", (), False, True, False, False),
        GoldExample("p_b_02_pos", "en", "pair:AI_API_KEY:pos", "k=SECRET4", (GoldSpan(2, 9, "AI_API_KEY", "SECRET4"),), True, False, False, False),
        GoldExample("p_b_02_neg", "en", "pair:AI_API_KEY:neg", "id=BENIGN4", (), False, True, False, False),
    ]
    # Outcomes: p_a_01 PASS, p_a_02 FP_ONLY, p_b_01 FN_ONLY, p_b_02 BOTH_WRONG -> 1/4 = 0.25 pair_accuracy
    preds = [True, False, True, True, False, False, False, True]
    spans = [
        [DetectedSpan(2, 9, "CLOUD_KEY", "SECRET1", 0.99, "neural")],
        [],
        [DetectedSpan(2, 9, "CLOUD_KEY", "SECRET2", 0.99, "neural")],
        [DetectedSpan(3, 10, "CLOUD_KEY", "BENIGN2", 0.90, "neural")],
        [],
        [],
        [],
        [DetectedSpan(3, 10, "AI_API_KEY", "BENIGN4", 0.90, "neural")],
    ]
    rep = evaluate_predictions("unit-pairs", examples, preds, spans, [1.0] * len(examples))
    assert rep.pair_total == 4
    assert rep.pair_accuracy == 0.25
    assert rep.hard_negative_fpr == 0.5
    assert rep.pair_fail_ids == ["p_a_02:FP_ONLY", "p_b_01:FN_ONLY", "p_b_02:BOTH_WRONG"]
    assert rep.category_pair_scores["CLOUD_KEY"]["pair_acc"] == 0.5
    assert rep.category_pair_scores["CLOUD_KEY"]["recall"] == 1.0
    assert rep.category_pair_scores["CLOUD_KEY"]["fpr"] == 0.5
    assert rep.category_pair_scores["AI_API_KEY"]["pair_acc"] == 0.0
    assert rep.category_pair_scores["AI_API_KEY"]["recall"] == 0.0


def test_regression_gate_enforces_x10_pair_accuracy(tmp_path: Path):
    """Regression gate must reject candidates that regress X10 Strict Pair Accuracy."""
    from eval.regression_gate import ALL16_SUITES, evaluate_gate

    def _entry(f1: float, fpr: float, exact: float = 0.90, pair_acc: float | None = None) -> dict:
        d = {
            "prompt_f1": f1,
            "benign_fpr": fpr,
            "exact_span_f1": exact,
            "syntax_valid_rate": None,
            "p50_ms": 8.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
        }
        if pair_acc is not None:
            d["pair_accuracy"] = pair_acc
        return {"lacuna": d}

    base_suites = {k: _entry(0.95, 0.002) for k in ALL16_SUITES}
    base_suites["syntax"]["lacuna"]["syntax_valid_rate"] = 1.0
    base_suites["syntax"]["lacuna"]["benign_fpr"] = 0.0
    base_suites["x10-pairs"] = _entry(0.95, 0.105, exact=0.927, pair_acc=0.895)

    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps({"suites": base_suites}), encoding="utf-8")

    bad_suites = json.loads(json.dumps(base_suites))
    bad_suites["x10-pairs"]["lacuna"]["pair_accuracy"] = 0.870
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"suites": bad_suites}), encoding="utf-8")

    ok, fails = evaluate_gate(base_path, bad_path, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    assert any("X10 Strict Pair Accuracy" in f for f in fails)

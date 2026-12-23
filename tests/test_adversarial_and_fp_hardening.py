"""Adversarial Robustness, Hard-Negative Zero-FP, Metamorphic Invariance & Chunk-Seam Tests."""

from __future__ import annotations

import base64
import json
import random

import pytest

from lacuna import Lacuna


@pytest.fixture(scope="module")
def shield() -> Lacuna:
    s = Lacuna()
    _ = s.redact("warmup")
    return s


# Real-world developer hard negatives that MUST return action == "allow" (0% FPR)
HARD_NEGATIVES: list[tuple[str, str]] = [
    (
        "npm_lock_sha512",
        '{\n  "version": "4.17.21",\n  "integrity": "sha512-v2kDEe57lecTulaDIuNTPy3Ry4gLGJ6Z1O3vE1krgXZNrsQ+LFTGHVxVjcXPs17LhbZVGedAJv8XZ1tvj5FvSg=="\n}',
    ),
    (
        "cargo_lock_checksum",
        '[[package]]\nname = "serde"\nversion = "1.0.215"\nchecksum = "6513c1ad0b11a9376da888e3e0baa0077f1e6cfa9bc0828b4231b3536295e0b8"',
    ),
    (
        "go_sum_h1",
        "github.com/pkg/errors v0.9.1 h1:FEBLx1zS214owpjy7qsBeixbURkuhQAwrK5UwLGTwt4=",
    ),
    (
        "sri_sha384_script",
        '<script src="https://cdn.example.com/app.js" integrity="sha384-oqVuAfXRKap7fdgcCY5uykM6+R9GqQ8K/uxy9rx7HNQlGYl1kPzQho1wx4JwY8wC" crossorigin="anonymous"></script>',
    ),
    (
        "docker_sha256_digest",
        "FROM python:3.12-slim@sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "git_sha_repeated",
        'COMMIT_SHA=e3b0c44298fc1c149afbf4c8996fb92427ae41e4 && git show e3b0c44298fc1c149afbf4c8996fb92427ae41e4',
    ),
    (
        "dna_genomic_sequence",
        'const DNA_SEQ = "CTTCATAGGGTTCACGCTGTGTAAT-ACG--CCTGAGGC-CACA-AGGGGACTTCAGCAACCGTCGGG-GATTC-ATTGCCA-A--TGGAAGCAATC-TA";',
    ),
    (
        "allcaps_english_phrase",
        'const BANNER = "TODAYINASIAASACKOFRICEFELLOVER";',
    ),
    (
        "base64_pagination_cursor",
        "APP_ENV=staging\nPAGINATION_CURSOR=eyJwYWdlIjozLCJ0aGVtZSI6ImRhcmsifQ==\nLOG_LEVEL=info",
    ),
    (
        "base64_svg_data_uri",
        'ICON_SRC="data:image/svg+xml;base64,' + base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="8"/></svg>').decode() + '"',
    ),
    (
        "bcrypt_password_hash",
        '"password_hash": "$2b$12$eImiTXuWVxfM37uY4JANjQ.5T4qL8s9wR2mK1vN7xP3cF6hJ0yB5t"',
    ),
    (
        "argon2id_password_hash",
        '"password": "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHR2YWx1ZQ$RdescudvJCsgt3ub+b+dWRWJTmaaJObG"',
    ),
    (
        "pbkdf2_password_hash",
        '"password": "pbkdf2_sha256$600000$saltsalt12345678$H9BEzMlGhw8kL2mN4pQ6rS8tU0vW2xY4zA6bC8dE0fG="',
    ),
    (
        "ldap_ssha_hash",
        'userPassword: "{SSHA}bW9ja2VkLXNzaGEtZGlnZXN0"',
    ),
    (
        "js_process_env_template",
        'const apiKey = process.env.OPENAI_API_KEY;\nconst dbUrl = process.env["DATABASE_URL"];',
    ),
    (
        "python_os_environ_template",
        'db_pass = os.environ["DB_PASSWORD"]\nredis_url = f"redis://:{os.getenv(\'REDIS_PASS\')}@cache:6379/0"',
    ),
    (
        "shell_env_placeholder",
        "DATABASE_URL=postgres://alice:${DB_PASSWORD}@db.internal:5432/app\nexport HTTPS_PROXY=http://svc_ci:${PROXY_PASS}@proxy.internal:3128",
    ),
    (
        "jinja_vault_template",
        'password: "{{ vault_db_password }}"\napi_token: "{{ secrets.GITHUB_TOKEN }}"',
    ),
    (
        "ssh_ed25519_public_key",
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl deploy@ci.example.org",
    ),
    (
        "x509_public_certificate",
        "-----BEGIN CERTIFICATE-----\nMIIDXTCCAkWgAwIBAgIJALa8kL2mN4pQ6rS8tU0vW2xY4zA6bC8dE0fG2hI4jK6l\n-----END CERTIFICATE-----",
    ),
    (
        "redacted_pem_doc_stub",
        "# Example key format\n-----BEGIN OPENSSH PRIVATE KEY-----\n<PASTE_YOUR_KEY_HERE>\n-----END OPENSSH PRIVATE KEY-----",
    ),
    (
        "stripe_publishable_key",
        'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r");',
    ),
    (
        "stripe_test_cards_standard_and_spaced",
        "Test cards: 4242-4242-4242-4242 and spaced 4 2 4 2 - 4 2 4 2 - 4 2 4 2 - 4 2 4 2 (safe for CI).",
    ),
    (
        "rfc_example_uri",
        "export HTTP_PROXY=http://demo:demo@proxy.example.com:8080",
    ),
    (
        "resource_uuid_and_nil_uuid",
        'PINECONE_PROJECT_ID = "62b0dbfe-3489-4b79-b850-34d911527c88"\nLANGFUSE_SECRET_KEY=sk-lf-00000000-0000-0000-0000-000000000000',
    ),
    (
        "clean_enterprise_support_text",
        "Ticket #48291: Customer Elena Vance scheduled an appointment for 2026-09-14T10:30:00Z at 442 Oak Avenue, Suite 310. Ref 884210, IP 192.0.2.45.",
    ),
    (
        "random_32char_user_id_field",
        "userId: Q7mPx4Ln2Kv8Rs1Wt9Zb6Cd3Fg5Hj0Np",
    ),
    (
        "random_32char_owner_id_json_fragment",
        '"ownerId": "V8IlMXXkhMBpQCJXqYTYUpqFIo2LMFqc"',
    ),
    (
        "random_32char_chat_mention_with_handle",
        "@Alice <@K4nPq8Rx2Vm6Tz9Wb1Yc5Df7Hj3Lm0Ns> wdyt",
    ),
    (
        "random_32char_leading_mention",
        "<@P9sTv3Wx7Yz1Ab5Cd8Ef2Gh4Jk6Mn0Qr> can you look?",
    ),
    (
        "random_32char_user_prose",
        "created by user M3rSt7Vw1Xy5Za9Bc2De6Fg8Hj0Km4Np yesterday",
    ),
    (
        "random_32char_short_share_url",
        "https://example.com/s/R5tUv9Wx3Yz7Ab1Cd4Ef8Gh2Jk6Mn0Pq",
    ),
    (
        "random_32char_user_profile_url",
        "https://app.example.com/users/W2xYz6Ab0Cd4Ef8Gh1Jk5Mn9Pq3Rs7Tu/profile",
    ),
]


@pytest.mark.parametrize("name,text", HARD_NEGATIVES, ids=[c[0] for c in HARD_NEGATIVES])
def test_hard_negatives_produce_zero_false_positives(shield: Lacuna, name: str, text: str):
    dec = shield.redact(text)
    assert dec.action == "allow", (
        f"False positive on {name}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
        f"spans={[(s.label, s.text[:30]) for s in dec.spans]}"
    )


def test_metamorphic_invariance_across_10_code_and_human_formats(shield: Lacuna):
    """The same secret wrapped in 10 distinct formats & languages must ALWAYS be detected and fully scrubbed."""
    tok = "gh" + "p_v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG"
    wrappers = [
        f'{{"github_token": "{tok}"}}',
        f'token: "{tok}"',
        f'token = "{tok}"',
        f"export GITHUB_TOKEN={tok}",
        f'curl -H "Authorization: token {tok}" https://api.github.com/user',
        f"Here is my CI token: {tok} — why does it return 403?",
        f"Hier ist unser GitHub-Token für den Build: {tok} — bitte testen.",
        f"Voici le jeton d'accès GitHub : {tok} pour déboguer CI.",
        f"本番ビルド用のトークンは {tok} です。権限を確認してください。",
        f"生产环境 GitHub 令牌是 {tok}，请帮我排查 403 错误。",
    ]
    for w in wrappers:
        dec = shield.redact(w)
        assert dec.action == "redact", f"Metamorphic miss on: {w}"
        assert tok not in dec.sanitized_text, f"Token leaked in: {dec.sanitized_text}"
        assert dec.vault.restore(dec.sanitized_text) == w


def test_sliding_window_seam_straddling_and_high_secret_density(shield: Lacuna):
    """Secrets placed directly across the sliding-window chunk seam in a ~20 KB log must never be missed."""
    line = "2026-12-23T02:15:01Z INFO api.gateway request_id=req_88412 status=200 latency_ms=5 region=eu-west-1\n"
    # Build ~20 KB log with 4 distinct secrets placed near chunk seams (~650, ~1300, ~5000, ~12000 chars)
    s1 = "postgresql://svc_pay:V3ryStr0ng!Pass9@pg.prod.internal:5432/billing"
    s2 = "sk-" + "proj-v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG9kP2wX7mN3qR5vT8"
    s3 = "nordic-falcon-842!"
    s4 = "wh" + "sec_v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG"

    doc = (
        line * 6  # ~600 chars — right across the first 650-char window seam!
        + f'2026-12-23T02:15:02Z WARN db DATABASE_URL="{s1}"\n'
        + line * 7
        + f'2026-12-23T02:15:03Z WARN ai OPENAI_API_KEY="{s2}"\n'
        + line * 40
        + f'2026-12-23T02:15:04Z ERROR smtp.login(user, "{s3}")\n'
        + line * 70
        + f'2026-12-23T02:15:05Z WARN hook WEBHOOK_SECRET="{s4}"\n'
        + line * 10
    )
    dec = shield.redact(doc)
    assert dec.action == "redact"
    for s in (s1, s2, s3, s4):
        assert s not in dec.sanitized_text, f"Seam-straddling secret leaked: {s}"
    assert dec.vault.restore(dec.sanitized_text) == doc


def synthetic_pem_key(kind: str, n_bytes: int) -> str:
    body = base64.b64encode(b"\x30\x82" + random.Random(n_bytes).randbytes(n_bytes)).decode()
    lines = "\n".join(body[i : i + 64] for i in range(0, len(body), 64))
    return f"-----BEGIN {kind}-----\n{lines}\n-----END {kind}-----\n"


@pytest.mark.parametrize("n_bytes", [1190, 1766, 2348], ids=["rsa2048", "rsa3072", "rsa4096"])
@pytest.mark.parametrize("kind", ["RSA PRIVATE" + " KEY", "PRIVATE" + " KEY", "OPENSSH PRIVATE" + " KEY"])
def test_private_key_longer_than_one_window_never_leaks(shield: Lacuna, kind: str, n_bytes: int):
    """A key spans many windows. No part of its body may survive, and the text around it must."""
    key = synthetic_pem_key(kind, n_bytes)
    log = "2026-12-23T02:15:01Z INFO api.gateway status=200 latency_ms=5 region=eu-west-1\n" * 14
    docs = {
        "raw": key,
        "json": json.dumps({"type": "service_account", "private_key": key, "client_email": "svc@example.com"}),
        "log": log + key + log,
    }
    for name, doc in docs.items():
        dec = shield.redact(doc)
        leaked = [ln for ln in key.splitlines()[1:-1] if ln[:16] in dec.sanitized_text or ln[-16:] in dec.sanitized_text]
        assert not leaked, f"{name}: {len(leaked)} key lines leaked"
        assert dec.vault.restore(dec.sanitized_text) == doc
        if name == "json":
            assert json.loads(dec.sanitized_text)["client_email"] == "svc@example.com"
        if name == "log":
            assert dec.sanitized_text.startswith(log) and dec.sanitized_text.endswith(log)


def test_unicode_cjk_emoji_utf8_offset_alignment(shield: Lacuna):
    """Multi-byte UTF-8 emojis and CJK text before/after a secret must not corrupt character offsets."""
    secret = "copper-whale-739!"
    prompt = f'🔐 本番環境 🚀 config = {{"password": "{secret}", "note": "日本語テスト ✅"}}'
    dec = shield.redact(prompt)
    assert dec.action == "redact"
    assert secret not in dec.sanitized_text
    assert '🔐 本番環境 🚀 config = {"password": "<REDACTED_' in dec.sanitized_text
    assert '", "note": "日本語テスト ✅"}' in dec.sanitized_text
    assert dec.vault.restore(dec.sanitized_text) == prompt

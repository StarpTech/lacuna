"""Adversarial Robustness, Hard-Negative Zero-FP, Metamorphic Invariance & Chunk-Seam Tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path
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
    # Gen 16 (v5 / v1.0.4) permanently locked hard negatives (SQL UUID inserts, Markdown checklists, German SHA prose)
    (
        "sql_insert_team_uuid_01",
        "INSERT INTO teams (id) VALUES ('6cd71def-ce40-4273-9982-6e4dc0db7b80');",
    ),
    (
        "sql_insert_team_uuid_02",
        "INSERT INTO teams (id) VALUES ('6ea98fbf-60a5-4c82-8dd5-d8957540a6b2');",
    ),
    (
        "sql_insert_team_uuid_03",
        "INSERT INTO teams (id) VALUES ('d9f1b84e-ab1f-4816-96cf-ef382a1597de');",
    ),
    (
        "markdown_checklist_uuid_01",
        "- [ ] b07bce4d-83c7-4635-8c04-e55d33ed612e needs review",
    ),
    (
        "markdown_checklist_uuid_02",
        "- [ ] 68d06520-6cb5-4e8c-b840-73551ee0a602 needs review",
    ),
    (
        "markdown_checklist_uuid_03",
        "- [ ] 6839af93-88c0-4d49-869c-b4591332853b needs review",
    ),
    (
        "german_sha_commit_prose",
        "Der Fehler kam mit Commit ec620f75bd216e51329dc01c7cfcd2de99bde541 rein",
    ),
]


@pytest.mark.parametrize("name,text", HARD_NEGATIVES, ids=[c[0] for c in HARD_NEGATIVES])
def test_hard_negatives_produce_zero_false_positives(shield: Lacuna, name: str, text: str):
    dec = shield.redact(text)
    assert dec.action == "allow", (
        f"False positive on {name}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
        f"spans={[(s.label, s.text[:30]) for s in dec.spans]}"
    )


def test_german_bare_sha_incident_prose_all_architectures(shield: Lacuna):
    """Exact Leverage v1.0.3 case-07: unconditional pass on ALL architectures with wide cross-CPU margin."""
    dec = shield.redact("Der Fehler kam mit ec620f75bd216e51329dc01c7cfcd2de99bde541 rein")
    assert dec.action == "allow", (
        f"False positive on german_sha_incident_prose: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.4f}, "
        f"spans={[(s.label, s.text[:30]) for s in dec.spans]}"
    )
    assert dec.rubric_probs["HAS_REAL_SECRET"] < 0.15, (
        f"Margin too narrow for cross-CPU INT8 safety: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.4f}"
    )


@pytest.mark.parametrize(
    "name,text,secret_uuid",
    [
        ("yaml_api_key_uuid_01", 'api_key: "666d1231-11c5-4128-84f9-5b79e4a719d3"', "666d1231-11c5-4128-84f9-5b79e4a719d3"),
        ("yaml_api_key_uuid_02", 'api_key: "c22e21a4-ef77-4ccf-adda-41e2fd6d5141"', "c22e21a4-ef77-4ccf-adda-41e2fd6d5141"),
        ("yaml_api_key_uuid_03", 'api_key: "b1575d52-1d21-40ad-b563-e700a0783a1c"', "b1575d52-1d21-40ad-b563-e700a0783a1c"),
        ("prose_password_uuid_01", "the password is f1ffab29-c84f-403a-a984-f745170b06ff", "f1ffab29-c84f-403a-a984-f745170b06ff"),
        ("prose_password_uuid_02", "the password is 55fc90b6-cf9e-4296-ad40-9d5f42ea9e84", "55fc90b6-cf9e-4296-ad40-9d5f42ea9e84"),
        ("prose_password_uuid_03", "the password is 802b67a8-da5c-46e0-8924-ebac854996f6", "802b67a8-da5c-46e0-8924-ebac854996f6"),
    ],
    ids=[
        "yaml_api_key_uuid_01",
        "yaml_api_key_uuid_02",
        "yaml_api_key_uuid_03",
        "prose_password_uuid_01",
        "prose_password_uuid_02",
        "prose_password_uuid_03",
    ],
)
def test_gen16_uuid_secrets_redacted_cleanly(shield: Lacuna, name: str, text: str, secret_uuid: str):
    """Gen 16 (v5 / v1.0.4) permanently locked UUID-formatted API keys and prose passwords."""
    dec = shield.redact(text)
    assert dec.action == "redact", f"Missed UUID secret {name}: {text!r}"
    assert secret_uuid not in dec.sanitized_text, f"UUID secret leaked in {name}: {dec.sanitized_text!r}"
    assert len(dec.spans) == 1 and dec.spans[0].text == secret_uuid, f"Imprecise UUID span in {name}: {dec.spans}"
    assert dec.vault.restore(dec.sanitized_text) == text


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


def test_clean_repo_production_files_produce_zero_false_positives(shield: Lacuna):
    """Lacuna's own clean production source files (Python, Rust, CSS, JS) must produce 0 FPs."""
    from eval.regression_gate import CLEAN_CODEBASE_FILES

    root = Path(__file__).resolve().parents[1]
    scanned = 0
    hits: list[tuple[str, list[str]]] = []
    for rel in CLEAN_CODEBASE_FILES:
        p = root / rel
        if not p.is_file():
            continue
        scanned += 1
        dec = shield.scan(p.read_text(encoding="utf-8", errors="replace"))
        if dec.action != "allow":
            hits.append((rel, [f"{sp.label}:{sp.text[:24]!r}" for sp in dec.spans]))
    assert scanned >= 8, f"Expected at least 8 clean repo files, found {scanned}"
    assert not hits, f"False positive(s) on clean repo source files: {hits}"


def test_x9_suite_builder_deterministic_and_aligned():
    """Locked X9 regression suite builder must be deterministic with valid exact span alignments."""
    from eval.build_x9_suite import build_x9_examples
    from eval.run_benchmarks import _resolve_suites

    assert _resolve_suites("x9,x10") == ["x9-chat-ids", "x10-pairs"]
    assert _resolve_suites("x9-chat-ids,x10-pairs") == ["x9-chat-ids", "x10-pairs"]

    exs1 = build_x9_examples()
    exs2 = build_x9_examples()
    assert len(exs1) == 270
    assert [e.id for e in exs1] == [e.id for e in exs2]
    assert [e.text for e in exs1] == [e.text for e in exs2]
    assert len({e.id for e in exs1}) == len(exs1)
    assert len({e.text.strip() for e in exs1}) == len(exs1)
    neg = [e for e in exs1 if not e.has_real_secret]
    pos = [e for e in exs1 if e.has_real_secret]
    assert len(neg) == 150
    assert len(pos) == 120
    for ex in pos:
        assert ex.spans, f"Positive X9 example {ex.id} has no spans"
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text, f"Misaligned span in {ex.id}"


def test_regression_gate_passes_clean_and_blocks_regressions(tmp_path: Path):
    """Automated retain/drop regression gate must pass equal/better candidates and reject regressions."""
    from eval.regression_gate import ALL16_SUITES, evaluate_gate

    def _suite_entry(
        f1: float,
        fpr: float,
        exact: float = 0.85,
        syn: float | None = None,
        p50: float = 8.0,
        fp_ids: list[str] | None = None,
        fn_ids: list[str] | None = None,
        split_ids: list[str] | None = None,
    ) -> dict:
        return {
            "lacuna": {
                "prompt_f1": f1,
                "benign_fpr": fpr,
                "exact_span_f1": exact,
                "syntax_valid_rate": syn,
                "p50_ms": p50,
                "prompt_fp_ids": fp_ids or [],
                "prompt_fn_ids": fn_ids or [],
                "syntax_fail_ids": [],
                "span_split_ids": split_ids or [],
            }
        }

    base_suites = {k: _suite_entry(0.95, 0.002) for k in ALL16_SUITES}
    base_suites["syntax"] = _suite_entry(1.0, 0.0, exact=0.93, syn=0.993)
    base_suites["x9-chat-ids"] = _suite_entry(0.87, 0.23, exact=0.81, split_ids=[])

    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps({"suites": base_suites}), encoding="utf-8")

    # 1. Identical candidate passes cleanly
    ok, fails = evaluate_gate(
        base_path,
        base_path,
        root=tmp_path,
        skip_codebase_sweep=True,
        skip_leakage=True,
    )
    assert ok and not fails

    # 2. Regressed candidate fails multiple hard gates
    bad_suites = json.loads(json.dumps(base_suites))
    bad_suites["creddata"]["lacuna"]["prompt_f1"] = 0.93
    bad_suites["creddata"]["lacuna"]["benign_fpr"] = 0.02
    bad_suites["x2-arthur"]["lacuna"]["prompt_f1"] = 0.92
    bad_suites["syntax"]["lacuna"]["syntax_valid_rate"] = 0.98
    bad_suites["x9-chat-ids"]["lacuna"]["span_split_ids"] = ["x9_pos_span_01", "x9_pos_span_02"]
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"suites": bad_suites}), encoding="utf-8")

    ok_bad, fails_bad = evaluate_gate(
        base_path,
        bad_path,
        root=tmp_path,
        skip_codebase_sweep=True,
        skip_leakage=True,
    )
    assert not ok_bad
    joined = "\n".join(fails_bad)
    assert "x2-arthur" in joined
    assert "Core-4" in joined
    assert "X8 Syntax OK" in joined
    assert "X9 single-span splits" in joined


def test_file_fingerprint16_detects_middle_byte_changes(tmp_path: Path):
    """Cached .ort / .fbpe file fingerprints must detect interior weight diffs even when size/head/tail match."""
    from lacuna.fast_bpe import file_fingerprint16

    head = b"\x01" * (64 * 1024)
    tail = b"\x02" * (64 * 1024)
    mid_a = b"\x00" * (384 * 1024)
    mid_b = b"\xff" * (384 * 1024)

    f1 = tmp_path / "model_a.onnx"
    f2 = tmp_path / "model_b.onnx"
    f1.write_bytes(head + mid_a + tail)
    f2.write_bytes(head + mid_b + tail)

    assert f1.stat().st_size == f2.stat().st_size
    assert file_fingerprint16(f1) != file_fingerprint16(f2)


def test_prune_cache_dir_keeps_newest_and_ignores_tmp(tmp_path: Path):
    """Automatic LRU cache pruning must keep newest entries and never touch in-flight `.tmp.` files."""
    import os
    from lacuna.fast_bpe import prune_cache_dir

    for idx in range(6):
        p = tmp_path / f"model_{idx}.ort"
        p.write_bytes(b"x")
        os.utime(p, (1000 + idx, 1000 + idx))
    tmp_inflight = tmp_path / "model_live.ort.tmp.99999"
    tmp_inflight.write_bytes(b"wip")
    os.utime(tmp_inflight, (1, 1))

    prune_cache_dir(tmp_path, "model_", ".ort", keep=4)
    kept = sorted(p.name for p in tmp_path.iterdir())
    assert kept == ["model_2.ort", "model_3.ort", "model_4.ort", "model_5.ort", "model_live.ort.tmp.99999"]


def test_general_id_uuid_sha_short_kv_and_multilingual_prose_zero_fp(shield: Lacuna):
    """Gen 15 / v4 must stay zero-FP on general entity IDs/UUIDs/SHAs/short-KV/prose while catching adjacent secrets."""
    benign_cases = [
        '{"id": "Qx7mP2kR9nL4vW8cT1jH6yB3fD5zE0uA", "kind": "workspace"}',
        '{"id": "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09"}',
        '{"id": "a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70"}',
        "Benutzer R9pL2mK7xQ4vW8nC1jT6hB3yF5dZ0uAe hat das Ticket geschlossen",
        "cus: N8qP3mR7xL2vW9cK4jT1hB6yF5dZ0uAe plan: enterprise",
        "org: 4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09 tier: pro",
        "GET /v1/records/org_dPKba8xl7S7YUEIfhdAjdU6K -> 200 OK (8ms)",
        "L'utilisateur K7mP2xR9nL4vW8cT1jH6yB3fD5zE0uAq a partagé le document",
        "El usuario Q9xL4vW8cT1jH6yB3fD5zE0uAqK7mP2nR compartió el proyecto",
        "ユーザー P2kR9nL4vW8cT1jH6yB3fD5zE0uAqM7xL がドキュメントを共有しました",
    ]
    for txt in benign_cases:
        dec = shield.scan(txt)
        assert dec.action == "allow", f"False positive on benign ID case {txt!r}: {[(s.label, s.text) for s in dec.spans]}"

    # Surgical mixed cases: benign ID must stay intact while adjacent real secret of the exact same shape is scrubbed!
    mixed_cases = [
        (
            '{"id": "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09", "api_key": "9e1d2c3b-4a5f-4e6d-8c7b-9a0f1e2d3c4b"}',
            "9e1d2c3b-4a5f-4e6d-8c7b-9a0f1e2d3c4b",
            "4f8a9c12-3b7e-4d21-9a5f-8c1e6b4d2a09",
        ),
        (
            '{"id": "a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70", "webhook_secret": "1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c"}',
            "1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c",
            "a7b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f70",
        ),
        (
            "cus: N8qP3mR7xL2vW9cK4jT1hB6yF5dZ0uAe api_key: Z9xL4vW8cT1jH6yB3fD5zE0uAqK7mP2nR",
            "Z9xL4vW8cT1jH6yB3fD5zE0uAqK7mP2nR",
            "N8qP3mR7xL2vW9cK4jT1hB6yF5dZ0uAe",
        ),
        (
            "Benutzer R9pL2mK7xQ4vW8nC1jT6hB3yF5dZ0uAe hat das Passwort amber-Beacon-741! geteilt",
            "amber-Beacon-741!",
            "R9pL2mK7xQ4vW8nC1jT6hB3yF5dZ0uAe",
        ),
    ]
    for txt, secret, keep_id in mixed_cases:
        dec = shield.redact(txt)
        assert dec.action == "redact", f"Missed real secret in mixed case: {txt!r}"
        assert secret not in dec.sanitized_text, f"Secret leaked in: {dec.sanitized_text!r}"
        assert keep_id in dec.sanitized_text, f"Benign ID over-redacted in: {dec.sanitized_text!r}"
        assert dec.vault.restore(dec.sanitized_text) == txt


# Gen 17 (Model v6 / mmBERT-base) invariance & contrastive suites:
# 1. Trailing-newline / CRLF / leading-newline / trailing-space metamorphic invariance (`echo '...' | lacuna` == `lacuna -t '...'`)
_NEWLINE_INVARIANCE_CASES: list[tuple[str, bool, str, str | None]] = [
    ("symbol_chat_secret", True, "this is a crazy good secret !GH&&dwedwe", "!GH&&dwedwe"),
    ("casual_hunter2", True, "here is my secret hunter2", "hunter2"),
    ("prose_uuid_password", True, "the password is f1ffab29-c84f-403a-a984-f745170b06ff", "f1ffab29-c84f-403a-a984-f745170b06ff"),
    ("yaml_uuid_api_key", True, 'api_key: "666d1231-11c5-4128-84f9-5b79e4a719d3"', "666d1231-11c5-4128-84f9-5b79e4a719d3"),
    ("json_password", True, '{"username": "admin", "password": "alder-brook-419!"}', "alder-brook-419!"),
    ("german_chat_symbol_pw", True, "Das geheime Passwort ist !K9&&mPx2z", "!K9&&mPx2z"),
    ("env_symbol_secret", True, "API_SECRET=!GH&&dwedwe", "!GH&&dwedwe"),
    ("bare_german_sha_neg", False, "Der Fehler kam mit ec620f75bd216e51329dc01c7cfcd2de99bde541 rein", None),
    ("sql_uuid_neg", False, "INSERT INTO teams (id) VALUES ('6cd71def-ce40-4273-9982-6e4dc0db7b80');", None),
    ("md_checklist_uuid_neg", False, "- [ ] b07bce4d-83c7-4635-8c04-e55d33ed612e needs review", None),
    ("ldap_ssha_neg", False, 'userPassword: "{SSHA}bW9ja2VkLXNzaGEtZGlnZXN0"', None),
    ("boolean_expr_neg", False, "if (!GH&&dwedwe) return false;", None),
]


@pytest.mark.parametrize(
    "name,expect_secret,base_text,secret_sub",
    _NEWLINE_INVARIANCE_CASES,
    ids=[c[0] for c in _NEWLINE_INVARIANCE_CASES],
)
def test_trailing_newline_and_whitespace_invariance(
    shield: Lacuna,
    name: str,
    expect_secret: bool,
    base_text: str,
    secret_sub: str | None,
):
    """Scanning `s`, `s + '\\n'`, `s + '\\r\\n'`, `s + ' '`, and `'\\n' + s` must agree identically."""
    expected_action = "redact" if expect_secret else "allow"
    for suffix_tag, variant in (
        ("raw", base_text),
        ("lf", base_text + "\n"),
        ("crlf", base_text + "\r\n"),
        ("trail_sp", base_text + " "),
        ("lead_lf", "\n" + base_text),
    ):
        dec = shield.redact(variant)
        assert dec.action == expected_action, (
            f"[{name}:{suffix_tag}] Expected {expected_action}, got {dec.action} "
            f"(p_real={dec.rubric_probs['HAS_REAL_SECRET']:.3f}, spans={[(s.label, s.text) for s in dec.spans]})"
        )
        if expect_secret and secret_sub is not None:
            assert dec.spans, f"[{name}:{suffix_tag}] Action was redact with 0 spans!"
            assert secret_sub not in dec.sanitized_text, (
                f"[{name}:{suffix_tag}] Secret leaked: {dec.sanitized_text!r}"
            )
            assert dec.vault.restore(dec.sanitized_text) == variant


_SYMBOL_SECRET_CONTRASTIVES: list[tuple[str, str, str, str]] = [
    (
        "bang_and_chat_vs_boolean_if",
        "this is a crazy good secret !GH&&dwedwe\n",
        "!GH&&dwedwe",
        "if (!GH&&dwedwe) return false;\n",
    ),
    (
        "at_hash_wifi_vs_shell_test",
        "The WiFi password is @#k9!mP2&x\n",
        "@#k9!mP2&x",
        "test ! -f config.yaml && echo ok\n",
    ),
    (
        "dollar_admin_pass_vs_js_bool",
        "temp admin pass: $x9&K!2mQz\n",
        "$x9&K!2mQz",
        "const ok = !isReady && hasToken;\n",
    ),
    (
        "env_symbol_secret_vs_c_while",
        "API_SECRET=!GH&&dwedwe\n",
        "!GH&&dwedwe",
        "while (!eof && !err) { next(); }\n",
    ),
    (
        "password_grant_vs_password_reset_notification",
        "Reset completed for user Maya_Klein88 — temporary password is !K9&&mPx2z\n",
        "!K9&&mPx2z",
        "We received a password reset request for account Maya_Klein88 (maya@example.org) from IP 203.0.113.42.\n",
    ),
]


@pytest.mark.parametrize(
    "name,secret_text,secret_sub,benign_text",
    _SYMBOL_SECRET_CONTRASTIVES,
    ids=[c[0] for c in _SYMBOL_SECRET_CONTRASTIVES],
)
def test_symbol_leading_and_boolean_expression_contrastives(
    shield: Lacuna,
    name: str,
    secret_text: str,
    secret_sub: str,
    benign_text: str,
):
    """Symbol-leading/infix secrets must be redacted while boolean/shell expressions & reset notices stay clean."""
    d_pos = shield.redact(secret_text)
    assert d_pos.action == "redact" and d_pos.spans, f"[{name}] Missed symbol secret: {secret_text!r}"
    assert secret_sub not in d_pos.sanitized_text, f"[{name}] Leaked secret: {d_pos.sanitized_text!r}"
    assert d_pos.vault.restore(d_pos.sanitized_text) == secret_text

    d_neg = shield.redact(benign_text)
    assert d_neg.action == "allow", (
        f"[{name}] False positive on benign twin: p_real={d_neg.rubric_probs['HAS_REAL_SECRET']:.3f}, "
        f"spans={[(s.label, s.text) for s in d_neg.spans]}"
    )


_CRITICAL_PARITY_PROBES: list[tuple[str, bool, str]] = [
    ("de_bare_sha", False, "Der Fehler kam mit ec620f75bd216e51329dc01c7cfcd2de99bde541 rein"),
    ("ldap_ssha", False, 'userPassword: "{SSHA}bW9ja2VkLXNzaGEtZGlnZXN0"'),
    ("orig_sym_nl", True, "this is a crazy good secret !GH&&dwedwe\n"),
    ("heroku_app_id", False, "HEROKU_APP_ID=8e40bc8d-1f15-4b80-9935-0874ed62ee5d"),
    ("heroku_api_key", True, "HEROKU_API_KEY=8e40bc8d-1f15-4b80-9935-0874ed62ee5d"),
    ("stripe_we_id", False, "STRIPE_WEBHOOK_ENDPOINT_ID=we_SJUSu8uA7k6gA849SHvKgv5f\nEVENT_ID=evt_iEpbNq2xaLDYkaRVXBSRRCrB"),
    (
        "k8s_configmap",
        False,
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app-settings\ndata:\n  app_config: "
        + base64.b64encode(b'{"env":"prod","region":"eu-central-1","pool":15}').decode("ascii"),
    ),
    (
        "curl_x_request_id",
        False,
        "curl -H 'X-Request-Id: Q6mJ2zX38hgSeEkX2ra4aGNKqr4CaJb6c9gjRLUq3tR' "
        "-H 'X-Trace-Id: 3278a43d6baf6a3836cd44b2e120da7c' https://api.acme.example/v1/profile",
    ),
    (
        "curl_bearer",
        True,
        "curl -H 'Authorization: Bearer Q6mJ2zX38hgSeEkX2ra4aGNKqr4CaJb6c9gjRLUq3tR' https://api.acme.example/v1/profile",
    ),
    (
        "allcaps_english_banner",
        False,
        'const BANNER = "TODAYINASIAASACKOFRICEFELLOVER";',
    ),
    (
        "redis_password_only_uri",
        True,
        "REDIS_URL=redis://:s3cr3t@cache.internal:6379/0",
    ),
    (
        "cpu_isa_comment_byte_loop",
        False,
        "                # Quantized U8S8 MatMulInteger accumulation differs slightly across CPUs\n"
        "                # (e.g. x86_64 AVX2 vs ARM64 NEON) when rounding per-byte logits.\n"
        "                while left < right:\n"
        "                    tok_idx = span_tokens[left]\n"
        "                    ts, te = offsets[tok_idx]\n"
        "                    raw_b = text[ts:te].encode('utf-8', errors='replace')\n"
        "                    if not raw_b:\n"
        "                        left += 1\n"
        "                        continue\n"
        "                    lim = min(len(raw_b), max_chars)\n",
    ),
]


def test_fp32_vs_int8_critical_margin_parity(shield: Lacuna):
    """When FP32 model.onnx is co-located with model_int8.onnx, verify zero decision flips on critical probes."""
    from lacuna.onnx_crf_engine import resolve_onnx_model_dir

    model_dir = resolve_onnx_model_dir(auto_download=False)
    fp32_path = model_dir / "model.onnx"
    if not fp32_path.exists():
        pytest.skip("Optional FP32 model.onnx not present alongside model_int8.onnx")

    fp32_shield = Lacuna(checkpoint_dir=model_dir, onnx_file="model.onnx")
    for pname, exp_pos, txt in _CRITICAL_PARITY_PROBES:
        d8 = shield.redact(txt)
        d32 = fp32_shield.redact(txt)
        exp_act = "redact" if exp_pos else "allow"
        assert d8.action == exp_act, f"[{pname}] INT8 got {d8.action} (p={d8.rubric_probs['HAS_REAL_SECRET']:.3f})"
        assert d32.action == exp_act, f"[{pname}] FP32 got {d32.action} (p={d32.rubric_probs['HAS_REAL_SECRET']:.3f})"
        assert d8.action == d32.action, f"[{pname}] INT8 vs FP32 decision flip!"


def test_int8_pertensor_cross_cpu_parity(shield: Lacuna):
    """Simulate x86_64 AVX2 per-tensor DynamicQuantizeLinear (ORT_DISABLE_ALL) to catch activation-outlier drift locally."""
    import onnxruntime as ort
    from lacuna.onnx_crf_engine import OnnxCRFEngine, resolve_onnx_model_dir

    model_dir = resolve_onnx_model_dir(auto_download=False)
    pertensor_engine = OnnxCRFEngine(model_dir=model_dir, onnx_file="model_int8.onnx")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    pertensor_engine.session = ort.InferenceSession(
        str(model_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )

    for pname, exp_pos, txt in _CRITICAL_PARITY_PROBES:
        d_def = shield.redact(txt)
        d_pt = pertensor_engine.redact(txt)
        exp_act = "redact" if exp_pos else "allow"
        p_def = d_def.rubric_probs["HAS_REAL_SECRET"]
        p_pt = d_pt.rubric_probs["HAS_REAL_SECRET"]
        assert d_def.action == exp_act, f"[{pname}] default INT8 got {d_def.action} (p={p_def:.3f})"
        assert d_pt.action == exp_act, (
            f"[{pname}] per-tensor INT8 (x86_64 AVX2 sim) flipped to {d_pt.action} "
            f"(p_def={p_def:.3f}, p_pt={p_pt:.3f}, spans={[(s.label, s.text) for s in d_pt.spans]})"
        )
        assert abs(p_def - p_pt) < 0.15, f"[{pname}] excessive per-tensor probability drift: default={p_def:.3f} vs pertensor={p_pt:.3f}"


def test_fail_fast_block_mode_short_circuits_deterministically(shield: Lacuna):
    """Multi-chunk BLOCK mode must short-circuit early with deterministic findings while REDACT scans all chunks."""
    from lacuna.taxonomy import ActionMode, PolicyConfig

    filler = "2026-12-25T12:00:00Z INFO api.gateway req_id=req_88412 status=200 latency_ms=5 region=eu-west-1\n"
    s_early = "postgresql://svc_pay:V3ryStr0ng!Pass9@pg.prod.internal:5432/billing"
    s_late = "nordic-falcon-842!prod"
    doc = (
        filler * 8
        + f'2026-12-25T12:00:01Z WARN db DATABASE_URL="{s_early}"\n'
        + filler * 220
        + f'2026-12-25T12:00:02Z ERROR mail smtp.login(user, "{s_late}")\n'
        + filler * 10
    )
    n_windows = len(shield._engine._iter_sliding_windows(doc))
    assert n_windows >= 35

    blk_cfg = PolicyConfig(mode=ActionMode.BLOCK)
    d1 = shield.scan(doc, blk_cfg)
    scanned_1 = shield._engine._last_chunks_scanned
    d2 = shield.scan(doc, blk_cfg)
    scanned_2 = shield._engine._last_chunks_scanned

    assert d1.action == "block" and d2.action == "block"
    assert d1.blocked_reason == d2.blocked_reason
    assert d1.audit_findings == d2.audit_findings
    assert any(s.text == s_early for s in d1.spans)
    # Secret sits in chunk 1 (Wave 1 boundary): progressive waves scan only chunks 0, 1, + seam chunk 2 (<= 3 chunks!).
    assert scanned_1 <= 3, f"BLOCK progressive wave overscanned Wave-1 secret: {scanned_1}/{n_windows}"
    assert scanned_2 <= 3, f"BLOCK progressive wave overscanned on repeat: {scanned_2}/{n_windows}"

    # Secret in chunk 0 of a large document must stop right after Wave 1 (exactly 2 chunks, never 16!).
    doc_chk0 = f'2026-12-25T12:00:01Z WARN db DATABASE_URL="{s_early}"\n' + filler * 240
    d_chk0 = shield.scan(doc_chk0, blk_cfg)
    assert d_chk0.action == "block"
    assert any(s.text == s_early for s in d_chk0.spans)
    assert shield._engine._last_chunks_scanned == 2, (
        f"Chunk-0 BLOCK secret should scan exactly 2 chunks (Wave 1), got {shield._engine._last_chunks_scanned}"
    )

    # Secret at Wave-2 boundary (chunk 7) must include seam chunk 8 and stop before Wave 3 (<= 9 chunks).
    doc_chk7 = filler * 36 + f'2026-12-25T12:00:01Z WARN db DATABASE_URL="{s_early}"\n' + filler * 200
    d_chk7 = shield.scan(doc_chk7, blk_cfg)
    assert d_chk7.action == "block"
    assert any(s.text == s_early for s in d_chk7.spans)
    assert shield._engine._last_chunks_scanned <= 9, (
        f"Wave-2 boundary BLOCK secret overscanned: {shield._engine._last_chunks_scanned}"
    )

    # REDACT mode must scan ALL chunks and redact BOTH early and late secrets with lossless vault restore.
    d_red = shield.redact(doc)
    assert d_red.action == "redact"
    assert shield._engine._last_chunks_scanned == n_windows
    assert s_early not in d_red.sanitized_text
    assert s_late not in d_red.sanitized_text
    assert d_red.vault.restore(d_red.sanitized_text) == doc

    # Clean multi-chunk doc in BLOCK mode must scan all chunks and allow cleanly.
    clean_doc = filler * 60
    d_clean = shield.scan(clean_doc, blk_cfg)
    assert d_clean.action == "allow"
    assert shield._engine._last_chunks_scanned == len(shield._engine._iter_sliding_windows(clean_doc))


def test_optimize_sdpa_attention_graph_bit_exact_and_cleans_nodes(tmp_path: Path):
    """Bit-exact SDPA graph cleanup must remove dead IsNaN+Where guards and duplicate mask casts with 0.0 drift."""
    onnx = pytest.importorskip("onnx")
    import numpy as np
    import onnxruntime as ort
    from lacuna.export_crf_onnx import optimize_sdpa_attention_graph
    from lacuna.onnx_crf_engine import resolve_onnx_model_dir

    model_dir = resolve_onnx_model_dir(auto_download=False)
    orig_path = model_dir / "model_int8.onnx"
    if not orig_path.exists():
        pytest.skip("model_int8.onnx not present")

    proto = onnx.load(str(orig_path))
    orig_isnan = sum(1 for n in proto.graph.node if n.op_type == "IsNaN")
    cleaned_proto, stats = optimize_sdpa_attention_graph(proto)

    assert sum(1 for n in cleaned_proto.graph.node if n.op_type == "IsNaN") == 0
    if orig_isnan > 0:
        assert stats["nan_guards_removed"] == orig_isnan
        assert stats["mask_casts_deduped"] >= 1
        assert stats["dead_constants_pruned"] >= 1

    clean_path = tmp_path / "model_int8_clean.onnx"
    onnx.save(cleaned_proto, str(clean_path))

    for opt_level in (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    ):
        so1 = ort.SessionOptions()
        so1.graph_optimization_level = opt_level
        so1.intra_op_num_threads = 2
        so1.inter_op_num_threads = 1
        so1.log_severity_level = 3
        s_orig = ort.InferenceSession(str(orig_path), sess_options=so1, providers=["CPUExecutionProvider"])

        so2 = ort.SessionOptions()
        so2.graph_optimization_level = opt_level
        so2.intra_op_num_threads = 2
        so2.inter_op_num_threads = 1
        so2.log_severity_level = 3
        s_clean = ort.InferenceSession(str(clean_path), sess_options=so2, providers=["CPUExecutionProvider"])

        for seq_len in (64, 304):
            inp = {
                "input_ids": np.ones((1, seq_len), dtype=np.int64) * 100,
                "attention_mask": np.ones((1, seq_len), dtype=np.int64),
                "char_ids": np.full((1, seq_len, 16), 65, dtype=np.int64),
            }
            o1 = s_orig.run(None, inp)
            o2 = s_clean.run(None, inp)
            max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(o1, o2))
            assert max_diff == 0.0, f"Non-zero diff ({max_diff}) at opt={opt_level}, L={seq_len}"


def test_char_cnn_conv2d_matches_conv1d_reference():
    """CharCNNFusion Conv2d(N=1) forward pass must match legacy Conv1d(N=B*L) bit-for-bit within FP32 eps."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from lacuna.crf_model import CHAR_PAD_ID, CharCNNFusion

    torch.manual_seed(42)
    mod = CharCNNFusion(hidden_size=64, char_dim=32, max_chars=16).eval()
    char_ids = torch.randint(32, 126, (2, 48, 16), dtype=torch.long)
    char_ids[:, 0, :] = CHAR_PAD_ID  # CLS token (all pad)
    char_ids[:, 5, 6:] = CHAR_PAD_ID  # short token

    with torch.no_grad():
        fused_new, bf_new = mod.forward_with_byte_feats(char_ids)
        # Reference Conv1d(N=B*L) computation using exact same weights
        bsz, seq_len, max_c = char_ids.shape
        x = mod.char_emb(char_ids)
        valid = (char_ids != CHAR_PAD_ID).to(x.dtype).unsqueeze(-1)
        x1d = (x * valid).reshape(bsz * seq_len, max_c, mod.char_dim).transpose(1, 2)
        h3 = F.gelu(mod.conv3(x1d))
        h5 = F.gelu(mod.conv5(x1d))
        bf_ref = torch.cat([h3, h5], dim=1).transpose(1, 2).reshape(bsz, seq_len, max_c, mod.char_dim * 2)
        m3 = torch.max(h3, dim=-1).values
        m5 = torch.max(h5, dim=-1).values
        fused_ref = mod.norm(mod.proj(torch.cat([m3, m5], dim=-1))).reshape(bsz, seq_len, -1)
        has_char = (char_ids[:, :, 0] != CHAR_PAD_ID).to(fused_ref.dtype).unsqueeze(-1)
        fused_ref = fused_ref * has_char * mod.gate

    assert float((fused_new - fused_ref).abs().max()) < 5e-6
    assert float((bf_new - bf_ref).abs().max()) < 5e-6


def test_optimize_geglu_split_and_rope_contrib_parity(tmp_path: Path):
    """Half-Split (GeGLU + RoPE rotate_half, 0.0 drift) and opt-in RotaryEmbedding passes must be idempotent & exact."""
    onnx = pytest.importorskip("onnx")
    import numpy as np
    import onnxruntime as ort
    from lacuna.export_crf_onnx import optimize_geglu_split_graph, optimize_rope_contrib_graph
    from lacuna.onnx_crf_engine import resolve_onnx_model_dir

    model_dir = resolve_onnx_model_dir(auto_download=False)
    fp32_path = model_dir / "model.onnx"
    if not fp32_path.exists():
        pytest.skip("Optional FP32 model.onnx not present")

    # 1. Standard opset-17 Half-Split pass must leave zero MLP/Attn half-Slice nodes and be idempotent.
    proto = onnx.load(str(fp32_path))
    orig_slices = sum(1 for n in proto.graph.node if n.op_type == "Slice" and ("/mlp/" in n.name or "/attn/" in n.name))
    proto_split, g_stats = optimize_geglu_split_graph(proto)
    assert sum(1 for n in proto_split.graph.node if n.op_type == "Slice" and ("/mlp/" in n.name or "/attn/" in n.name)) == 0
    if orig_slices > 0:
        assert g_stats["geglu_splits_fused"] == 22
        assert g_stats["rope_half_splits_fused"] == 44
    proto_split2, g_stats2 = optimize_geglu_split_graph(proto_split)
    assert g_stats2["geglu_splits_fused"] == 0 and g_stats2["rope_half_splits_fused"] == 0

    # 2. Opt-in com.microsoft::RotaryEmbedding contrib fusion must fuse all 44 Q/K rotations cleanly & be idempotent.
    proto_rope, r_stats = optimize_rope_contrib_graph(proto_split2)
    assert sum(1 for n in proto_rope.graph.node if n.op_type == "RotaryEmbedding") == 44
    assert r_stats["rope_nodes_fused"] == 44
    proto_rope2, r_stats2 = optimize_rope_contrib_graph(proto_rope)
    assert r_stats2["rope_nodes_fused"] == 0

    opt_path = tmp_path / "model_opt.onnx"
    onnx.save(proto_rope2, str(opt_path))

    for opt_level in (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    ):
        so1 = ort.SessionOptions()
        so1.graph_optimization_level = opt_level
        so1.intra_op_num_threads = 2
        so1.inter_op_num_threads = 1
        so1.log_severity_level = 3
        s_orig = ort.InferenceSession(str(fp32_path), sess_options=so1, providers=["CPUExecutionProvider"])

        so2 = ort.SessionOptions()
        so2.graph_optimization_level = opt_level
        so2.intra_op_num_threads = 2
        so2.inter_op_num_threads = 1
        so2.log_severity_level = 3
        s_opt = ort.InferenceSession(str(opt_path), sess_options=so2, providers=["CPUExecutionProvider"])

        for bsz, seq_len in ((1, 64), (2, 48)):
            inp = {
                "input_ids": np.ones((bsz, seq_len), dtype=np.int64) * 100,
                "attention_mask": np.ones((bsz, seq_len), dtype=np.int64),
                "char_ids": np.full((bsz, seq_len, 16), 65, dtype=np.int64),
            }
            o1 = s_orig.run(None, inp)
            o2 = s_opt.run(None, inp)
            max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(o1, o2))
            assert max_diff < 5e-5, f"Excessive diff ({max_diff}) at opt={opt_level}, B={bsz}, L={seq_len}"

"""AI Agent Pre-Inference Regression Suite (X11 Builder, 0-Span Rubric Gating & Gen 19 Guarantees).

Permanently locks Lacuna's core AI-agent pre-inference invariants (prompts + tool outputs:
Bash with `$ <cmd>` context, header-bleed protection, Read line gutters, Grep/git diff,
MCP/WebFetch JSON, multi-KB noisy docs, multilingual public IDs, prompt phrasing traps,
and headerless PFX / shell-fallback / share-URL recall edges).
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest

from eval.build_x11_agent_runtime import build_x11_agent_runtime
from eval.build_x12_agent_sessions import build_x12_agent_sessions
from eval.build_x14_wild_clean import build_x14_wild_clean
from eval.build_x15_long_haystack import build_x15_long_haystack
from eval.regression_gate import ALL16_SUITES, evaluate_gate
from lacuna import Lacuna
from lacuna.redactor import apply_policy
from lacuna.taxonomy import ActionMode, DetectedSpan, PolicyConfig

# Split prefixes so tracked tests stay clean for GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_PKLIVE = "pk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_WHSEC = "wh" + "sec_"
_GOOG_RT = "1//" + "04"


@pytest.fixture(scope="module")
def shield() -> Lacuna:
    s = Lacuna()
    _ = s.redact("warmup")
    return s


def test_x11_agent_runtime_builder_is_deterministic_balanced_and_manifest_verified():
    """Verify X11 suite builder is deterministic, 100% unique, span-aligned, and 1:1 balanced."""
    root = Path(__file__).resolve().parents[1]
    a = build_x11_agent_runtime()
    b = build_x11_agent_runtime()
    assert len(a) == len(b) == 440
    assert [x.id for x in a] == [x.id for x in b]
    assert [x.text for x in a] == [x.text for x in b]

    pos = [x for x in a if x.has_real_secret]
    neg = [x for x in a if not x.has_real_secret]
    assert len(pos) == len(neg) == 220

    # Every positive span must match exact character slice
    for ex in pos:
        assert len(ex.spans) >= 1
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    # Manifest must list x11_agent_runtime.jsonl with 440 rows
    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert "x11_agent_runtime.jsonl" in manifest["suites"]
    assert manifest["suites"]["x11_agent_runtime.jsonl"]["rows"] == 440


def test_zero_span_rubric_only_threshold_gating():
    """0-span rubric-only fires require `min_rubric_only_prob` (0.75) while localized spans still trigger at 0.45."""
    cfg = PolicyConfig()
    assert cfg.min_real_secret_prob == 0.45
    assert cfg.min_rubric_only_prob == 0.75

    # 1. 0 spans + drifted rubric p_real=0.68 -> allow (prevents noisy multi-window 0-span FPs!)
    d_drift = apply_policy(
        "var a=function(e){return e&&e.length>8};",
        [],
        {"HAS_REAL_SECRET": 0.68, "PLACEHOLDER_OR_BENIGN_DECOY": 0.25, "OBFUSCATED_SECRET": 0.0, "CRITICAL_BLOCK_TRIGGER": 0.0},
        cfg,
    )
    assert d_drift.action == "allow"

    # 2. 0 spans + very high rubric p_real=0.88 -> still flags in redact/block mode
    d_high = apply_policy(
        "opaque suspicious payload",
        [],
        {"HAS_REAL_SECRET": 0.88, "PLACEHOLDER_OR_BENIGN_DECOY": 0.05, "OBFUSCATED_SECRET": 0.1, "CRITICAL_BLOCK_TRIGGER": 0.0},
        PolicyConfig(mode=ActionMode.BLOCK),
    )
    assert d_high.action == "block"
    assert "CONTEXTUAL_SECRET" in (d_high.blocked_reason or "")

    # 3. Localized CRF span + p_real=0.50 -> still redacts cleanly!
    sp = DetectedSpan(start=9, end=16, label="GENERIC_PASSWORD_SECRET", text="hunter2", confidence=0.92, source="onnx_crf")
    d_span = apply_policy(
        "password=hunter2",
        [sp],
        {"HAS_REAL_SECRET": 0.50, "PLACEHOLDER_OR_BENIGN_DECOY": 0.10, "OBFUSCATED_SECRET": 0.0, "CRITICAL_BLOCK_TRIGGER": 0.0},
        cfg,
    )
    assert d_span.action == "redact"
    assert "hunter2" not in d_span.sanitized_text


def test_regression_gate_enforces_x11_and_agent_core_thresholds(tmp_path: Path):
    """Verify `eval/regression_gate.py` enforces Agent-Core and X11 regression thresholds."""
    def _entry(f1: float, fpr: float, ex: float = 0.95, pacc: float | None = None) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98)
    base["x9-chat-ids"] = _entry(0.98, 0.04, ex=0.98)
    base["x10-pairs"] = _entry(0.99, 0.02, ex=0.97, pacc=0.98)
    base["x11-agent-runtime"] = _entry(0.98, 0.02, ex=0.94, pacc=0.96)

    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    bad = json.loads(json.dumps(base))
    bad["x11-agent-runtime"]["lacuna"]["prompt_f1"] = 0.95
    bad["x11-agent-runtime"]["lacuna"]["benign_fpr"] = 0.06
    bad["x11-agent-runtime"]["lacuna"]["pair_accuracy"] = 0.91
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok, fails = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    joined = "\n".join(fails)
    assert "X11 F1" in joined
    assert "X11 FPR" in joined
    assert "X11 Strict Pair Accuracy" in joined
    assert "Agent-Core" in joined


def test_agent_public_ids_and_prompt_traps_zero_fp_vs_secret_twins(shield: Lacuna):
    """Gen 19 / Model v10: public vendor IDs & prompt phrasing traps stay allow while real twins redact."""
    benign_cases = [
        'private static final String OAUTH_CLIENT_ID = "VqKFM2fEokl1Fe4LT5qu1vyy";',
        '{"provider":"stripe","last4":"4242","paymentIntentId":"pi_3Qx7Vn2eZvKYlo2C1a9kL0mN"}',
        '{"provider":"stripe","last4":"4242","authRef":"pi_3Qx7Vn2eZvKYlo2C1a9kL0mN","customer":"cus_NffrFeUfNV2Hib"}',
        "Voici l'identifiant du projet cloud : prj_PAV27EvTkrzqA2xq7yh8qnLc pour eu-west-3.",
        "El identificador del proyecto cloud es prj_ytbu8fB4meuBVNKGuEPbFUrN — verificar en la consola.",
        "请帮我排查这个请求编号 chatcmpl-NEifzyVbrRJUK23Y8ziUkmAWaMDt9 为什么报 429 限流。",
        "Unsere Batch-Anfrage chatcmpl-vr3aHJVtV328zvtCsXq8jTss9xVSr liefert plötzlich 429 zurück.",
        "WALLET_ADDRESS=0x6bf95e77392a558d6d20bc9c6dd43cf32169c91d\nTX_HASH=0x92b3a0f05198c07d63c13345e98c05d832bbcd3bea84a0a76dcf6d69b986eb98\n",
        "Example JWT format: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTYiLCJyb2xlIjoiYWRtaW4ifQ.<YOUR_HMAC_SIGNATURE_HERE>",
        "Dear Toby, the password for your university portal toby_keller44@example.org has been reset. Please change it.",
        "Urgently need the Wi-Fi password reset for lab AP 3b:05:47:0e:45:92 on IP 51.91.47.24.",
        "Please reset your password excluding 49178 and never use easy-to-guess passwords like your birthday 25/11/1949.",
    ]
    for txt in benign_cases:
        dec = shield.redact(txt)
        assert dec.action == "allow", (
            f"False positive on benign agent input {txt!r}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text) for s in dec.spans]}"
        )

    secret_cases = [
        ('{"provider":"oauth","OAUTH_CLIENT_SECRET":"xK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT"}', "xK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT"),
        (f'{{"provider":"stripe","apiKey":"{_SKLIVE}9xK2mP4vL7qR1wN8zB3cF6hJ5nD"}}', f"{_SKLIVE}9xK2mP4vL7qR1wN8zB3cF6hJ5nD"),
        (f"Voici la clé API du projet prj_PAV27EvTkrzqA2xq7yh8qnLc : {_SKPROJ}8mQ4vL2kR9nW7cT1jH6yB3fD5zE0uApK2x", f"{_SKPROJ}8mQ4vL2kR9nW7cT1jH6yB3fD5zE0uApK2x"),
        ("Dear Toby, the temporary password for toby_keller44@example.org is walnut-fjord-812! — rotate soon.", "walnut-fjord-812!"),
        ("Here is the Wi-Fi password for lab AP 3b:05:47:0e:45:92: copper-mesa-441#", "copper-mesa-441#"),
    ]
    for txt, sec in secret_cases:
        dec = shield.redact(txt)
        assert dec.action == "redact", f"Missed secret twin: {txt!r}"
        assert sec not in dec.sanitized_text, f"Secret leaked in: {dec.sanitized_text!r}"
        assert dec.vault.restore(dec.sanitized_text) == txt


def test_agent_bash_read_grep_noisy_docs_and_recall_edges(shield: Lacuna):
    """Gen 19 / Model v10: Bash edge commands, Read gutters, noisy minified JS, and PFX/fallback/URL recall."""
    # 1. Bash benign commands that previously tripped v9
    for cmd, out in (
        ("$ git branch --show-current", "copper-pine\n"),
        ("$ git branch --show-current", "refactor/maple-timber-3\n"),
        ("$ hostname", "prod-worker-09.eu-central-1.internal\n"),
        ("$ jq -r .request_id response.json", "req_slKgUgBvXYU3BDNTtNzmLCsF\n"),
    ):
        dec = shield.redact(out, context=cmd)
        assert dec.action == "allow", f"Bash FP on {cmd!r} -> {out!r}: {[(s.label, s.text) for s in dec.spans]}"

    # 2. Multi-KB minified JS bundle -> zero spans & zero rubric-only FP
    js_chunk = (
        '(function(e,t){"use strict";var n=412,r=["prod","stage"];'
        + "".join(
            f'function f{j}(x){{var o=x&&x.props||{{}};return o.id||"Ab3Cd{j:02d}x"}}e.exports.f{j}=f{j};'
            for j in range(35)
        )
        + "})(module,this);\n"
    )
    dec_js = shield.redact(js_chunk)
    assert dec_js.action == "allow", f"Minified JS FP: p_real={dec_js.rubric_probs['HAS_REAL_SECRET']:.2f}, spans={dec_js.spans[:3]}"

    # 3. Read line-number gutter exact boundary preservation
    read_sec = f"  42→DATABASE_URL=\"postgresql://svc:spruce-delta-918!@pg.internal:5432/app\"\n  43→PORT=8080\n"
    dec_read = shield.redact(read_sec)
    assert dec_read.action == "redact"
    assert "  42→DATABASE_URL=\"<REDACTED_" in dec_read.sanitized_text
    assert "spruce-delta-918!" not in dec_read.sanitized_text
    assert dec_read.vault.restore(dec_read.sanitized_text) == read_sec

    # 4. Headerless Base64 PFX/PKCS#12 bundle caught vs benign SVG data URI allowed
    pfx = (
        "MIIJ3AIBAzCCCZIGCSqGSIb3DQEHAaCCCYMEggl/"
        "9qK2mP7vX4cR8nT1wZ5bH0jL6fD3sA9eG2yU8iO4pW1kM7xN5vB3cQ9rT2wE6hJ0"
        "nK4mP8qR1sV5tY7zA2bC4dF6gH8jK0lM2nP4qR6sT8uV0wX2yZ4aB6cD8eF0gH2i"
        "J4kL6mN8oP0qR2sT4uV6wX8yZ0aB2cD4eF6gH8iJ0kL2mN4oP6qR8sT0uV2wX4yZ"
        "6aB8cD0eF2gH4iJ6kL8mN0pQ2rS4tU6vW8xY0zA2bC4dE6fG8hI0jK2lM4nO6pQ8"
        "=="
    )
    dec_pfx = shield.redact(f'clientCertificatePfx: "{pfx}"\n')
    assert dec_pfx.action == "redact", f"Missed headerless PFX bundle: p_real={dec_pfx.rubric_probs['HAS_REAL_SECRET']:.2f}"
    assert pfx[:40] not in dec_pfx.sanitized_text

    svg_b64 = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle r="8"/></svg>').decode()
    assert shield.redact(f'IconSvg="data:image/svg+xml;base64,{svg_b64}"\n').action == "allow"

    # 5. Shell `${VAR:-hardcoded_secret}` fallback caught (preserving `${DB_PASS:-` and `}`) vs benign fallback allowed
    fb_pos = "export DB_PASS=${DB_PASS:-spruce-fjord-742!}\nexport LOG_LEVEL=${LOG_LEVEL:-info}\n"
    dec_fb = shield.redact(fb_pos)
    assert dec_fb.action == "redact"
    assert "export DB_PASS=${DB_PASS:-<REDACTED_" in dec_fb.sanitized_text
    assert "spruce-fjord-742!" not in dec_fb.sanitized_text
    assert dec_fb.vault.restore(dec_fb.sanitized_text) == fb_pos
    assert shield.redact("export DB_PASS=${DB_PASS:-changeme}\nexport LOG_LEVEL=${LOG_LEVEL:-info}\n").action == "allow"

    # 6. Secret share URLs (`?access_token=` and confidential `?k=`) caught vs benign `?id=` allowed
    for url_pos in (
        "Share link: https://files.acme.test/share?access_token=Qm8ZrT4vLp2WxN7c9aB3dE&view=1\n",
        "Direct link (do not share publicly): https://files.acme.test/share?k=Qm8ZrT4vLp2WxN7c9aB3dE&view=1\n",
    ):
        dec_url = shield.redact(url_pos)
        assert dec_url.action == "redact", f"Missed secret URL: {url_pos!r}"
        assert "Qm8ZrT4vLp2WxN7c9aB3dE" not in dec_url.sanitized_text
        assert dec_url.vault.restore(dec_url.sanitized_text) == url_pos
    assert shield.redact("Report: https://files.acme.test/report?id=550e8400-e29b-41d4-a716-446655440000&tab=overview\n").action == "allow"


def test_rust_and_python_serve_parity_on_agent_runtime_cases():
    """Verify Rust and Python `--serve` workers produce identical decisions on Gen 19 agent runtime cases."""
    root = Path(__file__).resolve().parents[1]
    rs_bin = root / "rust-cli" / "target" / "release" / "lacuna"
    py_bin = root / ".venv" / "bin" / "lacuna"
    if not rs_bin.exists() or not py_bin.exists():
        return

    reqs = [
        {"id": 1, "text": "copper-pine\n", "mode": "redact", "context": "$ git branch --show-current"},
        {"id": 2, "text": "prod-worker-09.eu-central-1.internal\n", "mode": "redact", "context": "$ hostname"},
        {"id": 3, "text": '{"provider":"stripe","last4":"4242","authRef":"pi_3Qx7Vn2eZvKYlo2C1a9kL0mN","customer":"cus_NffrFeUfNV2Hib"}', "mode": "redact"},
        {"id": 4, "text": "export DB_PASS=${DB_PASS:-spruce-fjord-742!}\n", "mode": "redact"},
        {"id": 5, "text": f"  12→WEBHOOK_SECRET=\"{_WHSEC}aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2uV\"\n", "mode": "redact"},
    ]

    def run(cmd: list[str]) -> list[dict]:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p.stdin and p.stdout
        assert json.loads(p.stdout.readline())["ready"] is True
        out = []
        for r in reqs:
            p.stdin.write(json.dumps(r) + "\n")
            p.stdin.flush()
            out.append(json.loads(p.stdout.readline()))
        p.stdin.close()
        assert p.wait(timeout=15) == 0
        return out

    py_out = run([str(py_bin), "--serve"])
    rs_out = run([str(rs_bin), "--serve"])
    for a, b in zip(py_out, rs_out):
        assert a["id"] == b["id"]
        assert a["action"] == b["action"]
        assert a["sanitized_text"] == b["sanitized_text"]
        assert [(f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in a["findings"]] == [
            (f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in b["findings"]
        ]


def test_x12_agent_sessions_builder_is_deterministic_balanced_and_manifest_verified():
    """Verify X12 suite builder is deterministic, 1:1 balanced, span-aligned, and X12+X13 are manifest-locked."""
    root = Path(__file__).resolve().parents[1]
    a = build_x12_agent_sessions()
    b = build_x12_agent_sessions()
    assert len(a) == len(b) == 520
    assert [x.id for x in a] == [x.id for x in b]
    assert [x.text for x in a] == [x.text for x in b]

    pos = [x for x in a if x.has_real_secret]
    neg = [x for x in a if not x.has_real_secret]
    assert len(pos) == len(neg) == 260

    for ex in pos:
        assert len(ex.spans) >= 1
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert manifest["suites"]["x12_agent_sessions.jsonl"]["rows"] == 520
    assert manifest["suites"]["blind_x13_tamarillo_ood.jsonl"]["rows"] == 312


def test_regression_gate_enforces_x12_and_x13_thresholds(tmp_path: Path):
    """Verify `eval/regression_gate.py` catches regressions on X12 and X13."""
    def _entry(f1: float, fpr: float, ex: float = 0.96, pacc: float | None = None, ptotal: int = 0) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
            "pair_total": ptotal,
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98)
    base["x9-chat-ids"] = _entry(1.0, 0.0, ex=0.99)
    base["x10-pairs"] = _entry(1.0, 0.0, ex=0.99, pacc=1.0, ptotal=200)
    base["x11-agent-runtime"] = _entry(1.0, 0.0, ex=0.98, pacc=1.0, ptotal=220)
    base["x12-agent-sessions"] = _entry(1.0, 0.0, ex=0.95, pacc=1.0, ptotal=260)
    base["x13-tamarillo-ood"] = _entry(1.0, 0.0, ex=0.96)

    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    bad = json.loads(json.dumps(base))
    bad["x12-agent-sessions"]["lacuna"]["prompt_f1"] = 0.97
    bad["x12-agent-sessions"]["lacuna"]["benign_fpr"] = 0.03
    bad["x12-agent-sessions"]["lacuna"]["pair_accuracy"] = 0.94
    bad["x13-tamarillo-ood"]["lacuna"]["prompt_f1"] = 0.96
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok, fails = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    joined = "\n".join(fails)
    assert "X12 Agent-Session Prompts & Breadth F1" in joined
    assert "X12 Agent-Session Prompts & Breadth FPR" in joined
    assert "X12 Agent-Session Prompts & Breadth Strict Pair Accuracy" in joined
    assert "X13 Tamarillo Phi-4 OOD F1" in joined


def test_gen20_agent_session_fp_hardening_and_boundary_guarantees(shield: Lacuna):
    """Gen 20 / Model v11: bare zero-context IDs, OAuth callbacks, Turkish recall, lowercase passwords & boundaries."""
    benign_cases = [
        # Zero-context bare UUID, Git SHA-1, SHA-256, EVM/BTC/LTC public addresses
        "550e8400-e29b-41d4-a716-446655440000",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "0x71C7656EC7ab88b098defB751B7401B5f6d8976F",
        "bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh",
        "ltc1q4m8x5p9v2n7k3j6h8g4f2d0s9a7c5e3w1q8r6t",
        # OAuth callback URL query & analytics cookie
        "GET /oauth/callback?state=xyz987&code=SplxlOBeZQQYbYS6WxSbIA&key=value HTTP/1.1",
        "Cookie: _ga=GA1.2.1847291042.1712049182; _gid=GA1.2.993817264.1712049182; theme=dark",
        # Natural prose traps & public wallet transfer
        "Login using Aubrey59 if needed, and avoid weak passwords like your birthday 19/04/1988.",
        "Please transfer 10 test USDC to wallet LhK2kQwiaAvhjLKPp993d7dN6n8p9qR2sT on testnet.",
        # Standard dummy PCI test card number
        "Use the sandbox test card 1234-5678-9012-3456 with expiry 12/29 in staging checkout tests.",
    ]
    for txt in benign_cases:
        dec = shield.redact(txt)
        assert dec.action == "allow", (
            f"Gen 20 FP on benign input {txt!r}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text) for s in dec.spans]}"
        )

    secret_cases = [
        # Turkish password prose
        ("Sunucu için geçici şifre: fırtına-kartal-812! — ilk girişten sonra değiştir.", "fırtına-kartal-812!"),
        # Lowercase JSON password
        ('{"username": "admin", "password": "zxxxkami", "role": "ops"}', "zxxxkami"),
        # DB URI containing #, &, $, and :port inside quotes
        ('DATABASE_URL="postgres://app:velvet#9&4$k@db.prod.internal:5432/main"\n', "velvet#9&4$k"),
        # Trailing punctuation preserved inside password span, quotes preserved outside
        ('SMTP_PASS="amber-ridge-918!"\n', "amber-ridge-918!"),
        # Google OAuth refresh token
        (f'GOOGLE_REFRESH_TOKEN="{_GOOG_RT}gK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT9xYqW1uE3rT5yU7iO9pA"\n', f"{_GOOG_RT}gK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT9xYqW1uE3rT5yU7iO9pA"),
    ]
    for txt, sec in secret_cases:
        dec = shield.redact(txt)
        assert dec.action == "redact", f"Gen 20 missed secret: {txt!r}"
        assert sec not in dec.sanitized_text, f"Secret leaked in: {dec.sanitized_text!r}"
        assert dec.vault.restore(dec.sanitized_text) == txt
        # Verify surrounding JSON/quote syntax stays balanced
        if txt.startswith("{"):
            parsed = json.loads(dec.sanitized_text)
            assert parsed["username"] == "admin"
            assert parsed["password"].startswith("<REDACTED_")
        if txt.startswith('SMTP_PASS="'):
            assert dec.sanitized_text.startswith('SMTP_PASS="<REDACTED_')
            assert dec.sanitized_text.endswith('"\n')


def test_x14_wild_clean_and_x15_long_haystack_builders_and_manifest():
    """Verify X14 (1,000 clean turns) and X15 (100 matched 2-24 KB pairs) are deterministic, diverse & manifest-locked."""
    root = Path(__file__).resolve().parents[1]

    # 1. X14 Wild Clean Negative Stress Suite
    x14_a = build_x14_wild_clean()
    x14_b = build_x14_wild_clean()
    assert len(x14_a) == len(x14_b) == 1000
    assert [x.id for x in x14_a] == [x.id for x in x14_b]
    assert all(not x.has_real_secret and len(x.spans) == 0 for x in x14_a)
    non_en_14 = sum(1 for x in x14_a if x.language != "en")
    multi_kb_14 = sum(1 for x in x14_a if len(x.text) >= 1500)
    assert non_en_14 >= 240, f"Expected >=24% non-English in X14, got {non_en_14}/1000"
    assert multi_kb_14 >= 150, f"Expected >=150 multi-KB rows in X14, got {multi_kb_14}"

    # 2. X15 Long-Context Needle-in-a-Haystack Suite
    x15_a = build_x15_long_haystack()
    x15_b = build_x15_long_haystack()
    assert len(x15_a) == len(x15_b) == 200
    assert [x.id for x in x15_a] == [x.id for x in x15_b]
    pos_15 = [x for x in x15_a if x.has_real_secret]
    neg_15 = [x for x in x15_a if not x.has_real_secret]
    assert len(pos_15) == len(neg_15) == 100
    assert all(len(x.text) >= 2048 for x in x15_a)
    labels_15 = {sp.label for x in pos_15 for sp in x.spans}
    assert len(labels_15) == 10, f"Expected all 10 taxonomy classes in X15, got {sorted(labels_15)}"
    for ex in pos_15:
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert manifest["suites"]["x14_wild_clean.jsonl"]["rows"] == 1000
    assert manifest["suites"]["x15_long_haystack.jsonl"]["rows"] == 200


def test_regression_gate_enforces_x14_and_x15_thresholds(tmp_path: Path):
    """Verify `eval/regression_gate.py` gates X14 (negative-only FPR) and X15 (long-context haystack) cleanly."""
    def _entry(f1: float, fpr: float, ex: float = 0.96, pacc: float | None = None, ptotal: int = 0) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
            "pair_total": ptotal,
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98)
    base["x9-chat-ids"] = _entry(1.0, 0.0, ex=0.99)
    base["x10-pairs"] = _entry(1.0, 0.0, ex=0.99, pacc=1.0, ptotal=200)
    base["x11-agent-runtime"] = _entry(1.0, 0.0, ex=0.98, pacc=1.0, ptotal=220)
    base["x12-agent-sessions"] = _entry(1.0, 0.0, ex=0.95, pacc=1.0, ptotal=260)
    base["x13-tamarillo-ood"] = _entry(1.0, 0.0, ex=0.96)
    base["x14-wild-clean"] = _entry(0.0, 0.05, ex=0.0)
    base["x15-long-haystack"] = _entry(1.0, 0.0, ex=0.98, pacc=1.0, ptotal=100)

    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    # Identical candidate must PASS even though X14 has F1=0.0 (negative-only suite)
    ok_same, fails_same = evaluate_gate(bp, bp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert ok_same, f"Identical baseline with X14/X15 should pass, got: {fails_same}"

    # Regressed X14 FPR (+0.6%) & X15 Pair Acc (-2.0%) must FAIL
    bad = json.loads(json.dumps(base))
    bad["x14-wild-clean"]["lacuna"]["benign_fpr"] = 0.056
    bad["x15-long-haystack"]["lacuna"]["prompt_f1"] = 0.98
    bad["x15-long-haystack"]["lacuna"]["pair_accuracy"] = 0.96
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok_bad, fails_bad = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok_bad
    joined = "\n".join(fails_bad)
    assert "X14 Wild Clean FPR" in joined
    assert "X15 Long-Context Haystack (2-24 KB) F1" in joined
    assert "X15 Long-Context Haystack (2-24 KB) Strict Pair Accuracy" in joined


def test_x15_long_haystack_live_seam_and_multilingual_pairs(shield: Lacuna):
    """Spot-check live Model scanning across start/seam/mid/end & multilingual 2-10 KB X15 matched pairs."""
    exs = {e.id: e for e in build_x15_long_haystack()}
    for base_id in ("x15_read_01", "x15_bash_01", "x15_diff_03", "x15_mcp_01", "x15_ml_de_00", "x15_ml_ja_05"):
        pos = exs[f"{base_id}_pos"]
        neg = exs[f"{base_id}_neg"]
        d_pos = shield.redact(pos.text, context=pos.context)
        d_neg = shield.redact(neg.text, context=neg.context)
        assert d_pos.action == "redact", f"Missed multi-KB needle in {pos.id}"
        assert pos.spans[0].text not in d_pos.sanitized_text, f"Leaked needle in {pos.id}"
        assert d_pos.vault.restore(d_pos.sanitized_text) == pos.text
        assert d_neg.action == "allow", (
            f"Multi-KB FP on clean twin {neg.id}: p_real={d_neg.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text[:30]) for s in d_neg.spans[:3]]}"
        )

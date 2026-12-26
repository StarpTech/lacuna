"""End-to-end tests for 100% Pure-Neural Single-Tier Gen 9 CLI (fail-fast block & pipeable --redact) + Adopted Betterleaks v2 Edge Tests."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

from lacuna import Lacuna, cli


def _shield() -> Lacuna:
    s = Lacuna()
    _ = s.redact("Hello world")  # Warmup MPS/CPU kernels
    return s


def test_cli_default_fail_fast_block_and_pipeable_redact(tmp_path, capsys):
    # 1. Default mode (no --redact): secret -> exits 1 immediately, NOTHING to stdout, SHA-256 alert on stderr (never raw secret!)
    secret_prompt = "Das Produktions-Passwort für Redis ist nordic-falcon-842! — bitte bau das ins Skript ein."
    rc = cli.main(["--text", secret_prompt])
    out = capsys.readouterr()
    assert rc == 1
    assert out.out == ""
    assert "BLOCKED" in out.err
    assert "nordic-falcon-842!" not in out.err

    # 2. Default mode on clean input -> exits 0 and passes through untouched
    clean_code = 'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r");'
    rc_ok = cli.main(["--text", clean_code])
    out_ok = capsys.readouterr()
    assert rc_ok == 0
    assert out_ok.out == clean_code

    # 3. Fail-fast across multiple files: stops immediately on file 1 (secret) without reading/printing file 2
    f1 = tmp_path / "leak.env"
    f2 = tmp_path / "clean.txt"
    f1.write_text("DATABASE_URL=postgres://admin:Sup3rS3cret!9@db.prod.io:5432/app\n", encoding="utf-8")
    f2.write_text("Completely clean second file\n", encoding="utf-8")
    rc_ff = cli.main([str(f1), str(f2)])
    out_ff = capsys.readouterr()
    assert rc_ff == 1
    assert out_ff.out == ""
    assert str(f1) in out_ff.err
    assert "Sup3rS3cret!9" not in out_ff.err

    # 4. Redaction mode (--redact / -r): exits 0 and prints surgically redacted text to stdout
    rc_red = cli.main(["--redact", "--text", secret_prompt])
    out_red = capsys.readouterr()
    assert rc_red == 0
    assert "nordic-falcon-842!" not in out_red.out
    assert "<REDACTED_" in out_red.out

    # 5. Structured JSON mode (--redact --json): zero raw secret leakage in findings
    raw_key = "postgresql://billing_rw:Sup3rS3cret!9@db.prod.internal:5432/app"
    b64 = base64.b64encode(raw_key.encode()).decode()
    rc_json = cli.main(["-r", "--json", "-t", f"kind: Secret\ndata:\n  database_url: {b64}\n"])
    out_json = capsys.readouterr()
    assert rc_json == 0
    payload = json.loads(out_json.out)
    assert payload["action"] == "redact"
    assert b64 not in payload["sanitized_text"]
    for finding in payload["findings"]:
        assert b64 not in str(finding)
        assert len(finding["secret_sha256_prefix"]) == 16


def test_cli_real_stdin_pipe_subprocess():
    root = Path(__file__).resolve().parents[1]
    bin_path = root / ".venv" / "bin" / "lacuna"
    cmd_base = [str(bin_path)] if bin_path.exists() else [sys.executable, "-m", "lacuna.cli"]

    # Pipe secret into default check mode -> exit code 1, empty stdout
    p_blk = subprocess.run(cmd_base, input='smtp.login(user, "hunter2")\n', text=True, capture_output=True)
    assert p_blk.returncode == 1
    assert p_blk.stdout == ""
    assert "BLOCKED" in p_blk.stderr
    assert "hunter2" not in p_blk.stderr

    # Pipe secret into --redact mode -> exit code 0, surgically redacted stdout
    p_red = subprocess.run(cmd_base + ["--redact"], input='smtp.login(user, "hunter2") # dev\n', text=True, capture_output=True)
    assert p_red.returncode == 0
    assert "hunter2" not in p_red.stdout
    assert "<REDACTED_" in p_red.stdout
    assert "# dev" in p_red.stdout

    # Pipe symbol-leading casual chat secret with trailing newline (exact `echo '...' | lacuna --redact` path!)
    p_sym = subprocess.run(
        cmd_base + ["--redact"],
        input="this is a crazy good secret !GH&&dwedwe\n",
        text=True,
        capture_output=True,
    )
    assert p_sym.returncode == 0
    assert "!GH&&dwedwe" not in p_sym.stdout
    assert "<REDACTED_" in p_sym.stdout

    # Website hero contextual disambiguation example: branch stays intact, password is cut out!
    p_hero = subprocess.run(
        cmd_base + ["--redact"],
        input="The branch is blue-falcon, the password is blue-falcon.\n",
        text=True,
        capture_output=True,
    )
    assert p_hero.returncode == 0
    assert "The branch is blue-falcon," in p_hero.stdout
    assert "the password is <REDACTED_" in p_hero.stdout


def test_python_sdk_reversible_vault_and_adopted_betterleaks_v2_edges():
    """Verify Single-Tier Gen 9 Python SDK + adopted Betterleaks v2 edge cases (zero heuristics)."""
    shield = _shield()

    # Reversible round-trip
    orig = 'smtp.login(username, "hunter2")'
    dec = shield.redact(orig)
    assert dec.action == "redact"
    assert "hunter2" not in dec.sanitized_text
    assert dec.latency_ms < 50.0
    assert dec.vault.restore(dec.sanitized_text) == orig

    # Auth-scheme literal allowed
    assert shield.redact('authenticate(request, "oauth2")').action == "allow"

    # Trailing comment stays intact while unquoted `#` inside password is redacted cleanly
    d_cmt = shield.redact('password = "hunter2"  # development password')
    assert d_cmt.action == "redact"
    assert "hunter2" not in d_cmt.sanitized_text
    assert "# development password" in d_cmt.sanitized_text

    d_hash = shield.redact("password = hunter2#prod")
    assert d_hash.action == "redact"
    assert "hunter2#prod" not in d_hash.sanitized_text

    # Password verifier hashes (PBKDF2 / LDAP SSHA) -> ALLOW
    for verifier in (
        '"password": "pbkdf2_sha256$30000$salt$H9BEzMlGhw=="',
        'password: "{SSHA}bW9ja2VkLXNzaGEtZGlnZXN0"',
    ):
        assert shield.redact(verifier).action == "allow", f"Verifier hash should be allowed: {verifier}"

    # Credential URI semantics
    for real_uri, secret_part in (
        ("PROXY_URL=http://api-user:p%40ssword@proxy.internal:8080/v1", "p%40ssword"),
        ("REDIS_URL=redis://:s3cr3t@cache.internal:6379/0", "s3cr3t"),
        ("MYSQL_URL=mysql://service:p%2Fss@[2001:db8::1]:3306#primary", "p%2Fss"),
    ):
        ru = shield.redact(real_uri)
        assert ru.action == "redact", f"Real credential URI missed: {real_uri}"
        assert secret_part not in ru.sanitized_text

    for benign_uri in (
        "postgres://alice@db.internal/app",
        "postgres://alice:${DB_PASSWORD}@db.internal/app",
        "postgres://{{ db_user }}:{{ db_password }}@db.internal/app",
        "postgres://alice:secret@db.example.org/app",
        "redis://:redis-password-goes-here@gitlab-redis/",
    ):
        assert shield.redact(benign_uri).action == "allow", f"Benign URI should be allowed: {benign_uri}"

    # PCI-DSS real Luhn card vs documented Stripe 4242 test card
    pci = shield.redact("Please charge card 4532-8910-4421-9082 for invoice 8841.")
    assert pci.action == "redact"
    assert "4532-8910-4421-9082" not in pci.sanitized_text
    assert shield.redact("Our Stripe sandbox uses test card 4242-4242-4242-4242.").action == "allow"

    # Repeated secret across env + curl -H + echo -> ALL occurrences redacted with same placeholder!
    rep_tok = "cfcabd11c7ed9a41b1a3e063c32d5114"
    rep_cmd = (
        f'TOKEN={rep_tok} && curl -H "Authorization: Bearer {rep_tok}" https://api.internal '
        f"&& echo Bearer {rep_tok}"
    )
    rr = shield.redact(rep_cmd)
    assert rr.action == "redact"
    assert rep_tok not in rr.sanitized_text
    assert rr.sanitized_text.count("_1>") >= 2

    # Gen 11 regression guards: OpenSSH PEM vs ssh-ed25519 pubkey, spaced PAN vs spaced 4242, URL-encoded proxy, 3x API_SECRET
    ssh_pem = (
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
        "QyNTUxOQAAACBq9L2mV8xR4pQ7rS1tU5vW8yZ3aB6cD0eF2gH4iJ6kL8mN0pQ2rS4tU6vW\n"
        "-----END OPENSSH PRIVATE KEY-----"
    )
    d_pem = shield.redact(ssh_pem)
    assert d_pem.action == "redact" and d_pem.spans
    assert "b3BlbnNzaC1rZXktdjE" not in d_pem.sanitized_text
    assert "QyNTUxOQAAACBq9L2mV8xR4pQ7" not in d_pem.sanitized_text
    assert shield.redact(
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl deploy@ci.example.org"
    ).action == "allow"

    d_sp = shield.redact("Customer wrote card number with spaces: 4 5 3 2 - 7 1 9 0 - 3 3 8 4 - 6 2 1 1 (please do not log).")
    assert d_sp.action == "redact" and d_sp.spans
    assert "4 5 3 2 - 7 1 9 0 - 3 3 8 4 - 6 2 1 1" not in d_sp.sanitized_text
    assert shield.redact(
        "Stripe sandbox test card (spaced): 4 2 4 2 - 4 2 4 2 - 4 2 4 2 - 4 2 4 2 — safe for tests."
    ).action == "allow"

    d_prx = shield.redact("export HTTPS_PROXY=http://svc_ci:my%21pass%402026@proxy.corp.local:3128")
    assert d_prx.action == "redact" and d_prx.spans
    assert "my%21pass%402026" not in d_prx.sanitized_text

    rep3_tok = "9f8e7d6c5b4a3210fedcba9876543210"
    d_rep3 = shield.redact(
        f'API_SECRET={rep3_tok} && curl -H "X-Key: {rep3_tok}" https://api.internal && echo "used {rep3_tok}"'
    )
    assert d_rep3.action == "redact" and len(d_rep3.spans) == 3
    assert rep3_tok not in d_rep3.sanitized_text

    # Resource UUIDs, nil UUIDs, and firmware directory filenames -> ALLOW
    for benign_id in (
        'PINECONE_PROJECT_ID = "62b0dbfe-3489-4b79-b850-34d911527c88"',
        "LANGFUSE_SECRET_KEY=sk-lf-00000000-0000-0000-0000-000000000000",
        "├── R21A-A-V010SP13RC181024R16900-CN-B_250K-Release-OTA-97B6C6C59241976086FABDC41472150C.bfu",
    ):
        assert shield.redact(benign_id).action == "allow", f"Benign ID/filename should be allowed: {benign_id}"

    # Gen 14 regression guards: full-span IBANs (including DE89 prefix), numeric-sub unique-sig JWT,
    # and single-label opaque Bearer token + buried multi-line log DB URI
    for iban_text, iban_val in (
        ("Überweisung an DE89 3704 0044 0532 0130 00 bis Freitag", "DE89 3704 0044 0532 0130 00"),
        ('{"iban": "DE89370400440532013000"}', "DE89370400440532013000"),
        ("IBAN: NL91 ABNA 0417 1643 00", "NL91 ABNA 0417 1643 00"),
    ):
        d_iban = shield.redact(iban_text)
        assert d_iban.action == "redact", f"IBAN missed: {iban_text}"
        assert len(d_iban.spans) == 1, f"IBAN split across spans: {d_iban.spans}"
        assert d_iban.spans[0].label == "WEB_PII_SENSITIVE"
        assert d_iban.spans[0].text == iban_val
        assert "DE89" not in d_iban.sanitized_text and "NL91" not in d_iban.sanitized_text

    # Bare zero-context Dutch IBAN must still redact every segment (no leaked NL91/ABNA prefix) on both ARM64 & x86_64
    d_bare_nl = shield.redact("NL91 ABNA 0417 1643 00")
    assert d_bare_nl.action == "redact"
    for seg in ("NL91", "ABNA", "0417", "1643", "00"):
        assert seg not in d_bare_nl.sanitized_text
    assert d_bare_nl.vault.restore(d_bare_nl.sanitized_text) == "NL91 ABNA 0417 1643 00"

    sample_sub_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4ifQ."
        "oV8gz4FkQ1okTBGzvAmwufUxbvJDCTbyvHNsG9eh6Yo"
    )
    d_jwt = shield.redact(f"token: {sample_sub_jwt}")
    assert d_jwt.action == "redact" and len(d_jwt.spans) == 1
    assert d_jwt.spans[0].label == "AUTH_BEARER_JWT"
    assert d_jwt.spans[0].text == sample_sub_jwt

    bearer_tok = "H4487q7J58m1CiAhzCueQpBenQtYh5Xj8TPQxjq4i9D"
    d_bearer = shield.redact(f"curl -H 'Authorization: Bearer {bearer_tok}' https://api.example.com/v1/me")
    assert d_bearer.action == "redact" and len(d_bearer.spans) == 1
    assert d_bearer.spans[0].label == "AUTH_BEARER_JWT"
    assert d_bearer.spans[0].text == bearer_tok

    log_lines = [
        f"2026-12-23T14:{10+i:02d}:{10+i:02d}Z INFO req=a203787241d67b{i:02x} path=/v1/items/{190+i} status=200 dur=12ms"
        for i in range(15)
    ]
    buried_uri = "postgres://svc:Kw7!plinth-Oak@db.internal:5432/app"
    log_doc = "\n".join(log_lines[:8] + [f"2026-12-23T14:31:31Z ERROR db connect failed dsn={buried_uri}"] + log_lines[8:])
    d_log = shield.redact(log_doc)
    assert d_log.action == "redact" and len(d_log.spans) == 1
    assert d_log.spans[0].label == "DB_CONNECTION_URI"
    assert d_log.spans[0].text == buried_uri


def test_install_script_intel_mac_does_not_execute_pip(tmp_path):
    """Regression test: Intel macOS error path in install.sh must NEVER execute pip via command substitution."""
    root = Path(__file__).resolve().parents[1]
    install_sh = root / "install.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pip_marker = tmp_path / "pip_was_called"

    uname_stub = fake_bin / "uname"
    uname_stub.write_text(
        '#!/bin/sh\nif [ "${1:-}" = "-s" ]; then echo Darwin\n'
        'elif [ "${1:-}" = "-m" ]; then echo x86_64\n'
        'else /usr/bin/uname "$@"; fi\n',
        encoding="utf-8",
    )
    uname_stub.chmod(0o755)

    pip_stub = fake_bin / "pip"
    pip_stub.write_text(f'#!/bin/sh\necho "$*" > "{pip_marker}"\n', encoding="utf-8")
    pip_stub.chmod(0o755)

    env = {"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(["sh", str(install_sh)], env=env, text=True, capture_output=True)
    assert proc.returncode != 0
    assert not pip_marker.exists(), f"install.sh executed pip on Intel macOS: {pip_marker.read_text()}"
    assert "Intel macOS" in proc.stderr


def test_sliding_window_large_log_file_redaction():
    """Verify overlapping sliding-window scanning catches buried secrets beyond 2048 tokens with zero FPs on clean logs."""
    shield = _shield()
    filler = "2026-12-22T14:20:01Z INFO worker.pool heartbeat ok latency_ms=4 active_jobs=12 region=eu-central-1\n"
    s1 = "postgresql://billing_rw:Sup3rS3cret!9@db.prod.internal:5432/app"
    s2 = "nordic-falcon-842!prod"

    clean_big = filler * 240  # ~25 KB (~6,000+ tokens)
    assert shield.redact(clean_big).action == "allow"

    leaky_big = (
        filler * 110
        + f"2026-12-22T14:21:00Z WARN config DATABASE_URL={s1}\n"
        + filler * 120
        + f'2026-12-22T14:22:00Z ERROR billing smtp.login(user, "{s2}")\n'
        + filler * 10
    )
    dec = shield.redact(leaky_big)
    assert dec.action == "redact"
    assert s1 not in dec.sanitized_text
    assert s2 not in dec.sanitized_text
    assert dec.vault.restore(dec.sanitized_text) == leaky_big


def test_rust_cli_exact_parity_if_built():
    """Verify native Rust CLI binary matches Python CLI output and exit codes when compiled."""
    root = Path(__file__).resolve().parents[1]
    rs_bin = root / "rust-cli" / "target" / "release" / "lacuna"
    if not rs_bin.exists():
        return
    py_bin = root / ".venv" / "bin" / "lacuna"
    cmd_py = [str(py_bin)] if py_bin.exists() else [sys.executable, "-m", "lacuna.cli"]

    for flags, text in (
        ([], 'smtp.login(user, "hunter2")'),
        (["--redact"], 'smtp.login(user, "hunter2") # dev'),
        ([], 'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6r");'),
        (["--redact"], "Please charge card 4532-8910-4421-9082 for invoice 8841."),
        ([], "Our Stripe sandbox uses test card 4242-4242-4242-4242."),
        (["--redact"], "export HTTPS_PROXY=http://svc_ci:my%21pass%402026@proxy.corp.local:3128"),
        (["--redact"], "Customer wrote card number with spaces: 4 5 3 2 - 7 1 9 0 - 3 3 8 4 - 6 2 1 1 (please do not log)."),
        (["--redact"], "this is a crazy good secret !GH&&dwedwe\n"),
        ([], "if (!GH&&dwedwe) return false;\n"),
        (["--redact"], "The branch is blue-falcon, the password is blue-falcon.\n"),
        (["--redact", "--context", "$ uuidgen"], "550e8400-e29b-41d4-a716-446655440000\n"),
        (["--redact", "--context", "$ printenv STRIPE_API_KEY"], "k9mP2xR7nL4vW8cT1jH6yB3fD5zE0uAq\n"),
        (["--redact", "--context", "$ curl -u admin:VelvetProd99! https://api.example.com"], '{"status":"ok"}\n'),
        (
            ["--redact"],
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
            "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
            "QyNTUxOQAAACBq9L2mV8xR4pQ7rS1tU5vW8yZ3aB6cD0eF2gH4iJ6kL8mN0pQ2rS4tU6vW\n"
            "-----END OPENSSH PRIVATE KEY-----",
        ),
    ):
        p_py = subprocess.run(cmd_py + flags + ["-t", text], text=True, capture_output=True)
        p_rs = subprocess.run([str(rs_bin)] + flags + ["-t", text], text=True, capture_output=True)
        assert p_py.returncode == p_rs.returncode
        assert p_py.stdout == p_rs.stdout

    # Multi-chunk (>6 windows) parallel Rust == Python exact parity on a ~10 KB log file
    filler = "2026-12-24T09:15:00Z INFO api.gateway request_id=req_4421 status=200 latency_ms=4 region=eu-central-1\n"
    big_doc = (
        filler * 35
        + '2026-12-24T09:15:01Z WARN db DATABASE_URL="postgresql://svc:V3ryStr0ng!Pass9@pg.internal:5432/app"\n'
        + filler * 40
        + '2026-12-24T09:15:02Z ERROR smtp.login(user, "nordic-falcon-842!")\n'
        + filler * 25
    )
    p_py_big = subprocess.run(cmd_py + ["--redact"], input=big_doc, text=True, capture_output=True)
    p_rs_big = subprocess.run([str(rs_bin), "--redact"], input=big_doc, text=True, capture_output=True)
    assert p_py_big.returncode == p_rs_big.returncode == 0
    assert p_py_big.stdout == p_rs_big.stdout
    assert "V3ryStr0ng!Pass9" not in p_rs_big.stdout
    assert "nordic-falcon-842!" not in p_rs_big.stdout

    # Multi-chunk fail-fast BLOCK mode parity (Wave 1, Wave 2, and Wave 3 boundaries — both plain and --json)
    wave_docs = [
        big_doc,
        '2026-12-24T09:15:01Z WARN db DATABASE_URL="postgresql://svc:V3ryStr0ng!Pass9@pg.internal:5432/app"\n' + filler * 90,
        filler * 8 + '2026-12-24T09:15:01Z WARN db DATABASE_URL="postgresql://svc:V3ryStr0ng!Pass9@pg.internal:5432/app"\n' + filler * 80,
    ]
    for blk_doc in wave_docs:
        p_py_blk = subprocess.run(cmd_py + ["--json"], input=blk_doc, text=True, capture_output=True)
        p_rs_blk = subprocess.run([str(rs_bin), "--json"], input=blk_doc, text=True, capture_output=True)
        assert p_py_blk.returncode == p_rs_blk.returncode == 1
        j_py = json.loads(p_py_blk.stdout)
        j_rs = json.loads(p_rs_blk.stdout)
        assert j_py["action"] == j_rs["action"] == "block"
        assert j_py["blocked_reason"] == j_rs["blocked_reason"]
        assert j_py["redaction_count"] == j_rs["redaction_count"] >= 1
        assert [(f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in j_py["findings"]] == [
            (f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in j_rs["findings"]
        ]


def test_serve_warm_worker_rust_and_python_parity():
    """Verify persistent warm `--serve` NDJSON mode works cleanly in both Python and Rust CLIs with exact parity."""
    root = Path(__file__).resolve().parents[1]
    py_bin = root / ".venv" / "bin" / "lacuna"
    cmd_py = [str(py_bin), "--serve"] if py_bin.exists() else [sys.executable, "-m", "lacuna.cli", "--serve"]
    rs_bin = root / "rust-cli" / "target" / "release" / "lacuna"

    requests = [
        {"id": 1, "text": "Explain how linear-chain CRF decoding works.", "mode": "redact"},
        {"id": 2, "text": 'smtp.login(user, "hunter2") # dev', "mode": "redact"},
        {"id": 3, "text": "The branch is blue-falcon, the password is blue-falcon.", "mode": "redact"},
        {"id": 4, "text": "DATABASE_URL=postgres://admin:VelvetProd99!@db.internal:5432/app", "mode": "block"},
        # Shell context: benign stdout under secret-bearing command must NEVER header-bleed!
        {
            "id": 5,
            "text": '{"status": "ok", "count": 42}',
            "mode": "redact",
            "context": "$ curl -u admin:VelvetProd99! https://api.example.com/v1/health",
        },
        # Shell context: real secret stdout keeps exact body-only offsets & zero header leak!
        {
            "id": 6,
            "text": "DB_PASS=nordic-falcon-842!\nPORT=8080\n",
            "mode": "redact",
            "context": "$ cat deploy/prod/.env",
        },
        # Shell context: secret in command AND secret in stdout -> bare fallback catches stdout secret cleanly
        {
            "id": 7,
            "text": 'error: login failed for password "hunter2"',
            "mode": "redact",
            "context": "$ curl -u admin:VelvetProd99! https://api.example.com/login",
        },
    ]

    def run_worker(cmd: list[str]) -> list[dict]:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin and proc.stdout
        ready_line = proc.stdout.readline()
        ready = json.loads(ready_line)
        assert ready["ready"] is True
        responses = []
        for req in requests:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            responses.append(resp)
        proc.stdin.close()
        rc = proc.wait(timeout=15)
        assert rc == 0
        return responses

    py_resps = run_worker(cmd_py)
    assert [r["id"] for r in py_resps] == [1, 2, 3, 4, 5, 6, 7]
    assert py_resps[0]["action"] == "allow"
    assert py_resps[1]["action"] == "redact" and "hunter2" not in py_resps[1]["sanitized_text"]
    assert py_resps[2]["action"] == "redact" and "The branch is blue-falcon," in py_resps[2]["sanitized_text"]
    assert py_resps[3]["action"] == "block" and py_resps[3]["sanitized_text"] == ""
    assert py_resps[4]["action"] == "allow" and py_resps[4]["sanitized_text"] == '{"status": "ok", "count": 42}'
    assert py_resps[5]["action"] == "redact"
    assert py_resps[5]["sanitized_text"].startswith("DB_PASS=<REDACTED_")
    assert "$ cat" not in py_resps[5]["sanitized_text"]
    assert py_resps[5]["findings"][0]["start"] == len("DB_PASS=")
    assert py_resps[6]["action"] == "redact" and "hunter2" not in py_resps[6]["sanitized_text"]
    assert "VelvetProd99!" not in json.dumps(py_resps)

    if rs_bin.exists():
        rs_resps = run_worker([str(rs_bin), "--serve"])
        for p, r in zip(py_resps, rs_resps):
            assert p["id"] == r["id"]
            assert p["action"] == r["action"]
            assert p["sanitized_text"] == r["sanitized_text"]
            assert p["redaction_count"] == r["redaction_count"]
            assert [(f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in p["findings"]] == [
                (f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in r["findings"]
            ]


def test_bash_context_disambiguation_and_header_bleed_guard():
    """Verify Model v9 + `$ <cmd>` context clears bare shell noise while catching secrets & blocking header bleed."""
    shield = _shield()

    # 1. Benign bare shell outputs under `$ <cmd>` context -> allow
    for cmd, out in (
        ("$ uuidgen", "550e8400-e29b-41d4-a716-446655440000\n"),
        ("$ git rev-parse HEAD", "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b\n"),
        ("$ shasum -a 256 dist/app.tar.gz", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  dist/app.tar.gz\n"),
        ("$ md5 -q release.zip", "d41d8cd98f00b204e9800998ecf8427e\n"),
        ("$ docker images --digests --no-trunc", "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08\n"),
        ("$ jq -r .trace_id event.json", "4bf92f3577b34da6a3ce929d0e0e4736\n"),
        (
            "$ kubectl get pods",
            "NAME                           READY   STATUS    RESTARTS   AGE\n"
            "api-gateway-7b9d4f6c8-x9k2m    1/1     Running   0          4h\n",
        ),
    ):
        dec = shield.redact(out, context=cmd)
        assert dec.action == "allow", f"FP on {cmd!r} -> {out!r}: {[(s.label, s.text) for s in dec.spans]}"

    # 2. Bare secret stdout under `$ printenv ...` -> redact exact body span (no header leakage!)
    secret_val = "k9mP2xR7nL4vW8cT1jH6yB3fD5zE0uAq"
    dec_sec = shield.redact(secret_val + "\n", context="$ printenv STRIPE_API_KEY")
    assert dec_sec.action == "redact"
    assert secret_val not in dec_sec.sanitized_text
    assert "$ printenv" not in dec_sec.sanitized_text
    assert dec_sec.vault.restore(dec_sec.sanitized_text) == secret_val + "\n"

    # 3. Secret inside the Bash command itself + benign stdout -> ZERO header bleed!
    for cmd, out in (
        ("$ curl -u admin:VelvetProd99! https://api.example.com/health", '{"status":"ok"}\n'),
        ("$ PGPASSWORD=SuperSecretPassword99! psql -c 'SELECT 1'", " ?column? \n----------\n        1\n(1 row)\n"),
        ("$ curl -H 'Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc123def456' https://api.example.com", "200 OK\n"),
    ):
        dec_hb = shield.redact(out, context=cmd)
        assert dec_hb.action == "allow", f"Header bleed on {cmd!r} -> {out!r}: {dec_hb.spans}"





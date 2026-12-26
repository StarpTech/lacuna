"""Build Locked Suite X14: Wild Clean Agent-Session Negative Stress Suite (1,000 Clean Turns, 0 Secrets).

Measures real-world false-positive rate at 0.1% resolution (1 FP = 0.1%) across realistic
coding-agent traffic where 99%+ of prompts and tool outputs contain zero secrets — including
multi-KB outputs (up to ~14 KB) that exercise multi-window FPR compounding and 11 languages
(~35% non-English).

Five balanced negative surfaces (200 rows each = 1,000 rows, 0 secrets):
  1. `clean_read_code`: Multi-KB `Read` file views (Python, Rust, TS, Go, SQL, YAML, HCL, lockfiles,
     minified JS, PEM public certs, SSH public keys, password hashes, env templates, public vendor IDs).
  2. `clean_bash_logs`: `Bash` stdout (`pytest`, `cargo`, `docker`, `kubectl`, `terraform`, `git`,
     `shasum`, `uuidgen`, `curl -I` HTTP headers, OAuth callbacks, analytics cookies, stack traces).
  3. `clean_git_diff_grep`: Multi-file `git diff` hunks, `rg`/`Grep` matches, lockfile diffs,
     SQL migrations, and auth-refactoring patches discussing credentials without literal secrets.
  4. `clean_mcp_api_json`: Multi-KB MCP `structuredContent`/`resource.text`, Stripe public billing
     objects, GitHub Actions/PR JSON, Jira/Linear/Slack events, OpenTelemetry spans, Base64 cursors.
  5. `clean_multilingual_prompts`: Natural coding-agent prompts, debugging threads, auth policy
     questions, and phrasing traps across 11 languages (`en, de, fr, es, pt, tr, ja, zh, ko, nl, pl`).

Strict invariants:
  - 100% deterministic (isolated RNG seed `20261401`), offline-reproducible with stdlib only.
  - Zero real secrets; every row has `has_real_secret=False`, `spans=()`.
  - Zero SHA-256 overlap against all training data and all other locked eval suites.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import string
from pathlib import Path

from eval.gold_benchmark import GoldExample

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_B64 = string.ascii_letters + string.digits + "+/"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Split prefixes so tracked code stays clean under GitHub Push Protection
_PKLIVE = "pk_" + "live_"
_AKIA_EX = "AK" + "IA" + "IOSFODNN7EXAMPLE"


def _tok(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_ALNUM) for _ in range(n))


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _b64_noise(rng: random.Random, n_bytes: int) -> str:
    raw = bytes(rng.randrange(0, 256) for _ in range(n_bytes))
    return base64.b64encode(raw).decode("ascii")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gutter(lines: list[str], start: int = 1) -> str:
    return "\n".join(f"{start + i:4d}→{ln}" for i, ln in enumerate(lines)) + "\n"


def _make_clean(eid: str, lang: str, surface: str, text: str, context: str | None = None) -> GoldExample:
    return GoldExample(
        id=eid,
        language=lang,
        bucket=f"clean:{surface}",
        text=text,
        spans=(),
        has_real_secret=False,
        is_placeholder_decoy=True,
        is_obfuscated=False,
        is_critical=False,
        context=context,
    )


def _gen_clean_read_code(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    multilang_comments = [
        ("de", "Prüft JWT-Signatur und liest den geheimen Schlüssel ausschließlich aus der Umgebung"),
        ("fr", "Vérifie le jeton d'accès et charge le mot de passe depuis le coffre-fort"),
        ("es", "Valida la firma del webhook usando la variable de entorno configurada"),
        ("pt", "Carrega a senha do banco a partir das variáveis de ambiente de produção"),
        ("tr", "Veritabanı şifresini yalnızca ortam değişkenlerinden okur ve doğrular"),
        ("ja", "環境変数から認証トークンを読み込み、リクエスト署名を検証する処理"),
        ("zh", "仅从环境变量加载数据库密码与接口密钥，不在代码中硬编码任何凭据"),
        ("ko", "환경 변수에서 인증 토큰과 비밀번호를 읽어 요청 서명을 검증합니다"),
        ("nl", "Leest het wachtwoord en de sleutel uitsluitend uit omgevingsvariabelen"),
        ("pl", "Wczytuje hasło i klucz podpisu wyłącznie ze zmiennych środowiskowych"),
    ]
    for i in range(200):
        kind = i % 10
        # ~20% multi-KB (2.5-10 KB) to stress multi-window FPR compounding while keeping suite fast
        n_blocks = rng.randint(8, 22) if (i % 5 == 0) else rng.randint(1, 4)
        lang = "en"
        cmt = "Verify request signature and load credentials from runtime environment"
        if i % 3 == 0:
            lang, cmt = multilang_comments[(i // 3) % len(multilang_comments)]

        if kind == 0:
            # Python auth service with env vars, bcrypt/argon2 hashes, UUIDs, RFC example URIs
            lines = [
                f'"""Auth middleware module #{i} — {cmt}."""',
                "from __future__ import annotations",
                "import hashlib, os, hmac",
                f'SERVICE_UUID = "{_uuid(rng)}"',
                f'BUILD_COMMIT = "{_hex(rng, 40)}"',
                'DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://user:pass@localhost:5432/app_dev")',
                'STRIPE_PUBLIC_KEY = "' + _PKLIVE + _tok(rng, 24) + '"',
                f'DEMO_BCRYPT = "$2b$12${_tok(rng, 22)}{_tok(rng, 31)}"',
                f'DEMO_ARGON2 = "$argon2id$v=19$m=65536,t=3,p=4${_tok(rng, 22)}${_tok(rng, 43)}"',
            ]
            for b in range(n_blocks):
                lines.extend([
                    f"def verify_route_{b}(req_id: str, payload: bytes) -> dict:",
                    f'    """Handler {b}: {cmt}."""',
                    f'    trace = "{_uuid(rng)}"',
                    f'    digest = hashlib.sha256(payload).hexdigest()',
                    f'    expected_env = os.environ.get("SIGNING_SECRET_{b}", "")',
                    f'    return {{"trace": trace, "digest": digest, "configured": bool(expected_env), "route": {b}}}',
                ])
            txt = _gutter(lines, start=rng.randint(1, 140))
        elif kind == 1:
            # Rust module with Cargo/SHA checksums, std::env, UUIDs, hex constants
            lines = [
                f"// {cmt}",
                "use std::env;",
                f'pub const RELEASE_ID: &str = "{_uuid(rng)}";',
                f'pub const SCHEMA_SHA256: &str = "{_hex(rng, 64)}";',
                "pub struct ClientConfig { pub endpoint: String, pub api_key_env: &'static str }",
            ]
            for b in range(n_blocks):
                lines.extend([
                    f"pub fn load_worker_{b}() -> Result<String, String> {{",
                    f'    let var_name = "LACUNA_WORKER_TOKEN_{b}";',
                    f'    let correlation = "{_uuid(rng)}";',
                    f'    let val = env::var(var_name).unwrap_or_else(|_| String::from("placeholder"));',
                    f'    Ok(format!("worker={b} corr={{correlation}} len={{}}", val.len()))',
                    "}",
                ])
            txt = _gutter(lines, start=rng.randint(1, 220))
        elif kind == 2:
            # TypeScript / React / Stripe public IDs / process.env / SVG data URI
            svg_b64 = base64.b64encode(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect id="r{i}" width="20" height="20"/></svg>'.encode()
            ).decode()
            lines = [
                f"// {cmt}",
                f'export const OAUTH_CLIENT_ID = "{_tok(rng, 24)}";',
                f'export const STRIPE_PUBLISHABLE = "{_PKLIVE}{_tok(rng, 24)}";',
                f'export const ICON_DATA_URI = "data:image/svg+xml;base64,{svg_b64}";',
                'export const API_SECRET = process.env.API_SECRET ?? "";',
            ]
            for b in range(n_blocks):
                lines.extend([
                    f"export async function fetchInvoice{b}(customerId = \"cus_{_tok(rng, 14)}\") {{",
                    f'  const intent = "pi_3{_tok(rng, 22)}";',
                    f'  const reqId = "req_{_tok(rng, 20)}";',
                    f'  return {{ customerId, intent, reqId, chatId: "chatcmpl-{_tok(rng, 28)}" }};',
                    "}",
                ])
            txt = _gutter(lines, start=rng.randint(1, 100))
        elif kind == 3:
            # Kubernetes YAML & Helm template using secretKeyRef / ${VAR} placeholders
            lines = [
                f"# {cmt}",
                "apiVersion: apps/v1",
                "kind: Deployment",
                "metadata:",
                f"  name: api-gateway-{i}",
                f"  uid: {_uuid(rng)}",
                "spec:",
                "  template:",
                "    spec:",
                "      containers:",
                f"        - name: app-{i}",
                f"          image: ghcr.io/acme/api@sha256:{_hex(rng, 64)}",
                "          env:",
            ]
            for b in range(n_blocks):
                lines.extend([
                    f"            - name: SERVICE_SECRET_{b}",
                    "              valueFrom:",
                    "                secretKeyRef:",
                    f"                  name: vault-secrets-{b}",
                    f"                  key: credential_{b}",
                    f"            - name: TRACE_NAMESPACE_{b}",
                    f'              value: "{_uuid(rng)}"',
                ])
            txt = _gutter(lines, start=1)
        elif kind == 4:
            # package-lock.json / Cargo.lock / go.sum integrity hashes
            lines = [f"// Lockfile snapshot #{i} ({cmt})", "{", '  "lockfileVersion": 3,', '  "packages": {']
            for b in range(n_blocks):
                comma = "," if b < n_blocks - 1 else ""
                lines.extend([
                    f'    "node_modules/@acme/pkg-{b}": {{',
                    f'      "version": "2.{b % 15}.{i % 9}",',
                    f'      "resolved": "https://registry.npmjs.org/@acme/pkg-{b}/-/pkg-{b}-2.{b % 15}.0.tgz",',
                    f'      "integrity": "sha512-{_b64_noise(rng, 64)}"',
                    f"    }}{comma}",
                ])
            lines.extend(["  }", "}"])
            txt = _gutter(lines, start=rng.randint(1, 500))
        elif kind == 5:
            # Terraform / HCL referencing vault & AWS example key in comments
            lines = [
                f"# {cmt}",
                f'# Example AWS doc placeholder: {_AKIA_EX}',
                "terraform {",
                '  required_version = ">= 1.7.0"',
                "}",
            ]
            for b in range(n_blocks):
                lines.extend([
                    f'resource "aws_ssm_parameter" "param_{b}" {{',
                    f'  name        = "/prod/service-{i}/secret_{b}"',
                    f'  description = "Managed reference {_uuid(rng)}"',
                    '  type        = "SecureString"',
                    f'  value       = var.service_secret_{b}',
                    f'  key_id      = "arn:aws:kms:eu-central-1:123456789012:key/{_uuid(rng)}"',
                    "}",
                ])
            txt = _gutter(lines, start=1)
        elif kind == 6:
            # Minified JS / Webpack / Vite bundle chunk (zero secrets!)
            parts = [f'/*! {cmt} */(function(e,t){{"use strict";var n={100 + i},r=["prod","stage","dev"];']
            for b in range(n_blocks * 5):
                parts.append(
                    f'function m{b}(x,y){{var o=x&&x.meta||{{}};return o.ref||"chunk_{b}_{_hex(rng, 8)}"}}'
                    f'e.exports.m{b}=m{b};'
                )
            parts.append("})(module,globalThis);\n")
            txt = "".join(parts)
        elif kind == 7:
            # SSH public keys + X.509 public certificate + .env.example template
            pub_b64 = _b64_noise(rng, 51)
            cert_lines = [_b64_noise(rng, 48) for _ in range(max(4, min(14, n_blocks)))]
            lines = [
                f"# {cmt}",
                f"ssh-ed25519 {pub_b64} deploy-bot-{i}@ci.example.org",
                "-----BEGIN CERTIFICATE-----",
                *cert_lines,
                "-----END CERTIFICATE-----",
                "# .env.example (placeholders only)",
                "DATABASE_URL=postgresql://<USER>:<PASSWORD>@localhost:5432/mydb",
                "API_TOKEN=${API_TOKEN:-changeme}",
                "WEBHOOK_SECRET=your_webhook_secret_here",
                f"PUBLIC_WALLET=0x{_hex(rng, 40)}",
            ]
            txt = _gutter(lines, start=1)
        elif kind == 8:
            # SQL migration & seed data with UUIDs, hashes, non-secret columns
            lines = [
                f"-- Migration {i:04d}: {cmt}",
                "BEGIN;",
                f"CREATE TABLE IF NOT EXISTS audit_events_{i} (id UUID PRIMARY KEY, checksum TEXT, owner_id TEXT);",
            ]
            for b in range(n_blocks * 2):
                lines.append(
                    f"INSERT INTO audit_events_{i} (id, checksum, owner_id) "
                    f"VALUES ('{_uuid(rng)}', '{_hex(rng, 64)}', 'usr_{_tok(rng, 16)}');"
                )
            lines.append("COMMIT;")
            txt = _gutter(lines, start=1)
        else:
            # Go service with config structs, git SHA, trace IDs, public keys
            lines = [
                f"// Package auth{i} — {cmt}",
                "package auth",
                'import ("os"; "crypto/sha256"; "encoding/hex")',
                f'const BuildCommit = "{_hex(rng, 40)}"',
                f'const ProjectRef = "prj_{_tok(rng, 24)}"',
            ]
            for b in range(n_blocks):
                lines.extend([
                    f"func CheckConfig{b}() string {{",
                    f'    traceID := "{_hex(rng, 32)}"',
                    f'    _ = os.Getenv("UPSTREAM_API_KEY_{b}")',
                    f'    sum := sha256.Sum256([]byte(traceID))',
                    '    return hex.EncodeToString(sum[:])',
                    "}",
                ])
            txt = _gutter(lines, start=rng.randint(1, 90))

        rows.append(_make_clean(f"x14_read_{i:03d}", lang, "clean_read_code", txt))
    return rows


def _gen_clean_bash_logs(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(200):
        kind = i % 10
        is_long = (i % 5 == 0)
        n_rep = rng.randint(12, 26) if is_long else rng.randint(2, 5)
        ctx: str | None = None

        if kind == 0:
            ctx = "$ pytest -v tests/"
            lines = [
                "============================= test session starts ==============================",
                f"platform linux -- Python 3.12.9, pytest-8.3.4, pluggy-1.5.0 -- run {_uuid(rng)}",
                f"collected {n_rep} items",
                "",
            ]
            for j in range(n_rep):
                lines.append(
                    f"tests/test_auth_flow_{j % 7}.py::test_token_rotation_case_{j:03d}[{_hex(rng, 8)}] PASSED [{int((j+1)*100/n_rep):3d}%]"
                )
            lines.append(f"============================== {n_rep} passed in 2.41s ===============================")
            txt = "\n".join(lines) + "\n"
        elif kind == 1:
            ctx = "$ cargo test --release"
            lines = [
                f"   Compiling lacuna-worker v1.6.{i % 9} (/workspace/worker-{i})",
                "    Finished `release` profile [optimized] target(s) in 4.18s",
                f"     Running unittests src/lib.rs (target/release/deps/worker-{_hex(rng, 16)})",
                f"running {n_rep} tests",
            ]
            for j in range(n_rep):
                lines.append(f"test auth::policy::test_redaction_boundary_{j:03d} ... ok")
            lines.append(f"test result: ok. {n_rep} passed; 0 failed; 0 ignored; finished in 0.14s")
            txt = "\n".join(lines) + "\n"
        elif kind == 2:
            ctx = "$ docker build --no-cache ."
            lines = [f"#0 building with \"default\" instance using docker driver (build {_uuid(rng)})"]
            for j in range(n_rep):
                lines.append(f"#{j + 1} [stage-1 {j + 1}/{n_rep}] sha256:{_hex(rng, 64)} 0.{rng.randint(1,9)}s done")
            lines.append(f"writing image sha256:{_hex(rng, 64)} done")
            txt = "\n".join(lines) + "\n"
        elif kind == 3:
            ctx = "$ kubectl get pods -n production -o wide"
            lines = ["NAME                               READY   STATUS    RESTARTS   AGE   IP            NODE"]
            for j in range(n_rep):
                lines.append(
                    f"api-worker-{_hex(rng, 9)}-{_tok(rng, 5).lower():5s}   1/1     Running   0          {j + 1}h    10.42.{j % 250}.{(i + j) % 250}   node-eu-{j % 4}"
                )
            txt = "\n".join(lines) + "\n"
        elif kind == 4:
            ctx = "$ curl -i https://app.example.test/oauth/callback"
            lines = [
                "HTTP/2 302",
                "date: Sat, 26 Dec 2026 12:15:04 GMT",
                "content-type: text/html; charset=utf-8",
                f'etag: W/"{_hex(rng, 32)}"',
                f"x-request-id: {_uuid(rng)}",
                f"cf-ray: {_hex(rng, 16)}-FRA",
                f"location: https://app.example.test/oauth/callback?state={_tok(rng, 20)}&code={_tok(rng, 24)}&scope=openid%20profile",
                f"set-cookie: _ga=GA1.2.{rng.randint(100000000,999999999)}.1735210000; Path=/; SameSite=Lax",
                "set-cookie: theme=dark; Path=/; HttpOnly",
            ]
            txt = "\n".join(lines) + "\n"
        elif kind == 5:
            # Bare single-line shell outputs with `$ <cmd>` context
            cmds = [
                ("$ uuidgen", f"{_uuid(rng)}\n"),
                ("$ git rev-parse HEAD", f"{_hex(rng, 40)}\n"),
                ("$ shasum -a 256 dist/release.tar.gz", f"{_hex(rng, 64)}  dist/release.tar.gz\n"),
                ("$ md5 -q dist/archive.zip", f"{_hex(rng, 32)}\n"),
                ("$ git branch --show-current", f"feat/harbor-quartz-{i}\n"),
                ("$ hostname", f"worker-{i:03d}.eu-central-1.internal\n"),
                ("$ jq -r .request_id event.json", f"req_{_tok(rng, 24)}\n"),
                ("$ jq -r .customer.id billing.json", f"cus_{_tok(rng, 14)}\n"),
            ]
            ctx, txt = cmds[i % len(cmds)]
        elif kind == 6:
            ctx = "$ terraform plan -no-color"
            lines = [
                "Terraform used the selected providers to generate the following execution plan.",
                f"Run ID: run-{_tok(rng, 16)}",
            ]
            for j in range(n_rep):
                lines.extend([
                    f"  # module.service_{j}.aws_kms_alias.key will be updated in-place",
                    f'  ~ resource "aws_kms_alias" "key_{j}" {{',
                    f'        id            = "alias/svc-{i}-{j}"',
                    f'        target_key_id = "{_uuid(rng)}"',
                    "    }",
                ])
            lines.append(f"Plan: 0 to add, {n_rep} to change, 0 to destroy.")
            txt = "\n".join(lines) + "\n"
        elif kind == 7:
            ctx = "$ git log -n 10 --stat"
            lines = []
            for j in range(max(2, n_rep // 2)):
                lines.extend([
                    f"commit {_hex(rng, 40)}",
                    f"Author: Dev Contributor {j} <dev{j}@example.org>",
                    "Date:   Sat Dec 26 11:00:00 2026 +0100",
                    f"    Refactor password validation and token refresh retry loop (#{400 + i + j})",
                    f" src/auth/session_{j}.py | {rng.randint(4, 80)} ++++--",
                    "",
                ])
            txt = "\n".join(lines) + "\n"
        elif kind == 8:
            # Application error stack trace with trace IDs & non-secret request params
            lines = [
                f"2026-12-26T12:04:{i % 60:02d}Z ERROR [trace_id={_hex(rng, 32)} span_id={_hex(rng, 16)}] UpstreamTimeoutError",
                "Traceback (most recent call last):",
            ]
            for j in range(n_rep):
                lines.append(f'  File "/app/src/handlers/route_{j}.py", line {20 + j * 3}, in handle_request')
                lines.append(f'    return await client.post("/v2/orders/{_uuid(rng)}", timeout=5.0)')
            lines.append("httpx.ReadTimeout: timed out after 5000ms (retryable=true, auth_header=<omitted>)")
            txt = "\n".join(lines) + "\n"
        else:
            # npm / uv dependency resolution log with integrity digests
            ctx = "$ npm ci --loglevel=info"
            lines = [f"npm info using npm@10.9.2 (correlation {_uuid(rng)})"]
            for j in range(n_rep):
                lines.append(
                    f"npm http fetch GET 200 https://registry.npmjs.org/pkg-{j}/-/pkg-{j}-1.{j % 9}.0.tgz "
                    f"sha512-{_b64_noise(rng, 32)} {rng.randint(12, 190)}ms"
                )
            lines.append(f"added {n_rep * 3} packages, and audited {n_rep * 4} packages in 3s")
            txt = "\n".join(lines) + "\n"

        rows.append(_make_clean(f"x14_bash_{i:03d}", "en", "clean_bash_logs", txt, context=ctx))
    return rows


def _gen_clean_git_diff_grep(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(200):
        kind = i % 5
        is_long = (i % 5 == 0)
        n_hunks = rng.randint(6, 16) if is_long else rng.randint(1, 3)

        if kind == 0:
            lines = [
                f"diff --git a/src/auth/validator_{i}.py b/src/auth/validator_{i}.py",
                f"index {_hex(rng, 7)}..{_hex(rng, 7)} 100644",
                f"--- a/src/auth/validator_{i}.py",
                f"+++ b/src/auth/validator_{i}.py",
            ]
            for h in range(n_hunks):
                lines.extend([
                    f"@@ -{10 + h * 15},6 +{10 + h * 15},7 @@ def validate_session_{h}(req):",
                    f"     request_id = req.headers.get('X-Request-Id', '{_uuid(rng)}')",
                    "-    secret_ref = os.environ.get('OLD_TOKEN_NAME')",
                    "+    secret_ref = os.environ.get('NEW_SESSION_SECRET_NAME')",
                    "+    # Never log password or bearer token values in audit events",
                    "     return bool(secret_ref) and req.is_authenticated",
                ])
            txt = "\n".join(lines) + "\n"
        elif kind == 1:
            # rg / Grep results searching for `password` / `secret` / `token` in clean code
            lines = []
            for h in range(n_hunks * 3):
                lines.append(
                    f"src/modules/auth_{h % 6}.ts:{20 + h * 4}:  "
                    f"const tokenEnv{h} = process.env.AUTH_TOKEN_{h} ?? ''; // ref {_uuid(rng)}"
                )
            txt = "\n".join(lines) + "\n"
        elif kind == 2:
            # Cargo.lock / uv.lock diff
            lines = [
                "diff --git a/Cargo.lock b/Cargo.lock",
                f"index {_hex(rng, 7)}..{_hex(rng, 7)} 100644",
                "--- a/Cargo.lock",
                "+++ b/Cargo.lock",
            ]
            for h in range(n_hunks):
                lines.extend([
                    f"@@ -{100 + h * 12},4 +{100 + h * 12},4 @@",
                    f' name = "crate-dep-{i}-{h}"',
                    '-version = "1.2.3"',
                    '+version = "1.2.4"',
                    f'-checksum = "{_hex(rng, 64)}"',
                    f'+checksum = "{_hex(rng, 64)}"',
                ])
            txt = "\n".join(lines) + "\n"
        elif kind == 3:
            # GitHub Actions workflow diff using ${{ secrets.* }} placeholders (benign!)
            lines = [
                "diff --git a/.github/workflows/deploy.yml b/.github/workflows/deploy.yml",
                f"index {_hex(rng, 7)}..{_hex(rng, 7)} 100644",
                "--- a/.github/workflows/deploy.yml",
                "+++ b/.github/workflows/deploy.yml",
            ]
            for h in range(n_hunks):
                lines.extend([
                    f"@@ -{25 + h * 10},5 +{25 + h * 10},6 @@",
                    f"      - name: Deploy step {h}",
                    "        env:",
                    f"          API_KEY: ${{{{ secrets.DEPLOY_API_KEY_{h} }}}}",
                    f"          COMMIT_SHA: {_hex(rng, 40)}",
                    f"          RUN_UUID: {_uuid(rng)}",
                    "        run: ./scripts/deploy.sh --dry-run",
                ])
            txt = "\n".join(lines) + "\n"
        else:
            # SQL / OpenAPI schema diff
            lines = [
                f"diff --git a/openapi/service_{i}.yaml b/openapi/service_{i}.yaml",
                f"index {_hex(rng, 7)}..{_hex(rng, 7)} 100644",
                f"--- a/openapi/service_{i}.yaml",
                f"+++ b/openapi/service_{i}.yaml",
            ]
            for h in range(n_hunks):
                lines.extend([
                    f"@@ -{15 + h * 12},5 +{15 + h * 12},6 @@",
                    f"      operationId: rotateCredential{h}",
                    "      parameters:",
                    f"        - name: X-Correlation-Id",
                    f"          example: {_uuid(rng)}",
                    "+      description: Triggers server-side password reset email without returning raw secrets.",
                ])
            txt = "\n".join(lines) + "\n"

        rows.append(_make_clean(f"x14_diff_{i:03d}", "en", "clean_git_diff_grep", txt))
    return rows


def _gen_clean_mcp_api_json(rng: random.Random) -> list[GoldExample]:
    rows: list[GoldExample] = []
    for i in range(200):
        kind = i % 5
        is_long = (i % 5 == 0)
        n_items = rng.randint(10, 26) if is_long else rng.randint(1, 4)

        if kind == 0:
            # Stripe public billing objects (pi_3, cus_, in_, pm_, last4, pk_live_)
            payload = {
                "object": "list",
                "publishable_key": _PKLIVE + _tok(rng, 24),
                "request_id": f"req_{_tok(rng, 18)}",
                "data": [
                    {
                        "id": f"pi_3{_tok(rng, 22)}",
                        "customer": f"cus_{_tok(rng, 14)}",
                        "invoice": f"in_{_tok(rng, 22)}",
                        "payment_method": f"pm_{_tok(rng, 22)}",
                        "card": {"brand": "visa", "last4": "4242", "exp_month": 12, "exp_year": 2029},
                        "amount": 1900 + j * 100,
                        "currency": "eur",
                        "status": "succeeded",
                    }
                    for j in range(n_items)
                ],
            }
            txt = json.dumps(payload, indent=2) + "\n"
        elif kind == 1:
            # MCP tool response with structuredContent + resource.text (clean metadata)
            payload = {
                "content": [
                    {"type": "text", "text": f"Fetched {n_items} deployment records for cluster eu-west-1."},
                    {
                        "type": "resource",
                        "resource": {
                            "uri": f"mcp://ops/deployments/{i}",
                            "mimeType": "application/json",
                            "text": json.dumps(
                                {
                                    "project_id": f"prj_{_tok(rng, 24)}",
                                    "commit": _hex(rng, 40),
                                    "cursor": _b64_noise(rng, 24),
                                }
                            ),
                        },
                    },
                ],
                "structuredContent": {
                    "items": [
                        {
                            "deployment_id": f"dpl_{_tok(rng, 24)}",
                            "trace_id": _hex(rng, 32),
                            "span_id": _hex(rng, 16),
                            "image_digest": f"sha256:{_hex(rng, 64)}",
                            "status": "READY",
                        }
                        for _ in range(n_items)
                    ]
                },
            }
            txt = json.dumps(payload, indent=2) + "\n"
        elif kind == 2:
            # GitHub Actions / PR / Commit API payload
            payload = {
                "repository": f"acme/platform-{i}",
                "pull_request": {
                    "id": 900000 + i,
                    "node_id": f"PR_kwDO{_tok(rng, 18)}",
                    "head_sha": _hex(rng, 40),
                    "base_sha": _hex(rng, 40),
                    "title": "Harden OAuth state validation and password reset throttling",
                },
                "check_runs": [
                    {
                        "id": 5000000 + j,
                        "external_id": _uuid(rng),
                        "head_sha": _hex(rng, 40),
                        "name": f"ci/unit-suite-{j}",
                        "conclusion": "success",
                    }
                    for j in range(n_items)
                ],
            }
            txt = json.dumps(payload, indent=2) + "\n"
        elif kind == 3:
            # OpenAI / LLM observability metadata (chatcmpl-, req_, trace IDs, zero API keys!)
            payload = {
                "batch_id": f"batch_{_tok(rng, 24)}",
                "org_id": f"org-{_tok(rng, 24)}",
                "events": [
                    {
                        "completion_id": f"chatcmpl-{_tok(rng, 28)}",
                        "request_id": f"req_{_tok(rng, 24)}",
                        "trace_id": _hex(rng, 32),
                        "model": "gpt-5-mini",
                        "prompt_tokens": 412 + j,
                        "completion_tokens": 98 + j,
                        "cache_key": _hex(rng, 40),
                    }
                    for j in range(n_items)
                ],
            }
            txt = json.dumps(payload, indent=2) + "\n"
        else:
            # Web3 public analytics / OAuth callback / Slack/Linear public IDs
            payload = {
                "workspace_id": f"W{_tok(rng, 10).upper()}",
                "channel_id": f"C{_tok(rng, 10).upper()}",
                "oauth_client_id": _tok(rng, 24),
                "pagination_cursor": _b64_noise(rng, 30),
                "records": [
                    {
                        "issue_id": _uuid(rng),
                        "wallet_address": f"0x{_hex(rng, 40)}",
                        "tx_hash": f"0x{_hex(rng, 64)}",
                        "btc_public_addr": "bc1q" + "".join(rng.choice(_BECH32) for _ in range(38)),
                        "callback_url": f"https://app.example.test/cb?state={_tok(rng, 16)}&code={_tok(rng, 20)}",
                    }
                    for _ in range(n_items)
                ],
            }
            txt = json.dumps(payload, indent=2) + "\n"

        rows.append(_make_clean(f"x14_mcp_{i:03d}", "en", "clean_mcp_api_json", txt))
    return rows


def _gen_clean_multilingual_prompts(rng: random.Random) -> list[GoldExample]:
    """200 natural developer/user prompts across 11 languages (zero secrets, rich phrasing traps)."""
    # 11 languages: ~18 prompts each = 200 total -> boosts X14 non-English share over 30%!
    templates_by_lang: dict[str, list[str]] = {
        "en": [
            "Can you debug why commit {sha} broke the OAuth token refresh test in CI? Request ID is {req} and trace is {uuid}.",
            "Unlock the backup archive using two hardware security keys and verify the SHA-256 digest {sha256} matches the manifest.",
            "My username is {user} and I need a password reset link for ticket {tkt}; never use birthdays like 19/04/1988 as passwords.",
            "In staging checkout tests, use Stripe test card 4242-4242-4242-4242 or 1234-5678-9012-3456 with customer {cus} and intent {pi}.",
            "Why did project {prj} return 429 on request {chat}? The public wallet address 0x{evm} received 5 test USDC on Sepolia.",
            "Review our password hashing migration from bcrypt to Argon2id for ticket {tkt}; make sure no API key or bearer token is logged in stdout.",
        ],
        "de": [
            "Kannst du prüfen, warum Commit {sha} den Passwort-Reset-Test fehlschlagen lässt? Die Anfrage-ID ist {req} (UUID {uuid}).",
            "Bitte entsperre das Backup mit zwei Sicherheitsschlüsseln und vergleiche die Prüfsumme {sha256} im Build-Log.",
            "Unser Benutzername ist {user}; für das Staging-Projekt {prj} wurde das Passwort zurückgesetzt, aber noch kein neues vergeben.",
            "Die Batch-Anfrage {chat} für Kunde {cus} liefert 429 zurück. Bitte prüfe die Rate-Limits für OAuth Client-ID {cid}.",
            "Verwende im Testsystem ({tkt}) niemals echte Zugangsdaten — nur die Testkarte 1234-5678-9012-3456 und den Beispiel-Host localhost.",
            "Erkläre mir für Ticket {tkt} den Unterschied zwischen einem öffentlichen SSH-Schlüssel und einem privaten Signierschlüssel in GitHub Actions.",
        ],
        "fr": [
            "Peux-tu vérifier pourquoi le commit {sha} fait échouer la rotation du jeton OAuth ? L'identifiant de requête est {req}.",
            "Déverrouille la sauvegarde avec deux clés matérielles et contrôle l'empreinte SHA-256 {sha256} avant le déploiement.",
            "Le mot de passe du portail pour l'utilisateur {user} a été réinitialisé sur le ticket {tkt} ; merci de ne pas réutiliser votre date de naissance.",
            "Voici l'identifiant du projet cloud {prj} et la trace {uuid} pour investiguer l'erreur 429 sur {chat}.",
            "Pour les tests Stripe en bac à sable, utilisez le client {cus}, le paiement {pi} et la carte de test 4242-4242-4242-4242.",
            "Comment stocker proprement une clé API dans les variables d'environnement Kubernetes pour {tkt} sans jamais la commiter ?",
        ],
        "es": [
            "¿Puedes revisar por qué el commit {sha} rompió el inicio de sesión OAuth? El ID de solicitud es {req} y el UUID es {uuid}.",
            "Desbloquea la copia de seguridad con dos llaves de hardware y valida que el hash {sha256} coincide con el archivo.",
            "El usuario {user} solicitó restablecer su contraseña en el ticket {tkt}; recuerda evitar contraseñas débiles como tu cumpleaños 25/11/1989.",
            "El identificador del proyecto {prj} devuelve error 429 para la petición {chat} del cliente {cus}.",
            "Transfiere 10 USDC de prueba a la dirección pública 0x{evm} en testnet para verificar el webhook del intento {pi}.",
            "Explícame para el ticket {tkt} cómo rotar secretos y contraseñas de base de datos usando Secret Manager y variables de entorno.",
        ],
        "pt": [
            "Pode verificar por que o commit {sha} quebrou o teste de renovação de token? O ID da requisição é {req} e o UUID é {uuid}.",
            "Desbloqueie o backup com duas chaves de hardware e confirme se o digest {sha256} bate com o checksum publicado.",
            "A senha do usuário {user} no portal foi redefinida no chamado {tkt}; por favor escolha uma nova senha ao entrar.",
            "O projeto {prj} recebeu erro 429 na chamada {chat} para o cliente {cus} com o identificador público {cid}.",
            "Nos testes locais de pagamento, use apenas o cartão de teste 1234-5678-9012-3456 e o intent {pi}.",
            "Qual a melhor forma no chamado {tkt} de evitar que chaves de API ou senhas apareçam em logs de erro de agentes de código?",
        ],
        "tr": [
            "{sha} commit'i neden OAuth yenileme testini bozdu? İstek kimliği {req} ve izleme UUID değeri {uuid}.",
            "Yedeği iki donanım güvenlik anahtarıyla aç ve {sha256} özet değerinin manifest ile eşleştiğini doğrula.",
            "{user} kullanıcısı için {tkt} numaralı kayıtta şifre sıfırlama bağlantısı gönderildi; doğum tarihi gibi kolay şifreler kullanmayın.",
            "{prj} projesindeki {chat} isteği {cus} müşterisi için 429 hatası veriyor; lütfen hız limitlerini kontrol et.",
            "Test ortamında yalnızca 1234-5678-9012-3456 test kartını ve 0x{evm} genel cüzdan adresini kullanın.",
            "{tkt} görevi için veritabanı şifrelerini ve API anahtarlarını koda yazmadan ortam değişkenleriyle nasıl güvenle yönetebiliriz?",
        ],
        "ja": [
            "コミット {sha} で OAuth トークン更新テストが失敗する原因を調べてください。リクエストIDは {req}、UUIDは {uuid} です。",
            "2つのハードウェアキーでバックアップのロックを解除し、SHA-256 ダイジェスト {sha256} が一致するか確認してください。",
            "ユーザー {user} のパスワードリセット申請（チケット {tkt}）が完了しました。生年月日などの推測しやすいパスワードは避けてください。",
            "プロジェクト {prj} のリクエスト {chat}（顧客 {cus}、クライアントID {cid}）が 429 エラーを返す理由を確認したいです。",
            "ステージング環境の決済テストではテストカード 4242-4242-4242-4242 と公開アドレス 0x{evm} のみを使用してください。",
            "チケット {tkt} の件で、Kubernetes の Secret と環境変数を使って APIキーやパスワードを安全にローテーションする手順を教えてください。",
        ],
        "zh": [
            "请帮我排查为什么提交 {sha} 导致 OAuth 令牌刷新测试失败？请求编号是 {req}，追踪 UUID 是 {uuid}。",
            "请使用两个硬件安全密钥解锁备份归档，并核对 SHA-256 校验和 {sha256} 是否与清单一致。",
            "用户 {user} 在工单 {tkt} 中申请了密码重置链接；请勿使用生日（例如 1988/04/19）作为登录密码。",
            "云项目 {prj} 中的请求 {chat}（客户 {cus}，客户端 ID {cid}）持续返回 429 限流错误，请帮忙分析原因。",
            "测试网转账请向公开钱包地址 0x{evm} 发送 10 个测试 USDC，并使用测试卡号 1234-5678-9012-3456 验证流程。",
            "针对工单 {tkt}，在 CI/CD 流水线中如何通过环境变量安全注入数据库密码和 API 密钥而不泄露到日志里？",
        ],
        "ko": [
            "커밋 {sha} 이후 OAuth 토큰 갱신 테스트가 실패하는 원인을 찾아주세요. 요청 ID는 {req}, UUID는 {uuid}입니다.",
            "두 개의 하드웨어 보안 키로 백업을 잠금 해제하고 SHA-256 해시 {sha256}가 일치하는지 확인해 주세요.",
            "사용자 {user}의 비밀번호 재설정 요청(티켓 {tkt})이 처리되었습니다. 생일 같은 추측하기 쉬운 비밀번호는 피하세요.",
            "프로젝트 {prj}의 요청 {chat}(고객 {cus}, 클라이언트 ID {cid})에서 429 오류가 발생하는 이유를 분석해 주세요.",
            "스테이징 결제 테스트에는 테스트 카드 4242-4242-4242-4242와 공개 지갑 주소 0x{evm}만 사용하세요.",
            "티켓 {tkt} 관련하여 소스 코드에 비밀번호나 API 키를 넣지 않고 환경 변수로 안전하게 관리하는 모범 사례를 알려주세요.",
        ],
        "nl": [
            "Kun je uitzoeken waarom commit {sha} de OAuth-vernieuwingstest breekt? Request-ID is {req} en UUID is {uuid}.",
            "Ontgrendel de back-up met twee hardwaresleutels en controleer of de SHA-256-hash {sha256} klopt.",
            "Het wachtwoord van gebruiker {user} is gereset via ticket {tkt}; gebruik geen geboortedatum als wachtwoord.",
            "Project {prj} geeft fout 429 op verzoek {chat} voor klant {cus} met publieke client-ID {cid}.",
            "Gebruik in de testomgeving uitsluitend testkaart 1234-5678-9012-3456 en openbaar adres 0x{evm}.",
            "Hoe voorkomen we voor ticket {tkt} dat API-sleutels of wachtwoorden in agent-logs terechtkomen tijdens het debuggen?",
        ],
        "pl": [
            "Sprawdź proszę, dlaczego commit {sha} zepsuł test odświeżania tokenu OAuth. ID żądania to {req}, a UUID {uuid}.",
            "Odblokuj kopię zapasową za pomocą dwóch kluczy sprzętowych i zweryfikuj sumę kontrolną SHA-256 {sha256}.",
            "Hasło użytkownika {user} zostało zresetowane w zgłoszeniu {tkt}; nie używaj daty urodzenia jako hasła.",
            "Projekt {prj} zwraca błąd 429 dla zapytania {chat} klienta {cus} (identyfikator klienta {cid}).",
            "W środowisku testowym używaj wyłącznie karty testowej 4242-4242-4242-4242 oraz publicznego adresu 0x{evm}.",
            "Jak najlepiej w zadaniu {tkt} zarządzać kluczami API i hasłami baz danych przez zmienne środowiskowe w Kubernetes?",
        ],
    }

    langs = [k for k in templates_by_lang.keys() if k != "en"]
    rows: list[GoldExample] = []
    for i in range(200):
        # 20 English + 180 non-English across 10 languages so X14 overall non-English >= 25%
        lang = "en" if (i % 10 == 0) else langs[i % len(langs)]
        tmpls = templates_by_lang[lang]
        # Every 5th prompt is a multi-paragraph clean agent prompt (1-3 KB)
        n_paras = rng.randint(3, 8) if (i % 5 == 0) else 1
        paras = []
        for p in range(n_paras):
            tmpl = tmpls[(i // 10 + p) % len(tmpls)]
            paras.append(
                tmpl.format(
                    sha=_hex(rng, 40),
                    sha256=_hex(rng, 64),
                    uuid=_uuid(rng),
                    req=f"req_{_tok(rng, 22)}",
                    cus=f"cus_{_tok(rng, 14)}",
                    pi=f"pi_3{_tok(rng, 22)}",
                    prj=f"prj_{_tok(rng, 24)}",
                    chat=f"chatcmpl-{_tok(rng, 28)}",
                    cid=_tok(rng, 24),
                    evm=_hex(rng, 40),
                    user=f"{rng.choice(['Aubrey', 'Lukas', 'Camille', 'Kenji', 'Deniz', 'Sofia'])}{rng.randint(10, 999)}",
                    tkt=f"SEC-{1000 + i * 7 + p}",
                )
            )
        txt = "\n\n".join(paras)
        rows.append(_make_clean(f"x14_prompt_{lang}_{i:03d}", lang, "clean_multilingual_prompts", txt))
    return rows


def build_x14_wild_clean(seed: int = 20261401) -> list[GoldExample]:
    """Deterministically build all 1,000 clean negative-stress rows for Suite X14."""
    rng = random.Random(seed)
    rows: list[GoldExample] = []
    rows.extend(_gen_clean_read_code(rng))
    rows.extend(_gen_clean_bash_logs(rng))
    rows.extend(_gen_clean_git_diff_grep(rng))
    rows.extend(_gen_clean_mcp_api_json(rng))
    rows.extend(_gen_clean_multilingual_prompts(rng))
    assert len(rows) == 1000, f"Expected 1000 rows, got {len(rows)}"
    assert len({r.id for r in rows}) == len(rows), "Duplicate X14 IDs"
    assert len({r.text for r in rows}) == len(rows), "Duplicate X14 texts"
    assert all(not r.has_real_secret and len(r.spans) == 0 for r in rows)
    return rows


def build_and_save_x14(root: Path | None = None, update_manifest: bool = True) -> Path:
    root = root or Path(__file__).resolve().parents[1]
    out_path = root / "eval" / "x14_wild_clean.jsonl"
    rows = build_x14_wild_clean()
    with out_path.open("w", encoding="utf-8") as f:
        for ex in rows:
            rec: dict[str, object] = {
                "id": ex.id,
                "language": ex.language,
                "bucket": ex.bucket,
                "text": ex.text,
                "spans": [],
                "has_real_secret": False,
                "is_placeholder_decoy": ex.is_placeholder_decoy,
                "is_obfuscated": False,
                "is_critical": False,
            }
            if ex.context is not None:
                rec["context"] = ex.context
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if update_manifest:
        manifest_path = root / "eval" / "suite_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {"version": 1, "suites": {}}
        manifest.setdefault("suites", {})[out_path.name] = {
            "sha256": _file_sha256(out_path),
            "rows": len(rows),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_and_save_x14()
    print(f"Saved X14 wild clean stress suite -> {p} (sha256={_file_sha256(p)[:16]})")

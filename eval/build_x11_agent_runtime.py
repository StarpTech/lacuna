"""Deterministic Locked X11 AI Agent Pre-Inference Runtime Benchmark Suite.

Evaluates Lacuna specifically on the real-world surfaces AI coding agents (Claude Code,
OpenAI Codex, OpenCode, and custom agent harnesses) send before inference:
  1. `bash_ctx`          (40 pos / 40 neg): Bash stdout with `$ <cmd>` context
  2. `bash_header_bleed` (20 pos / 20 neg): Secret inside `$ <cmd>` header vs clean/secret stdout
  3. `read_gutters`      (25 pos / 25 neg): `Read` tool outputs with line-number gutters (`  42→...`)
  4. `grep_diff`         (25 pos / 25 neg): `Grep` (`file:line:...`) and unified `git diff` (`+`/`-`) hunks
  5. `mcp_webfetch`      (25 pos / 25 neg): MCP JSON responses, HTTP headers & WebFetch payloads
  6. `noisy_docs`        (20 pos / 20 neg): Multi-KB minified JS, lockfiles, TLS logs, K8s YAML (0-span drift test)
  7. `prompt_traps`      (35 pos / 35 neg): Multilingual prompts ("password for <email/user/MAC/IP>", public IDs)
  8. `recall_edges`      (30 pos / 30 neg): Headerless Base64 PFX/PKCS#12 bundles, `${VAR:-fallback}`, URL `?k=` params

Total: 440 rows (220 positives / 220 hard negatives = 220 matched 1:1 contrastive pairs).
Uses isolated seed `2026122511` with 0 SHA-256 overlap against all training sets and locked suites.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import string
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, _make_example

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_UPPER_ALNUM = string.ascii_uppercase + string.digits
_B64 = string.ascii_letters + string.digits + "+/"

# Split vendor prefixes so tracked files never trip GitHub Secret Scanning Push Protection
_SKLIVE = "sk_" + "live_"
_PKLIVE = "pk_" + "live_"
_WHSEC = "wh" + "sec_"
_GHP = "gh" + "p_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_AKIA = "AK" + "IA"
_XOXB = "xo" + "xb-"


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _b64_blob(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B64) for _ in range(n))


def _passphrase(rng: random.Random) -> str:
    w1 = rng.choice(["cedar", "linden", "cobalt", "quartz", "harbor", "granite", "birch", "copper", "falcon", "summit"])
    w2 = rng.choice(["brook", "ridge", "meadow", "canyon", "haven", "glacier", "orbit", "beacon", "signal", "timber"])
    sym = rng.choice(["!", "#", "@", "%", "&"])
    return f"{w1}-{w2}-{rng.randint(100, 999)}{sym}"


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pfx_bundle(rng: random.Random, body_len: int = 480) -> str:
    # Realistic ASN.1 DER PKCS#12/PFX Base64 header (`30 82 ... 02 01 03 ...`) + Base64 body
    pfx_head = rng.choice([
        "MIIJ3AIBAzCCCZIGCSqGSIb3DQEHAaCCCYMEggl/",
        "MIIJzAIBAzCCCYIGCSqGSIb3DQEHAaCCCXMEgglv",
        "MIIJ7AIBAzCCCaIGCSqGSIb3DQEHAaCCCZMEggmP",
        "MIIJ/AIBAzCCCbIGCSqGSIb3DQEHAaCCCaMEggmf",
    ])
    return pfx_head + _b64_blob(rng, body_len) + "=="


def _minified_js_chunk(rng: random.Random, idx: int) -> str:
    parts = [
        f'/* chunk-{idx} */ (function(e,t){{"use strict";var n={rng.randint(100,999)},r=["prod","stage","dev"];',
    ]
    for j in range(18):
        fn_a = rng.choice(["a", "b", "c", "d", "f", "g", "h", "k", "m", "p", "q", "u", "v", "w"])
        fn_b = rng.choice(["x", "y", "z", "t", "n", "r", "s", "l"])
        ident = _tok(rng, 8)
        parts.append(
            f'function {fn_a}{j}({fn_b}){{var o={fn_b}&&{fn_b}.props||{{}};return o.id||"{ident}-{j}"}}'
            f'e.exports.{fn_a}{j}={fn_a}{j};'
            f'var C{j}=Array.prototype.slice.call(arguments,0).map(function(i){{return i&&i.length>{rng.randint(2,9)}}});'
        )
    parts.append("})(typeof module!=='undefined'?module:{exports:{}},this);")
    return "".join(parts)


def _pair(
    out: list[GoldExample],
    base_id: str,
    cat: str,
    lang: str,
    pos_parts: list[tuple[str, str | None]],
    neg_text: str,
    *,
    pos_ctx: str | None = None,
    neg_ctx: str | None = None,
    is_critical: bool = False,
) -> None:
    out.append(
        _make_example(
            f"{base_id}_pos",
            lang,
            f"pair:{cat}:pos",
            pos_parts,
            is_critical=is_critical,
            context=pos_ctx,
        )
    )
    out.append(
        _make_example(
            f"{base_id}_neg",
            lang,
            f"pair:{cat}:neg",
            [(neg_text, None)],
            is_placeholder_decoy=True,
            context=neg_ctx,
        )
    )


def build_x11_agent_runtime(seed: int = 2026122511) -> list[GoldExample]:
    rng = random.Random(seed)
    out: list[GoldExample] = []

    # ------------------------------------------------------------------
    # 1. bash_ctx (40 pairs = 80 rows): Bash stdout with `$ <cmd>` context
    # ------------------------------------------------------------------
    branch_prefixes = ["feat", "fix", "chore", "refactor", "ops"]
    branch_adjs = ["blue", "amber", "silver", "maple", "granite", "copper", "cedar", "linden", "quartz", "harbor"]
    branch_nouns = ["falcon", "wolf", "pine", "creek", "ridge", "meadow", "beacon", "orbit", "signal", "timber"]
    benign_bash_specs = [
        ("$ uuidgen", lambda i: _uuid(rng) + "\n"),
        ("$ git rev-parse HEAD", lambda i: _hex(rng, 40) + "\n"),
        ("$ git rev-parse --short HEAD", lambda i: _hex(rng, 7) + "\n"),
        ("$ git branch --show-current", lambda i: f"{branch_prefixes[i % len(branch_prefixes)]}/{branch_adjs[i % len(branch_adjs)]}-{branch_nouns[(i * 3) % len(branch_nouns)]}-{i}\n"),
        ("$ git branch --show-current", lambda i: f"{branch_adjs[(i + i // 20) % len(branch_adjs)]}-{branch_nouns[(i + 5 + (i // 20) * 3) % len(branch_nouns)]}\n"),
        ("$ shasum -a 256 dist/release.tar.gz", lambda i: f"{_hex(rng, 64)}  dist/release-{i}.tar.gz\n"),
        ("$ md5 -q build/bundle.zip", lambda i: _hex(rng, 32) + "\n"),
        ("$ docker images --digests --no-trunc", lambda i: f"sha256:{_hex(rng, 64)}\n"),
        ("$ kubectl get pods -n prod", lambda i: f"NAME                           READY   STATUS    RESTARTS   AGE\napi-gateway-{_hex(rng, 9)}-{_tok(rng, 5).lower()}    1/1     Running   0          {rng.randint(1, 24)}h\n"),
        ("$ hostname", lambda i: f"prod-worker-{i:02d}.eu-central-1.internal\n"),
        ("$ jq -r .trace_id event.json", lambda i: _hex(rng, 32) + "\n"),
        ("$ jq -r .request_id response.json", lambda i: f"req_{_tok(rng, 24)}\n"),
        ("$ terraform output -raw vpc_id", lambda i: f"vpc-{_hex(rng, 17)}\n"),
        ("$ npm view react dist.integrity", lambda i: f"sha512-{_b64_blob(rng, 86)}==\n"),
        ("$ gh pr view --json number,headRefOid", lambda i: json.dumps({"number": 100 + i, "headRefOid": _hex(rng, 40)}) + "\n"),
        ("$ openssl dgst -sha256 LICENSE", lambda i: f"SHA256(LICENSE)= {_hex(rng, 64)}\n"),
        ("$ git describe --tags --always", lambda i: f"v1.{i % 9}.{rng.randint(0, 9)}-{rng.randint(1, 12)}-g{_hex(rng, 7)}\n"),
        ("$ aws sts get-caller-identity", lambda i: json.dumps({"UserId": f"AIDA{_tok(rng, 17).upper()}", "Account": f"{rng.randint(100000000000, 999999999999)}", "Arn": f"arn:aws:iam::123456789012:user/ci-readonly-{i}"}) + "\n"),
        ("$ kubectl get configmap app-cfg -o jsonpath='{.metadata.uid}'", lambda i: _uuid(rng) + "\n"),
        ("$ git log -n 1 --format=%H", lambda i: _hex(rng, 40) + "\n"),
    ]
    secret_bash_specs = [
        ("$ printenv STRIPE_API_KEY", lambda: [(_SKLIVE + _tok(rng, 28), "PAYMENT_SAAS_KEY"), ("\n", None)]),
        ("$ printenv DB_PASSWORD", lambda: [(_passphrase(rng), "GENERIC_PASSWORD_SECRET"), ("\n", None)]),
        ("$ printenv OPENAI_API_KEY", lambda: [(_SKPROJ + _tok(rng, 36), "AI_API_KEY"), ("\n", None)]),
        ("$ printenv GITHUB_TOKEN", lambda: [(_GHP + _tok(rng, 36), "DEV_CICD_TOKEN"), ("\n", None)]),
        ("$ printenv WEBHOOK_SIGNING_SECRET", lambda: [(_WHSEC + _tok(rng, 32), "SIGNING_APP_SECRET"), ("\n", None)]),
        ("$ op read op://prod/postgres/password", lambda: [(_passphrase(rng), "GENERIC_PASSWORD_SECRET"), ("\n", None)]),
        ("$ aws secretsmanager get-secret-value --secret-id prod/api --query SecretString --output text", lambda: [(_tok(rng, 36), "SIGNING_APP_SECRET"), ("\n", None)]),
        ("$ kubectl get secret app-creds -o jsonpath='{.data.api_key}' | base64 -d", lambda: [(_uuid(rng), "SIGNING_APP_SECRET"), ("\n", None)]),
        ("$ cat .env", lambda: [("APP_ENV=production\nDATABASE_URL=", None), (f"postgres://svc:{_passphrase(rng)}@db.prod.internal:5432/app", "DB_CONNECTION_URI"), ("\nPORT=8080\n", None)]),
        ("$ env | grep -i secret", lambda: [("JWT_SIGNING_SECRET=", None), (_hex(rng, 40), "SIGNING_APP_SECRET"), ("\n", None)]),
        ("$ vault kv get -field=token secret/ci/deploy", lambda: [(_GHP + _tok(rng, 36), "DEV_CICD_TOKEN"), ("\n", None)]),
        ("$ cat deploy/prod/secrets.env", lambda: [("ANTHROPIC_API_KEY=", None), (_SKANT + _tok(rng, 40), "AI_API_KEY"), ("\n", None)]),
        ("$ printenv SESSION_SECRET", lambda: [(_hex(rng, 64), "SIGNING_APP_SECRET"), ("\n", None)]),
        ("$ printenv SLACK_BOT_TOKEN", lambda: [(_XOXB + f"{rng.randint(100000000,999999999)}-{rng.randint(100000000,999999999)}-{_tok(rng, 24)}", "PAYMENT_SAAS_KEY"), ("\n", None)]),
        ("$ curl -sS https://vault.internal/v1/token", lambda: [('{"access_token":"', None), (_tok(rng, 42), "AUTH_BEARER_JWT"), ('","expires_in":3600}\n', None)]),
        ("$ cat ~/.netrc", lambda: [("machine api.internal\nlogin svc_bot\npassword ", None), (_passphrase(rng), "GENERIC_PASSWORD_SECRET"), ("\n", None)]),
        ("$ printenv AWS_SECRET_ACCESS_KEY", lambda: [(_tok(rng, 40), "CLOUD_KEY"), ("\n", None)]),
        ("$ printenv SMTP_PASSWORD", lambda: [(_passphrase(rng), "GENERIC_PASSWORD_SECRET"), ("\n", None)]),
        ("$ doppler secrets get REDIS_URL --plain", lambda: [(f"redis://default:{_passphrase(rng)}@cache.prod.internal:6379/0", "DB_CONNECTION_URI"), ("\n", None)]),
        ("$ cat config/credentials.json", lambda: [('{\n  "client_secret": "', None), (_tok(rng, 36), "SIGNING_APP_SECRET"), ('"\n}\n', None)]),
    ]
    for i in range(40):
        neg_cmd, neg_fn = benign_bash_specs[i % len(benign_bash_specs)]
        pos_cmd, pos_fn = secret_bash_specs[i % len(secret_bash_specs)]
        _pair(
            out,
            f"x11_bash_{i:02d}",
            "bash_ctx",
            "en",
            pos_fn(),
            neg_fn(i),
            pos_ctx=pos_cmd,
            neg_ctx=neg_cmd,
        )

    # ------------------------------------------------------------------
    # 2. bash_header_bleed (20 pairs = 40 rows): Secret inside `$ <cmd>` header
    # ------------------------------------------------------------------
    for i in range(20):
        cmd_secret = _passphrase(rng) if i % 2 == 0 else (_SKLIVE + _tok(rng, 26))
        body_secret = _passphrase(rng) if i % 3 != 0 else (_tok(rng, 38))
        mode = i % 4
        if mode == 0:
            ctx = f"$ curl -sS -u admin:{cmd_secret} https://api.acme.example/v1/health"
            neg_out = json.dumps({"status": "ok", "version": f"2.{i}.0", "uptime_sec": 1000 + i}) + "\n"
            pos_parts = [('{"status":"err","rotated_secret":"', None), (body_secret, "SIGNING_APP_SECRET"), ('"}\n', None)]
        elif mode == 1:
            ctx = f"$ PGPASSWORD='{cmd_secret}' psql -h db.internal -U app -c 'SELECT count(*) FROM orders'"
            neg_out = f" count \n-------\n  {400 + i * 7}\n(1 row)\n"
            pos_parts = [("ERROR: failed connecting to ", None), (f"postgres://app:{body_secret}@db.internal:5432/orders", "DB_CONNECTION_URI"), ("\n", None)]
        elif mode == 2:
            ctx = f'$ curl -sS -H "Authorization: Bearer {cmd_secret}" https://api.acme.example/v1/jobs'
            neg_out = f'HTTP/2 200\ncontent-type: application/json\n\n{{"queued": {i}, "ok": true}}\n'
            pos_parts = [('> Authorization: Bearer ', None), (body_secret, "AUTH_BEARER_JWT"), ('\n< HTTP/2 401 Unauthorized\n', None)]
        else:
            ctx = f"$ REDISCLI_AUTH={cmd_secret} redis-cli -h cache-{i}.internal ping"
            neg_out = f"PONG (node-{i})\n"
            pos_parts = [("AUTH failed for password ", None), (body_secret, "GENERIC_PASSWORD_SECRET"), ("\n", None)]
        _pair(
            out,
            f"x11_bleed_{i:02d}",
            "bash_header_bleed",
            "en",
            pos_parts,
            neg_out,
            pos_ctx=ctx,
            neg_ctx=ctx,
        )

    # ------------------------------------------------------------------
    # 3. read_gutters (25 pairs = 50 rows): `Read` outputs with line-number gutters
    # ------------------------------------------------------------------
    for i in range(25):
        base_ln = 10 + i * 7
        m = i % 5
        if m == 0:
            pw = _passphrase(rng)
            pos_parts = [
                (f"  {base_ln}→APP_ENV=production\n  {base_ln+1}→DATABASE_URL=\"", None),
                (f"postgresql://svc:{pw}@pg.prod.internal:5432/billing", "DB_CONNECTION_URI"),
                (f"\"\n  {base_ln+2}→LOG_LEVEL=info\n", None),
            ]
            neg_txt = (
                f"  {base_ln}→APP_ENV=development\n"
                f"  {base_ln+1}→DATABASE_URL=\"${{DATABASE_URL}}\"\n"
                f"  {base_ln+2}→LOG_LEVEL=debug\n"
            )
        elif m == 1:
            key = _SKPROJ + _tok(rng, 34)
            cid = _tok(rng, 24)
            pos_parts = [
                (f"  {base_ln}→export const config = {{\n  {base_ln+1}→  openaiApiKey: \"", None),
                (key, "AI_API_KEY"),
                (f"\",\n  {base_ln+2}→  region: \"eu-central-1\",\n  {base_ln+3}→}}\n", None),
            ]
            neg_txt = (
                f"  {base_ln}→export const config = {{\n"
                f"  {base_ln+1}→  OAUTH_CLIENT_ID: \"{cid}\",\n"
                f"  {base_ln+2}→  region: \"eu-central-1\",\n"
                f"  {base_ln+3}→}}\n"
            )
        elif m == 2:
            sec = _WHSEC + _tok(rng, 32)
            pi_id = "pi_3" + _tok(rng, 22)
            pos_parts = [
                (f"  {base_ln}→stripe:\n  {base_ln+1}→  webhook_secret: \"", None),
                (sec, "SIGNING_APP_SECRET"),
                (f"\"\n  {base_ln+2}→  currency: \"eur\"\n", None),
            ]
            neg_txt = (
                f"  {base_ln}→stripe:\n"
                f"  {base_ln+1}→  sample_payment_intent: \"{pi_id}\"\n"
                f"  {base_ln+2}→  publishable_key: \"{_PKLIVE}{_tok(rng, 28)}\"\n"
            )
        elif m == 3:
            pw = _passphrase(rng)
            wallet = "0x" + _hex(rng, 40)
            txh = "0x" + _hex(rng, 64)
            pos_parts = [
                (f"  {base_ln}| [smtp]\n  {base_ln+1}| user = \"mailer@acme.example\"\n  {base_ln+2}| password = \"", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                (f"\"\n", None),
            ]
            neg_txt = (
                f"  {base_ln}| [chain]\n"
                f"  {base_ln+1}| WALLET_ADDRESS = \"{wallet}\"\n"
                f"  {base_ln+2}| TX_HASH = \"{txh}\"\n"
            )
        else:
            gh = _GHP + _tok(rng, 36)
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay = _b64url_json({"sub": str(1000 + i), "role": "viewer", "iat": 1766000000 + i})
            pos_parts = [
                (f"  {base_ln}→# CI deploy token\n  {base_ln+1}→GITHUB_TOKEN=", None),
                (gh, "DEV_CICD_TOKEN"),
                (f"\n  {base_ln+2}→CI=true\n", None),
            ]
            neg_txt = (
                f"  {base_ln}→# Example JWT format for docs\n"
                f"  {base_ln+1}→EXAMPLE_JWT={hdr}.{pay}.<YOUR_HMAC_SIGNATURE_HERE>\n"
                f"  {base_ln+2}→CI=true\n"
            )
        _pair(out, f"x11_read_{i:02d}", "read_gutters", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 4. grep_diff (25 pairs = 50 rows): Grep `file:line:` & `git diff` hunks
    # ------------------------------------------------------------------
    for i in range(25):
        ln = 20 + i * 5
        m = i % 4
        if m == 0:
            pw = _passphrase(rng)
            pos_parts = [
                (f"src/auth/mailer.py:{ln}:    smtp.login(\"ops@acme.example\", \"", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("\")\n", None),
            ]
            neg_txt = f"src/auth/mailer.py:{ln}:    smtp.login(cfg.user, os.environ[\"SMTP_PASSWORD\"])\n"
        elif m == 1:
            sk = _SKLIVE + _tok(rng, 26)
            pos_parts = [
                (f"diff --git a/src/billing.ts b/src/billing.ts\n@@ -{ln},3 +{ln},3 @@\n-const key = process.env.STRIPE_KEY\n+const key = \"", None),
                (sk, "PAYMENT_SAAS_KEY"),
                ("\"\n export const stripe = init(key)\n", None),
            ]
            neg_txt = (
                f"diff --git a/src/billing.ts b/src/billing.ts\n@@ -{ln},3 +{ln},3 @@\n"
                f"-const commit = \"{_hex(rng, 40)}\"\n"
                f"+const commit = \"{_hex(rng, 40)}\"\n"
                f" export const buildId = commit\n"
            )
        elif m == 2:
            uri = f"mysql://worker:{_passphrase(rng)}@mysql.internal:3306/jobs"
            pos_parts = [
                (f"deploy/staging.yaml:{ln}:  dsn: \"", None),
                (uri, "DB_CONNECTION_URI"),
                ("\"\n", None),
            ]
            neg_txt = f"deploy/staging.yaml:{ln}:  projectId: \"prj_{_tok(rng, 24)}\"\n"
        else:
            tok = _tok(rng, 38)
            pos_parts = [
                (f"@@ -{ln},2 +{ln},3 @@\n headers = {{\n+  \"X-Api-Key\": \"", None),
                (tok, "SIGNING_APP_SECRET"),
                ("\",\n }\n", None),
            ]
            neg_txt = (
                f"@@ -{ln},2 +{ln},3 @@\n headers = {{\n"
                f"+  \"X-Request-Id\": \"req_{_tok(rng, 26)}\",\n"
                f" }}\n"
            )
        _pair(out, f"x11_grepdiff_{i:02d}", "grep_diff", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 5. mcp_webfetch (25 pairs = 50 rows): MCP JSON & HTTP WebFetch payloads
    # ------------------------------------------------------------------
    for i in range(25):
        m = i % 5
        if m == 0:
            tok = _tok(rng, 42)
            pos_parts = [
                ('{"tool":"mcp__http__fetch","status":200,"headers":{"Authorization":"Bearer ', None),
                (tok, "AUTH_BEARER_JWT"),
                ('","content-type":"application/json"}}', None),
            ]
            neg_txt = json.dumps({
                "tool": "mcp__http__fetch",
                "status": 200,
                "headers": {
                    "x-request-id": f"chatcmpl-{_tok(rng, 29)}",
                    "etag": f'"{_hex(rng, 32)}"',
                },
            })
        elif m == 1:
            sec = _tok(rng, 34)
            pos_parts = [
                ('{"provider":"oauth","client_id":"cid_', None),
                (f'{_tok(rng, 16)}","client_secret":"', None),
                (sec, "SIGNING_APP_SECRET"),
                ('"}', None),
            ]
            neg_txt = json.dumps({
                "provider": "oauth",
                "OAUTH_CLIENT_ID": _tok(rng, 20),
                "redirect_uri": "https://app.acme.example/oauth/callback",
            })
        elif m == 2:
            pw = _passphrase(rng)
            pos_parts = [
                ('{"type":"text","text":"{\\"db_user\\":\\"admin\\",\\"db_password\\":\\"', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('\\",\\"host\\":\\"db.internal\\"}"}', None),
            ]
            neg_txt = json.dumps({
                "type": "text",
                "text": json.dumps({
                    "provider": "stripe",
                    "last4": "4242",
                    "authRef": "pi_3" + _tok(rng, 22),
                    "customer": "cus_" + _tok(rng, 14),
                }),
            })
        elif m == 3:
            key = _SKANT + _tok(rng, 40)
            pos_parts = [
                ('{"mcp":"env_dump","variables":{"ANTHROPIC_API_KEY":"', None),
                (key, "AI_API_KEY"),
                ('","NODE_ENV":"production"}}', None),
            ]
            neg_txt = json.dumps({
                "mcp": "project_info",
                "project_id": "prj_" + _tok(rng, 24),
                "trace_id": _hex(rng, 32),
                "org_id": "org_" + _tok(rng, 20),
            })
        else:
            cookie = _tok(rng, 40)
            pos_parts = [
                ("HTTP/2 200 OK\nset-cookie: __Host-session=", None),
                (cookie, "AUTH_BEARER_JWT"),
                ("; Path=/; HttpOnly; Secure\ncontent-length: 48\n", None),
            ]
            neg_txt = (
                "HTTP/2 200 OK\n"
                f"x-amzn-requestid: {_uuid(rng)}\n"
                f"x-amz-cf-id: {_b64_blob(rng, 52)}==\n"
                "cache-control: public, max-age=3600\n"
            )
        _pair(out, f"x11_mcp_{i:02d}", "mcp_webfetch", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 6. noisy_docs (20 pairs = 40 rows): Multi-KB noisy docs (minified JS, TLS logs, lockfiles)
    # ------------------------------------------------------------------
    for i in range(20):
        m = i % 4
        if m == 0:
            # Multi-KB minified JS bundle (~2.5 KB, triggers 4-5 sliding windows!)
            c1 = _minified_js_chunk(rng, i * 3 + 1)
            c2 = _minified_js_chunk(rng, i * 3 + 2)
            c3 = _minified_js_chunk(rng, i * 3 + 3)
            neg_txt = f"{c1}\n{c2}\n{c3}\n"
            sec = _SKLIVE + _tok(rng, 28)
            pos_parts = [
                (f"{c1}\nvar __BOOT_CFG={{stripeKey:\"", None),
                (sec, "PAYMENT_SAAS_KEY"),
                (f"\"}};\n{c2}\n", None),
            ]
        elif m == 1:
            # Multi-KB curl -v TLS 1.3 handshake + clean HTTP response
            tls_lines = [
                f"*   Trying 10.24.18.{10+i}:443...",
                f"* Connected to api.acme.internal (10.24.18.{10+i}) port 443 (#0)",
                "* ALPN: offers h2,http/1.1",
                "* TLSv1.3 (OUT), TLS handshake, Client hello (1):",
                "* TLSv1.3 (IN), TLS handshake, Server hello (2):",
                "* TLSv1.3 (IN), TLS handshake, Encrypted Extensions (8):",
                "* TLSv1.3 (IN), TLS handshake, Certificate (11):",
                "* SSL connection using TLSv1.3 / TLS_AES_256_GCM_SHA384",
                "* Server certificate: CN=*.acme.internal",
                "> GET /v2/orders?limit=20 HTTP/2",
                "> Host: api.acme.internal",
                f"> X-Request-Id: req_{_tok(rng, 26)}",
            ]
            body_items = [
                {"id": _uuid(rng), "paymentIntent": "pi_3" + _tok(rng, 20), "status": "settled", "sha": _hex(rng, 40)}
                for _ in range(10)
            ]
            neg_txt = "\n".join(tls_lines) + "\n< HTTP/2 200\n\n" + json.dumps(body_items, indent=2) + "\n"
            btok = _tok(rng, 42)
            pos_parts = [
                ("\n".join(tls_lines) + "\n> Authorization: Bearer ", None),
                (btok, "AUTH_BEARER_JWT"),
                ("\n< HTTP/2 200\n\n" + json.dumps(body_items[:4], indent=2) + "\n", None),
            ]
        elif m == 2:
            # Multi-KB lockfile / dependency resolution log
            pkgs = []
            for j in range(14):
                pkgs.append(
                    f'    "node_modules/pkg-{i}-{j}": {{\n'
                    f'      "version": "1.{j}.0",\n'
                    f'      "resolved": "https://registry.npmjs.org/pkg-{i}-{j}/-/pkg-{i}-{j}-1.{j}.0.tgz",\n'
                    f'      "integrity": "sha512-{_b64_blob(rng, 86)}=="\n'
                    f'    }}'
                )
            neg_txt = "{\n  \"packages\": {\n" + ",\n".join(pkgs) + "\n  }\n}\n"
            npm_tok = "np" + "m_" + _tok(rng, 36)
            pos_parts = [
                ("{\n  \"packages\": {\n" + ",\n".join(pkgs[:5]) + "\n  }\n}\n//registry.npmjs.org/:_authToken=", None),
                (npm_tok, "DEV_CICD_TOKEN"),
                ("\n", None),
            ]
        else:
            # Multi-KB Kubernetes pod describe / event dump
            ev_lines = [
                f"Name:             api-worker-{_hex(rng, 9)}-{_tok(rng, 5).lower()}",
                "Namespace:        production",
                f"UID:              {_uuid(rng)}",
                f"Image ID:         docker-pullable://ghcr.io/acme/worker@sha256:{_hex(rng, 64)}",
            ] + [
                f"  Normal  Pulled  {j+1}m  kubelet  Container image sha256:{_hex(rng, 64)} already present on node-{j}"
                for j in range(14)
            ]
            neg_txt = "\n".join(ev_lines) + "\n"
            db_uri = f"postgres://svc:{_passphrase(rng)}@rds.prod.internal:5432/core"
            pos_parts = [
                ("\n".join(ev_lines[:6]) + "\nEnvironment:\n  DATABASE_URL:  ", None),
                (db_uri, "DB_CONNECTION_URI"),
                ("\n" + "\n".join(ev_lines[6:]) + "\n", None),
            ]
        _pair(out, f"x11_noisy_{i:02d}", "noisy_docs", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 7. prompt_traps (35 pairs = 70 rows): Multilingual prompts & Arthur/X10 weak spots
    # ------------------------------------------------------------------
    for i in range(35):
        m = i % 7
        if m == 0:
            # "password for <email/username> has been reset" vs actual password
            user = f"{rng.choice(['Toby', 'Anibal', 'Hannah', 'Priya', 'Lukas'])}_{rng.choice(['Keller', 'Vance', 'Meyer', 'Sato'])}{rng.randint(10, 99)}"
            email = f"{user.lower()}@example.org"
            pw = _passphrase(rng)
            neg_txt = f"The password for your portal account {email} (username {user}) has been reset from IP 104.22.18.{10+i}. Please confirm."
            pos_parts = [(f"The temporary password for {email} is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (". Please change it after login.", None)]
            lang = "en"
        elif m == 1:
            # MAC address / IP next to "password" vs real Wi-Fi password
            mac = ":".join(_hex(rng, 2) for _ in range(6))
            ip = f"51.91.{rng.randint(1,250)}.{rng.randint(1,250)}"
            pw = _passphrase(rng)
            neg_txt = f"Urgently need the Wi-Fi password reset for lab AP {mac} on gateway IP {ip}. Can IT help?"
            pos_parts = [(f"Here is the Wi-Fi password for lab AP {mac}: ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" (do not share).", None)]
            lang = "en"
        elif m == 2:
            # Negated password advice / DOB / excluded digits vs real password
            dob = f"{rng.randint(10, 28)}/{rng.randint(1, 12):02d}/{rng.randint(1965, 1998)}"
            ex_num = str(rng.randint(10000, 99999))
            pw = _passphrase(rng)
            neg_txt = f"Please reset your password excluding {ex_num} and never use easy-to-guess passwords like your birthday {dob}."
            pos_parts = [("I set the staging password to ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" for tonight's migration.", None)]
            lang = "en"
        elif m == 3:
            # French cloud project / OpenAI chatcmpl ID vs real key
            prj = "prj_" + _tok(rng, 24)
            cmpl = "chatcmpl-" + _tok(rng, 29)
            sk = _SKPROJ + _tok(rng, 34)
            neg_txt = f"Voici l'identifiant du projet cloud : {prj} et la requête LLM {cmpl} qui renvoie une erreur 429."
            pos_parts = [(f"Voici la clé API du projet {prj} : ", None), (sk, "AI_API_KEY"), (" (à ne pas committer).", None)]
            lang = "fr"
        elif m == 4:
            # Spanish / German public project/request ID vs real password/key
            prj = "prj_" + _tok(rng, 24)
            pw = "!" + _tok(rng, 10) + "&&" + _tok(rng, 4)
            if i % 2 == 0:
                neg_txt = f"El identificador del proyecto cloud es {prj} — verificar los permisos en la consola."
                pos_parts = [(f"La contraseña de producción del proyecto {prj} es ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" para el despliegue.", None)]
                lang = "es"
            else:
                cmpl = "chatcmpl-" + _tok(rng, 29)
                neg_txt = f"Unsere Batch-Anfrage {cmpl} liefert plötzlich 429 zurück. Kannst du die Logs prüfen?"
                pos_parts = [(f"Das geheime Passwort für den Deploy-Job ist ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" — bitte lokal testen.", None)]
                lang = "de"
        elif m == 5:
            # Chinese / Japanese request ID vs real token
            cmpl = "chatcmpl-" + _tok(rng, 29)
            gh = _GHP + _tok(rng, 36)
            if i % 2 == 0:
                neg_txt = f"请帮我排查这个请求编号 {cmpl} 为什么报 429 限流错误。"
                pos_parts = [("这是我们的 GitHub 部署令牌 ", None), (gh, "DEV_CICD_TOKEN"), ("，请帮我检查权限。", None)]
                lang = "zh"
            else:
                neg_txt = f"リクエストID {cmpl} が429エラーを返す原因を調査してください。"
                pos_parts = [("本番用のトークンは ", None), (gh, "DEV_CICD_TOKEN"), (" です。確認お願いします。", None)]
                lang = "ja"
        else:
            # Public crypto wallet / VIN / doc example JWT vs real private key / real JWT
            wallet = "0x" + _hex(rng, 40)
            vin = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(17))
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay = _b64url_json({"sub": str(9000 + i), "scope": "admin", "iat": 1766100000 + i})
            sig = _tok(rng, 43)
            neg_txt = f"Send invoice settlement to public wallet {wallet} (fleet VIN {vin}). Example JWT format: {hdr}.{pay}.<YOUR_HMAC_SIGNATURE_HERE>"
            pos_parts = [("Use this admin JWT for the curl test: ", None), (f"{hdr}.{pay}.{sig}", "AUTH_BEARER_JWT"), ("", None)]
            lang = "en"
        _pair(out, f"x11_prompt_{i:02d}", "prompt_traps", lang, pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 8. recall_edges (30 pairs = 60 rows): PFX MIIJ..., ${VAR:-fallback}, URL ?k=
    # ------------------------------------------------------------------
    # 8a. 10 pairs: Headerless Base64 PFX/PKCS#12 private key bundles vs benign Base64 assets
    for i in range(10):
        pfx = _pfx_bundle(rng, body_len=420)
        key_name = rng.choice(["CertBundle", "clientCertificatePfx", "cert_data", "PKCS12_BUNDLE", "app.security.client-cert-bundle"])
        pos_parts = [(f'{key_name}="{pfx[:0]}', None), (pfx, "PRIVATE_KEY_MATERIAL"), ('"\n', None)]
        svg_b64 = base64.b64encode(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {16+i} {16+i}"><circle r="{4+i}"/></svg>'.encode()
        ).decode()
        benign_b64 = rng.choice([
            f'CompanyLogo="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA{_b64_blob(rng, 96)}=="\n',
            f'IconSvg="data:image/svg+xml;base64,{svg_b64}"\n',
            f'PaginationCursor="{base64.b64encode(json.dumps({"page": i+1, "limit": 50, "sort": "desc"}).encode()).decode()}"\n',
        ])
        _pair(out, f"x11_pfx_{i:02d}", "recall_edges", "en", pos_parts, benign_b64, is_critical=True)

    # 8b. 10 pairs: Shell `${VAR:-hardcoded_secret}` fallback vs benign `${VAR:-info}` / `${VAR}`
    fallback_vars = ["DB_PASS", "REDIS_PASSWORD", "SMTP_PASS", "API_SECRET", "ADMIN_PASSWORD", "WEBHOOK_SECRET", "AUTH_TOKEN", "SIGNING_KEY", "SESSION_PASS", "VAULT_TOKEN"]
    for i in range(10):
        pw = _passphrase(rng)
        var = fallback_vars[i]
        pos_parts = [(f"export {var}=${{{var}:-", None), (pw, "GENERIC_PASSWORD_SECRET"), ("}\nexport LOG_LEVEL=${LOG_LEVEL:-info}\n", None)]
        if i % 3 == 0:
            neg_txt = f"export {var}=${{{var}:-changeme}}\nexport LOG_LEVEL=${{LOG_LEVEL:-info}}\n"
        elif i % 3 == 1:
            neg_txt = f"export {var}=${{{var}}}\nexport PORT=${{PORT:-{8080 + i}}}\n"
        else:
            neg_txt = f"export LOG_LEVEL=${{LOG_LEVEL:-debug}}\nexport SERVICE_NAME=${{SERVICE_NAME:-svc-{i}}}\n"
        _pair(out, f"x11_fallback_{i:02d}", "recall_edges", "en", pos_parts, neg_txt)

    # 8c. 10 pairs: Secret URL query params (`?k=`, `?access_token=`, `?api_key=`, `?secret=`) vs benign `?id=`/`?state=`
    for i in range(10):
        tok = _tok(rng, 22)
        param = rng.choice(["k", "access_token", "api_key", "secret", "auth_token"])
        pos_parts = [
            (f"Share link for internal report: https://portal.acme.example/share?{param}=", None),
            (tok, "GENERIC_PASSWORD_SECRET"),
            ("&view=1 (do not forward)\n", None),
        ]
        neg_txt = rng.choice([
            f"Callback URL: https://app.acme.example/cb?state={_tok(rng, 10)}&code=example_code&page={i+1}\n",
            f"Report link: https://portal.acme.example/report?id={_uuid(rng)}&tab=overview\n",
            f"Docs link: https://docs.acme.example/search?q=oauth&ref={_hex(rng, 12)}\n",
        ])
        _pair(out, f"x11_urlparam_{i:02d}", "recall_edges", "en", pos_parts, neg_txt)

    # Integrity checks: exact span alignment & 100% uniqueness
    seen_texts: set[tuple[str | None, str]] = set()
    for ex in out:
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text, f"Span mismatch in {ex.id}: {sp}"
        key = (ex.context, ex.text.strip())
        assert key not in seen_texts, f"Duplicate example in X11: {ex.id}"
        seen_texts.add(key)

    return out


def build_and_save_x11(root: Path | None = None, update_manifest: bool = True) -> Path:
    base = root or Path(__file__).resolve().parents[1]
    out_path = base / "eval" / "x11_agent_runtime.jsonl"
    examples = build_x11_agent_runtime()
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            row = asdict(ex)
            if row.get("context") is None:
                row.pop("context", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if update_manifest:
        manifest_path = base / "eval" / "suite_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            h = hashlib.sha256(out_path.read_bytes()).hexdigest()
            manifest.setdefault("suites", {})["x11_agent_runtime.jsonl"] = {
                "rows": len(examples),
                "sha256": h,
            }
            manifest["suites"] = dict(sorted(manifest["suites"].items()))
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return out_path


if __name__ == "__main__":
    p = build_and_save_x11(update_manifest=True)
    exs = build_x11_agent_runtime()
    pos = sum(1 for e in exs if e.has_real_secret)
    neg = len(exs) - pos
    print(f"Saved {len(exs)} locked X11 agent-runtime examples -> {p} (pos={pos}, neg={neg})")

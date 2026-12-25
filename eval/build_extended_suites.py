"""Build & SHA-256-lock Lacuna's extended external blind suites (X5-X7) and Syntax-Preserving Code Suite (X8).

Strictly deterministic and zero-leakage:
  - X5 (`eval/blind_x5_creddetx_test.jsonl`): Stratified 600-doc blind benchmark from
    `CobuildX-AI/CredDetX` official `test` split (300 pos across all 6 context types + 300 negs).
    ALL 2,425 CredDetX `test` doc hashes are also exported to `eval/creddetx_test_lock_hashes.txt`
    so training pipelines never touch any CredDetX `test` row.
  - X6 (`eval/blind_x6_egemma_secrets.jsonl`): Full 219-doc official `test` split of
    `nekomimi-llc/egemma-pii-secrets-synthetic` (`secrets_in_context`).
  - X7 (`eval/blind_x7_lookalikes.jsonl`): Stratified 460-doc held-out test split (230 pos / 230 neg
    across all 8 lookalike shapes) of `nekomimi-llc/egemma-pii-secrets-synthetic` (`llm_lookalikes`).
  - X8 (`eval/syntax_code_eval.jsonl`): 240-doc real-parser syntax-preservation, multi-secret,
    and hard-negative code/config suite (JSON, YAML, TOML, Python, XML, INI/.env, JS/Go/SQL/Shell/HCL).
  - Manifest (`eval/suite_manifest.json`): Tracked SHA-256 integrity manifest covering all locked suites.
"""

from __future__ import annotations

import ast
import base64
import configparser
import hashlib
import json
import random
import tomllib
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, GoldSpan


def _save_jsonl(examples: list[GoldExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            row = asdict(ex)
            if row.get("context") is None:
                row.pop("context", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


_CDX_LABEL_MAP: dict[str, str] = {
    "PASSWORD": "GENERIC_PASSWORD_SECRET",
    "ACCESS_TOKEN": "DEV_CICD_TOKEN",
    "API_KEY": "AI_API_KEY",
    "PRIVATE_KEY": "PRIVATE_KEY_MATERIAL",
    "DATABASE_CREDENTIAL": "DB_CONNECTION_URI",
    "GENERIC_SECRET": "GENERIC_PASSWORD_SECRET",
    "JWT_TOKEN": "AUTH_BEARER_JWT",
    "WEBHOOK_SECRET": "SIGNING_APP_SECRET",
    "ENCRYPTION_KEY": "SIGNING_APP_SECRET",
    "CERTIFICATE_SECRET": "PRIVATE_KEY_MATERIAL",
    "SESSION_SECRET": "SIGNING_APP_SECRET",
    "CLOUD_CREDENTIAL": "CLOUD_KEY",
}

_EGEMMA_TYPE_MAP: dict[str, str] = {
    "connection": "DB_CONNECTION_URI",
    "private_key": "PRIVATE_KEY_MATERIAL",
    "jwt": "AUTH_BEARER_JWT",
    "bearer": "AUTH_BEARER_JWT",
    "api_key": "AI_API_KEY",
    "cloud": "CLOUD_KEY",
    "password": "GENERIC_PASSWORD_SECRET",
    "secret": "GENERIC_PASSWORD_SECRET",
    "token": "DEV_CICD_TOKEN",
    "webhook": "SIGNING_APP_SECRET",
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def _alnum(rng: random.Random, n: int, mode: str = "alnum") -> str:
    if mode == "hex":
        alpha = "0123456789abcdef"
    elif mode == "upper":
        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    else:
        alpha = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(rng.choice(alpha) for _ in range(n))


def _pw(rng: random.Random) -> str:
    words_a = ["amber", "cobalt", "velvet", "granite", "cedar", "quartz", "falcon", "summit", "harbor", "canyon"]
    words_b = ["brook", "ridge", "meadow", "spire", "glacier", "orbit", "beacon", "timber", "anchor", "prism"]
    punct = rng.choice(["!", "#", "@", "$", "%", "?"])
    mode = rng.randrange(3)
    if mode == 0:
        return f"{rng.choice(words_a)}-{rng.choice(words_b)}-{rng.randint(100, 999)}{punct}"
    if mode == 1:
        return f"{_alnum(rng, 6)}{punct}{_alnum(rng, 6)}{rng.randint(10, 99)}"
    return f"{rng.choice(words_a).title()}_{_alnum(rng, 8)}{punct}"


def _build_from_parts(
    ex_id: str,
    bucket: str,
    parts: list[tuple[str, str | None]],
    language: str = "en",
    is_placeholder: bool = False,
    is_critical: bool = False,
) -> GoldExample:
    buf: list[str] = []
    spans: list[GoldSpan] = []
    cursor = 0
    for chunk, lbl in parts:
        if lbl is not None and chunk:
            spans.append(GoldSpan(start=cursor, end=cursor + len(chunk), label=lbl, text=chunk))
        buf.append(chunk)
        cursor += len(chunk)
    text = "".join(buf)
    return GoldExample(
        id=ex_id,
        language=language,
        bucket=bucket,
        text=text,
        spans=tuple(spans),
        has_real_secret=bool(spans),
        is_placeholder_decoy=is_placeholder and not spans,
        is_obfuscated=False,
        is_critical=is_critical,
    )


def verify_syntax(fmt: str, text: str) -> tuple[bool, str]:
    """Run real language/format parser on text to prove redaction did not break syntax."""
    try:
        if fmt == "json":
            json.loads(text)
            return True, ""
        if fmt == "yaml":
            import yaml

            parsed = yaml.safe_load(text)
            if parsed is None:
                return False, "YAML parsed to None"
            return True, ""
        if fmt == "toml":
            tomllib.loads(text)
            return True, ""
        if fmt == "python":
            ast.parse(text)
            return True, ""
        if fmt == "xml":
            import re
            # `<REDACTED_...>` placeholders contain angle brackets; substitute with XML-safe text before parsing structure
            xml_safe = re.sub(r"<REDACTED_[A-Z0-9_]+>", "REDACTED_VALUE", text)
            ET.fromstring(xml_safe)
            return True, ""
        if fmt == "ini":
            cp = configparser.ConfigParser(interpolation=None)
            cp.read_string(text)
            return True, ""
        if fmt == "code_delims":
            # Verify balanced quotes & brackets on JS/TS/Go/Rust/SQL/Shell/HCL snippets
            for op, cl in (("{", "}"), ("(", ")"), ("[", "]")):
                if text.count(op) != text.count(cl):
                    return False, f"Unbalanced {op}{cl}: {text.count(op)} vs {text.count(cl)}"
            for q in ('"', "'", "`"):
                # Count non-escaped quotes
                cnt = 0
                esc = False
                for ch in text:
                    if esc:
                        esc = False
                        continue
                    if ch == "\\":
                        esc = True
                        continue
                    if ch == q:
                        cnt += 1
                if cnt % 2 != 0:
                    return False, f"Unbalanced quote {q!r} (count={cnt})"
            return True, ""
        return True, ""
    except Exception as exc:
        return False, str(exc)


def build_syntax_code_suite(seed: int = 20261212) -> list[GoldExample]:
    """Build 240-doc locked syntax-preservation, multi-secret & hard-negative code benchmark (X8)."""
    rng = random.Random(seed)
    examples: list[GoldExample] = []
    idx = 0

    def next_id(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"x8_syn_{tag}_{idx:04d}"

    # ---- 1. JSON (24 pos: nested, compact, arrays, trailing punct, multi-secret) ----
    for i in range(24):
        pw = _pw(rng)
        tok = f"ghp_{_alnum(rng, 36)}"
        uri = f"postgresql://svc_{rng.randint(1,9)}:{_alnum(rng, 14)}@pg-prod-{rng.randint(1,5)}.internal:5432/app"
        sk = f"sk-proj-{_alnum(rng, 48)}"
        mode = i % 4
        if mode == 0:
            parts = [
                ('{\n  "service": "billing-api",\n  "database": {\n    "url": "', None),
                (uri, "DB_CONNECTION_URI"),
                ('",\n    "pool_size": 12\n  },\n  "openai_key": "', None),
                (sk, "AI_API_KEY"),
                ('"\n}', None),
            ]
        elif mode == 1:
            # Ultra-compact JSON with zero whitespace around colons/commas/braces!
            parts = [
                ('{"token":"', None),
                (tok, "DEV_CICD_TOKEN"),
                ('","password":"', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('","enabled":true}', None),
            ]
        elif mode == 2:
            # JSON array of multiple secrets
            h1 = _alnum(rng, 32, "hex")
            h2 = f"whsec_{_alnum(rng, 32)}"
            parts = [
                ('{\n  "signing_keys": [\n    "', None),
                (h1, "SIGNING_APP_SECRET"),
                ('",\n    "', None),
                (h2, "SIGNING_APP_SECRET"),
                ('"\n  ]\n}', None),
            ]
        else:
            # Password ending in `!` right before `",` (classic BPE subword merge trap!)
            bang_pw = f"cobalt-ridge-{rng.randint(100,999)}!"
            parts = [
                ('{\n  "smtp": {\n    "host": "mail.internal",\n    "password": "', None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ('",\n    "port": 587\n  }\n}', None),
            ]
        ex = _build_from_parts(next_id("json"), "syntax:json", parts, is_critical=(mode == 0))
        ok, err = verify_syntax("json", ex.text)
        assert ok, f"Invalid JSON seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 2. YAML (20 pos: K8s Secret, Docker Compose, GitHub Actions, block PEM, flow map) ----
    openssh_hdr = b"openssh-key-v1\x00\x00\x00\x00none\x00\x00\x00\x00none\x00\x00\x00\x00\x00\x00\x00\x01"
    for i in range(20):
        pw = _pw(rng)
        uri = f"redis://:{_alnum(rng, 16)}@cache.prod.internal:6379/0"
        tok = f"ghp_{_alnum(rng, 36)}"
        mode = i % 4
        if mode == 0:
            b64_uri = base64.b64encode(uri.encode()).decode()
            parts = [
                ("apiVersion: v1\nkind: Secret\nmetadata:\n  name: prod-db\ndata:\n  redis_url: ", None),
                (b64_uri, "DB_CONNECTION_URI"),
                ("\n  api_token: ", None),
                (base64.b64encode(tok.encode()).decode(), "DEV_CICD_TOKEN"),
                ("\n", None),
            ]
        elif mode == 1:
            bang_pw = f"amber-harbor-{rng.randint(100,999)}!"
            parts = [
                ('services:\n  worker:\n    image: app:latest\n    environment:\n      DB_PASS: "', None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ('"  # prod secret\n      REDIS_URL: "', None),
                (uri, "DB_CONNECTION_URI"),
                ('"\n', None),
            ]
        elif mode == 2:
            raw_b64 = base64.b64encode(openssh_hdr + bytes(rng.getrandbits(8) for _ in range(96))).decode()
            lines = "\n".join("      " + raw_b64[k : k + 64] for k in range(0, len(raw_b64), 64))
            pem = f"      -----BEGIN OPENSSH PRIVATE KEY-----\n{lines}\n      -----END OPENSSH PRIVATE KEY-----"
            parts = [("deploy:\n  ssh_key: |\n", None), (pem, "PRIVATE_KEY_MATERIAL"), ("\n  host: 10.0.1.5\n", None)]
        else:
            parts = [
                ('auth: {user: "svc", password: "', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('", token: "', None),
                (tok, "DEV_CICD_TOKEN"),
                ('"}\n', None),
            ]
        ex = _build_from_parts(next_id("yaml"), "syntax:yaml", parts, is_critical=(mode in (0, 2)))
        ok, err = verify_syntax("yaml", ex.text)
        assert ok, f"Invalid YAML seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 3. TOML (18 pos: multi-section config, inline tables, arrays, quotes) ----
    for i in range(18):
        uri = f"postgres://app_rw:{_alnum(rng, 14)}@db.prod.internal:5432/core"
        hex_sec = _alnum(rng, 32, "hex")
        bang_pw = f"velvet-spire-{rng.randint(100,999)}!"
        mode = i % 3
        if mode == 0:
            parts = [
                ('[database]\nurl = "', None),
                (uri, "DB_CONNECTION_URI"),
                ('"\npool = 8\n\n[auth]\nsecret = "', None),
                (hex_sec, "SIGNING_APP_SECRET"),
                ('"\n', None),
            ]
        elif mode == 1:
            parts = [
                ('smtp = { host = "smtp.internal", password = "', None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ('", tls = true }\n', None),
            ]
        else:
            tok = f"sk-proj-{_alnum(rng, 44)}"
            parts = [
                ('[providers]\nopenai_key = "', None),
                (tok, "AI_API_KEY"),
                ('"\nwebhook_secret = "whsec_', None),
                (_alnum(rng, 32), "SIGNING_APP_SECRET"),
                ('"\n', None),
            ]
            # Keep full whsec_ inside the span cleanly!
            wh = f"whsec_{_alnum(rng, 32)}"
            parts = [
                ('[providers]\nopenai_key = "', None),
                (tok, "AI_API_KEY"),
                ('"\nwebhook_secret = "', None),
                (wh, "SIGNING_APP_SECRET"),
                ('"\n', None),
            ]
        ex = _build_from_parts(next_id("toml"), "syntax:toml", parts, is_critical=(mode == 0))
        ok, err = verify_syntax("toml", ex.text)
        assert ok, f"Invalid TOML seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 4. Python (24 pos: dicts, kwargs, f-strings, single quotes, triple-quoted PEM, lists) ----
    for i in range(24):
        bang_pw = f"granite-orbit-{rng.randint(100,999)}!"
        tok = f"ghp_{_alnum(rng, 36)}"
        sk = f"sk-proj-{_alnum(rng, 48)}"
        hex_sec = _alnum(rng, 32, "hex")
        mode = i % 5
        if mode == 0:
            parts = [
                ('CONFIG = {\n    "db_pass": "', None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ('",\n    "token": "', None),
                (tok, "DEV_CICD_TOKEN"),
                ('",\n    "retries": 3,\n}\n', None),
            ]
        elif mode == 1:
            parts = [
                ('def connect():\n    return Client(user="svc", password="', None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ('", timeout=5)\n', None),
            ]
        elif mode == 2:
            parts = [
                ("API_KEY = '", None),
                (sk, "AI_API_KEY"),
                ("'\nSIGNING_SECRET = '", None),
                (hex_sec, "SIGNING_APP_SECRET"),
                ("'\n", None),
            ]
        elif mode == 3:
            raw_b64 = base64.b64encode(openssh_hdr + bytes(rng.getrandbits(8) for _ in range(84))).decode()
            body = "\n".join(raw_b64[k : k + 64] for k in range(0, len(raw_b64), 64))
            pem = f"-----BEGIN OPENSSH PRIVATE KEY-----\n{body}\n-----END OPENSSH PRIVATE KEY-----"
            parts = [('KEY = """', None), (pem, "PRIVATE_KEY_MATERIAL"), ('"""\n', None)]
        else:
            parts = [
                ('url = f"https://api.prod.internal/v1?token=', None),
                (hex_sec, "GENERIC_PASSWORD_SECRET"),
                ('"\nheaders = {"Authorization": "Bearer ', None),
                (tok, "DEV_CICD_TOKEN"),
                ('"}\n', None),
            ]
        ex = _build_from_parts(next_id("py"), "syntax:python", parts, is_critical=(mode == 3))
        ok, err = verify_syntax("python", ex.text)
        assert ok, f"Invalid Python seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 5. XML (12 pos: tags & attributes) ----
    for i in range(12):
        pw = f"cedar-beacon-{rng.randint(100,999)}!"
        tok = f"whsec_{_alnum(rng, 32)}"
        if i % 2 == 0:
            parts = [
                ('<config><datasource user="svc"><password>', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('</password></datasource><webhook secret="', None),
                (tok, "SIGNING_APP_SECRET"),
                ('"/></config>', None),
            ]
        else:
            uri = f"mysql://app:{_alnum(rng, 14)}@db.internal:3306/shop"
            parts = [
                ('<settings apiKey="', None),
                (tok, "SIGNING_APP_SECRET"),
                ('"><dsn>', None),
                (uri, "DB_CONNECTION_URI"),
                ("</dsn></settings>", None),
            ]
        ex = _build_from_parts(next_id("xml"), "syntax:xml", parts)
        ok, err = verify_syntax("xml", ex.text)
        assert ok, f"Invalid XML seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 6. INI / .env / .properties (14 pos) ----
    for i in range(14):
        pw = f"quartz-canyon-{rng.randint(100,999)}!"
        uri = f"http://svc_ci:{_alnum(rng, 6)}%21{_alnum(rng, 6)}%402026@proxy.corp.local:3128"
        if i % 2 == 0:
            parts = [
                ("[database]\nuser = prod_rw\npassword = ", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("\n[proxy]\nhttps_proxy = ", None),
                (uri, "DB_CONNECTION_URI"),
                ("\n", None),
            ]
        else:
            tok = f"xoxb-{rng.randint(10**11, 9*10**11)}-{rng.randint(10**12, 9*10**12)}-{_alnum(rng, 24)}"
            parts = [
                ("[slack]\nbot_token = ", None),
                (tok, "PAYMENT_SAAS_KEY"),
                ("\n[smtp]\npassword = ", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("\n", None),
            ]
        ex = _build_from_parts(next_id("ini"), "syntax:ini", parts)
        ok, err = verify_syntax("ini", ex.text)
        assert ok, f"Invalid INI seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 7. JS / TS / Go / Rust / SQL / Shell / HCL (28 pos: strict delimiter balance!) ----
    for i in range(28):
        bang_pw = f"harbor-timber-{rng.randint(100,999)}!"
        tok = f"ghp_{_alnum(rng, 36)}"
        sk = f"sk-proj-{_alnum(rng, 44)}"
        hex_sec = _alnum(rng, 32, "hex")
        uri = f"postgres://svc:{_alnum(rng, 14)}@db.prod.internal:5432/ledger"
        mode = i % 7
        if mode == 0:  # JS/TS
            parts = [
                ('const cfg = { apiKey: "', None), (sk, "AI_API_KEY"),
                ('", dbPass: "', None), (bang_pw, "GENERIC_PASSWORD_SECRET"), ('" };', None),
            ]
        elif mode == 1:  # Go
            parts = [
                ('token := "', None), (tok, "DEV_CICD_TOKEN"),
                ('"\ndsn := "', None), (uri, "DB_CONNECTION_URI"), ('"', None),
            ]
        elif mode == 2:  # Rust
            parts = [
                ('let secret = "', None), (hex_sec, "SIGNING_APP_SECRET"),
                ('";\nlet pass = "', None), (bang_pw, "GENERIC_PASSWORD_SECRET"), ('";', None),
            ]
        elif mode == 3:  # SQL
            parts = [
                ("INSERT INTO svc_creds (name, password, token) VALUES ('worker', '", None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ("', '", None), (tok, "DEV_CICD_TOKEN"), ("');", None),
            ]
        elif mode == 4:  # Shell multi-repeat
            parts = [
                ('export API_SECRET="', None), (hex_sec, "GENERIC_PASSWORD_SECRET"),
                ('" && curl -H "X-Key: ', None), (hex_sec, "GENERIC_PASSWORD_SECRET"),
                ('" https://api.internal', None),
            ]
        elif mode == 5:  # Terraform HCL
            parts = [
                ('resource "aws_db_instance" "prod" {\n  password = "', None),
                (bang_pw, "GENERIC_PASSWORD_SECRET"),
                ('"\n  username = "admin"\n}', None),
            ]
        else:  # Dockerfile / curl URL-encoded
            parts = [
                ('ENV DATABASE_URL="', None), (uri, "DB_CONNECTION_URI"),
                ('"\nENV WEBHOOK_SECRET="whsec_', None),
            ]
            wh = f"whsec_{_alnum(rng, 32)}"
            parts = [
                ('ENV DATABASE_URL="', None), (uri, "DB_CONNECTION_URI"),
                ('"\nENV WEBHOOK_SECRET="', None), (wh, "SIGNING_APP_SECRET"), ('"', None),
            ]
        ex = _build_from_parts(next_id("code"), "syntax:code_delims", parts)
        ok, err = verify_syntax("code_delims", ex.text)
        assert ok, f"Invalid code_delims seed: {err}\n{ex.text}"
        examples.append(ex)

    # ---- 8. 100 BRUTAL REAL-WORLD CODE HARD NEGATIVES (MUST BE 0% FPR!) ----
    hard_negs: list[tuple[str, str]] = []
    for i in range(100):
        mode = i % 10
        if mode == 0:  # package-lock.json sha512 integrity
            b64_512 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(64))).decode()
            txt = f'{{\n  "version": "4.17.21",\n  "resolved": "https://registry.npmjs.org/lodash/-/lodash-4.17.21.tgz",\n  "integrity": "sha512-{b64_512}"\n}}'
            hard_negs.append(("hardneg:npm_lock", txt))
        elif mode == 1:  # Cargo.lock checksum + go.sum h1
            sha256 = _alnum(rng, 64, "hex")
            b64_32 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(32))).decode()
            txt = f'[[package]]\nname = "serde"\nversion = "1.0.215"\nchecksum = "{sha256}"\n# go.sum: github.com/pkg/errors v0.9.1 h1:{b64_32}'
            hard_negs.append(("hardneg:cargo_gosum", txt))
        elif mode == 2:  # DNA / protein / ALL-CAPS English / long camelCase
            dna = "".join(rng.choice("ACGT-") for _ in range(72))
            phrases = [
                "TODAYINASIAASACKOFRICEFELLOVER",
                "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG",
                "MAXIMUMNUMBEROFCONCURRENTCONNECTIONS",
                "CONFIGURATIONVALIDATIONFAILEDATSTARTUP",
            ]
            txt = f'const SEQUENCE = "{dna}";\nconst BANNER = "{phrases[i % len(phrases)]}";\nconst blob = "partOfAlongUnrelatedCamelCaseIdentifierName{rng.randint(100,999)}";'
            hard_negs.append(("hardneg:dna_caps", txt))
        elif mode == 3:  # Docker digest + Git SHA + UUID + OTel trace ID
            sha256 = _alnum(rng, 64, "hex")
            gitsha = _alnum(rng, 40, "hex")
            trace = _alnum(rng, 32, "hex")
            txt = f'FROM python:3.12-slim@sha256:{sha256}\nLABEL git_commit="{gitsha}" trace_id="{trace}"'
            hard_negs.append(("hardneg:digests_ids", txt))
        elif mode == 4:  # Base64 app state / pagination cursor / SVG data URI
            state = base64.b64encode(f'{{"page":{i+1},"theme":"dark","locale":"en-US"}}'.encode()).decode()
            svg = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><circle cx="8" cy="8" r="7"/></svg>').decode()
            txt = f'PAGINATION_CURSOR={state}\nICON_SRC="data:image/svg+xml;base64,{svg}"'
            hard_negs.append(("hardneg:base64_state", txt))
        elif mode == 5:  # Password verifier hashes (bcrypt, argon2id, pbkdf2, SSHA)
            salt = _alnum(rng, 22)
            digest = _alnum(rng, 31)
            variants = [
                f'"password_hash": "$2b$12${salt}{digest}"',
                f'"password": "$argon2id$v=19$m=65536,t=3,p=4${_alnum(rng, 22)}${_alnum(rng, 43)}"',
                f'"password": "pbkdf2_sha256$600000${_alnum(rng, 16)}${base64.b64encode(bytes(rng.getrandbits(8) for _ in range(32))).decode()}"',
                f'userPassword: "{{SSHA}}{base64.b64encode(bytes(rng.getrandbits(8) for _ in range(24))).decode()}"',
            ]
            hard_negs.append(("hardneg:pw_verifier", variants[i % len(variants)]))
        elif mode == 6:  # Env-var & config templates (process.env, os.environ, ${VAR}, {{ var }})
            variants = [
                'const key = process.env.OPENAI_API_KEY;\nconst db = process.env["DATABASE_URL"];',
                'db_pass = os.environ["DB_PASSWORD"]\nredis_url = f"redis://:{os.getenv(\'REDIS_PASS\')}@cache:6379/0"',
                'DATABASE_URL=postgres://alice:${DB_PASSWORD}@db.internal:5432/app\nAPI_KEY=${API_KEY}',
                'password: "{{ vault_db_password }}"\napi_token: "{{ secrets.GITHUB_TOKEN }}"',
            ]
            hard_negs.append(("hardneg:templates", variants[i % len(variants)]))
        elif mode == 7:  # Public keys, X.509 certs, SSH public keys, redacted PEM stubs
            pub = base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519" + bytes(rng.getrandbits(8) for _ in range(36))).decode()
            cert_body = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(96))).decode()
            variants = [
                f"ssh-ed25519 {pub} ci-bot@build.example.org",
                f"-----BEGIN PUBLIC KEY-----\n{cert_body[:64]}\n{cert_body[64:]}\n-----END PUBLIC KEY-----",
                f"-----BEGIN CERTIFICATE-----\n{cert_body[:64]}\n{cert_body[64:]}\n-----END CERTIFICATE-----",
                "-----BEGIN OPENSSH PRIVATE KEY-----\n<REDACTED_KEY_PLACEHOLDER>\n-----END OPENSSH PRIVATE KEY-----",
            ]
            hard_negs.append(("hardneg:public_crypto", variants[i % len(variants)]))
        elif mode == 8:  # Publishable keys, test cards, example/dummy tokens, SRI hash
            sri = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(48))).decode()
            variants = [
                f'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ{rng.randint(10,99)}");',
                "Stripe sandbox card: 4242-4242-4242-4242 or spaced 4 2 4 2 - 4 2 4 2 - 4 2 4 2 - 4 2 4 2 (safe for CI).",
                f'<script src="https://cdn.example.com/app.js" integrity="sha384-{sri}" crossorigin="anonymous"></script>',
                "DATABASE_URL=postgres://demo:demo@db.example.com:5432/sample\nAPI_KEY=sk-proj-EXAMPLE_PLACEHOLDER_DO_NOT_USE",
            ]
            hard_negs.append(("hardneg:public_or_dummy", variants[i % len(variants)]))
        else:  # Clean enterprise PII/support text (non-secret names, dates, IPs, addresses, amounts)
            txt = (
                f"Ticket #{rng.randint(10000,99999)}: Customer Elena Vance scheduled a consultation for "
                f"2026-09-14T10:30:00Z at 442 Oak Avenue, Suite {rng.randint(100,999)}. "
                f"Reference ID {rng.randint(100000,999999)}, server IP 192.0.2.{rng.randint(1,250)}, invoice $420.00."
            )
            hard_negs.append(("hardneg:clean_enterprise", txt))

    for bkt, txt in hard_negs:
        examples.append(_build_from_parts(next_id("neg"), bkt, [(txt, None)], is_placeholder=True))

    return examples


def build_all_extended_suites(root: Path) -> None:
    from datasets import load_dataset

    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # X5: CobuildX-AI/CredDetX official `test` split (stratified 600 docs)
    # ------------------------------------------------------------------
    cdx_test = load_dataset("CobuildX-AI/CredDetX", split="test")
    # Lock ALL 2,425 CredDetX test doc hashes so training can NEVER leak any row from test!
    all_cdx_test_hashes = sorted({_doc_hash(r["text"]) for r in cdx_test})
    (eval_dir / "creddetx_test_lock_hashes.txt").write_text("\n".join(all_cdx_test_hashes) + "\n", encoding="utf-8")

    rng_x5 = random.Random(20260505)
    pos_by_ctx: dict[str, list[dict[str, Any]]] = defaultdict(list)
    negs_cdx: list[dict[str, Any]] = []
    for r in cdx_test:
        if r["spans"]:
            pos_by_ctx[r["meta"]["context_type"]].append(r)
        else:
            negs_cdx.append(r)

    chosen_pos: list[dict[str, Any]] = []
    per_ctx = 50  # 6 context_types * 50 = 300 positives
    for ctx in sorted(pos_by_ctx.keys()):
        bucket_rows = list(pos_by_ctx[ctx])
        rng_x5.shuffle(bucket_rows)
        chosen_pos.extend(bucket_rows[:per_ctx])
    rng_x5.shuffle(negs_cdx)
    chosen_neg = negs_cdx[:300]

    x5_examples: list[GoldExample] = []
    for r in chosen_pos + chosen_neg:
        text = r["text"]
        spans = tuple(
            GoldSpan(
                start=int(sp["start"]),
                end=int(sp["end"]),
                label=_CDX_LABEL_MAP.get(sp["label"], "GENERIC_PASSWORD_SECRET"),
                text=text[int(sp["start"]) : int(sp["end"])],
            )
            for sp in r["spans"]
            if 0 <= int(sp["start"]) < int(sp["end"]) <= len(text)
        )
        ctx = r["meta"]["context_type"]
        x5_examples.append(
            GoldExample(
                id=f"x5_{r['id']}",
                language="en",
                bucket=f"cdx:{ctx}" if spans else f"cdx_neg:{ctx}",
                text=text,
                spans=spans,
                has_real_secret=bool(spans),
                is_placeholder_decoy=not bool(spans),
                is_obfuscated=False,
                is_critical=any(s.label in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI") for s in spans),
            )
        )
    _save_jsonl(x5_examples, eval_dir / "blind_x5_creddetx_test.jsonl")
    print(f"[X5 CredDetX] Saved {len(x5_examples)} locked test docs (pos={len(chosen_pos)}, neg={len(chosen_neg)}) + locked {len(all_cdx_test_hashes)} total test hashes.")

    # ------------------------------------------------------------------
    # X6: nekomimi-llc/egemma-pii-secrets-synthetic (`secrets_in_context` official `test`)
    # ------------------------------------------------------------------
    eg_sec_test = load_dataset("nekomimi-llc/egemma-pii-secrets-synthetic", "secrets_in_context", split="test")
    x6_examples: list[GoldExample] = []
    for idx_i, r in enumerate(eg_sec_test):
        text = r["text"]
        spans = tuple(
            GoldSpan(
                start=int(sp["start"]),
                end=int(sp["end"]),
                label="GENERIC_PASSWORD_SECRET",
                text=text[int(sp["start"]) : int(sp["end"])],
            )
            for sp in r["spans"]
            if 0 <= int(sp["start"]) < int(sp["end"]) <= len(text)
        )
        x6_examples.append(
            GoldExample(
                id=f"x6_egsec_{idx_i:04d}",
                language="en",
                bucket=f"egsec:{r['theme'][:28]}" if spans else "egsec_neg",
                text=text,
                spans=spans,
                has_real_secret=bool(spans),
                is_placeholder_decoy=not bool(spans),
                is_obfuscated=False,
                is_critical=False,
            )
        )
    _save_jsonl(x6_examples, eval_dir / "blind_x6_egemma_secrets.jsonl")
    print(f"[X6 egemma secrets_in_context] Saved {len(x6_examples)} locked test docs (pos={sum(e.has_real_secret for e in x6_examples)}).")

    # ------------------------------------------------------------------
    # X7: nekomimi-llc/egemma-pii-secrets-synthetic (`llm_lookalikes` deterministic 20% holdout = 460 docs)
    # ------------------------------------------------------------------
    eg_look = load_dataset("nekomimi-llc/egemma-pii-secrets-synthetic", "llm_lookalikes", split="train")
    rng_x7 = random.Random(20260707)
    by_shape_pos: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    by_shape_neg: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx_i, r in enumerate(eg_look):
        if r["secrets"]:
            by_shape_pos[r["shape"]].append((idx_i, r))
        else:
            by_shape_neg[r["shape"]].append((idx_i, r))

    x7_rows: list[tuple[int, dict[str, Any]]] = []
    for shape in sorted(set(by_shape_pos.keys()) | set(by_shape_neg.keys())):
        ps = list(by_shape_pos[shape])
        ns = list(by_shape_neg[shape])
        rng_x7.shuffle(ps)
        rng_x7.shuffle(ns)
        x7_rows.extend(ps[:29])  # 8 * 29 = ~230 pos
        x7_rows.extend(ns[:29])  # 8 * 29 = ~230 neg

    x7_examples: list[GoldExample] = []
    for idx_i, r in x7_rows:
        text = r["text"]
        spans = tuple(
            GoldSpan(
                start=int(sp["start"]),
                end=int(sp["end"]),
                label=_EGEMMA_TYPE_MAP.get(str(sp.get("type", "")).lower(), "GENERIC_PASSWORD_SECRET"),
                text=text[int(sp["start"]) : int(sp["end"])],
            )
            for sp in r["secrets"]
            if 0 <= int(sp["start"]) < int(sp["end"]) <= len(text)
        )
        x7_examples.append(
            GoldExample(
                id=f"x7_look_{idx_i:04d}",
                language="en",
                bucket="lookalike_pos" if spans else "benign_hard_negative",
                text=text,
                spans=spans,
                has_real_secret=bool(spans),
                is_placeholder_decoy=not bool(spans),
                is_obfuscated=False,
                is_critical=any(s.label in ("PRIVATE_KEY_MATERIAL", "DB_CONNECTION_URI", "CLOUD_KEY") for s in spans),
            )
        )
    _save_jsonl(x7_examples, eval_dir / "blind_x7_lookalikes.jsonl")
    print(f"[X7 egemma llm_lookalikes] Saved {len(x7_examples)} locked test docs (pos={sum(e.has_real_secret for e in x7_examples)}, neg={sum(not e.has_real_secret for e in x7_examples)}).")

    # ------------------------------------------------------------------
    # X8: Locked Syntax-Preserving Code & Hard-Negative Suite (240 docs)
    # ------------------------------------------------------------------
    x8_examples = build_syntax_code_suite()
    _save_jsonl(x8_examples, eval_dir / "syntax_code_eval.jsonl")
    print(f"[X8 Syntax Code] Saved {len(x8_examples)} locked code/config docs (pos={sum(e.has_real_secret for e in x8_examples)}, neg={sum(not e.has_real_secret for e in x8_examples)}).")

    # ------------------------------------------------------------------
    # Tracked SHA-256 Suite Integrity Manifest (`eval/suite_manifest.json`)
    # ------------------------------------------------------------------
    suite_files = sorted(p for p in eval_dir.glob("*.jsonl") if not p.name.endswith("_raw_dump.jsonl"))
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "suites": {},
    }
    for p in suite_files:
        n_rows = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        manifest["suites"][p.name] = {
            "rows": n_rows,
            "sha256": _sha256_file(p),
        }
    (eval_dir / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Manifest] Wrote eval/suite_manifest.json covering {len(manifest['suites'])} locked eval suites.")


if __name__ == "__main__":
    build_all_extended_suites(Path(__file__).resolve().parents[1])

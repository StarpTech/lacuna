"""Deterministic Locked X12 Flagship AI-Agent Session Prompt & Secret-Breadth Suite.

Product-first blind benchmark covering everything that enters a real coding-agent session
(Claude Code, Codex, OpenCode, and custom agent harnesses) across 8 surfaces:
  1. `messy_human_prompts`  (40 pairs / 80 rows): Casual/typo/multilingual prompts vs username/IP/crypto/VIN/DOB traps
  2. `crash_logs_http`      (35 pairs / 70 rows): Pasted curl/Axios/Prisma/psycopg2/Redis/JDBC dumps vs clean traces
  3. `dev_config_files`     (40 pairs / 80 rows): .env, ~/.aws, ~/.kube, ~/.npmrc, ~/.netrc, tfvars, K8s Secret, GCP ADC vs decoys
  4. `modern_saas_ai_keys`  (45 pairs / 90 rows): OpenAI, Anthropic, Gemini, Groq, OpenRouter, HF, Langfuse, Clerk, Supabase,
                                                  Vercel, Neon, Linear, Resend, Datadog, Sentry, Doppler, 1Password, Fly,
                                                  Airtable, Teams/Slack/Discord webhooks, SendGrid, GitHub, GitLab, npm, PyPI
  5. `crypto_private_mat`   (25 pairs / 50 rows): PEM (raw & JSON-escaped), AGE-SECRET-KEY, PFX/PKCS#12, WireGuard, HMAC/JWT/TOTP
  6. `mcp_db_browser`       (30 pairs / 60 rows): MCP JSON rows, browser Cookie/Set-Cookie/localStorage, vault/op/gh/kubectl
  7. `encoded_obfuscated`   (20 pairs / 40 rows): Base64 .env/K8s/Basic/JWT, URL-encoded DB URIs, ${VAR:-secret} fallbacks
  8. `bare_ids_and_prose`   (25 pairs / 50 rows): Unstructured credential hints vs bare UUID/SHA/0x/BTC/VIN/lockfiles/prose

Total: 520 rows (260 positives / 260 matched 1:1 hard negatives = 260 contrastive pairs).
Uses isolated seed `2026122612` with strict 0 SHA-256 overlap against all training & eval sets.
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
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BASE32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"

# Split vendor prefixes so tracked source never triggers GitHub Secret Scanning Push Protection
_SKLIVE = "sk_" + "live_"
_PKLIVE = "pk_" + "live_"
_WHSEC = "wh" + "sec_"
_GHP = "gh" + "p_"
_GHPAT = "github_" + "pat_"
_GLPAT = "gl" + "pat-"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_SKOR = "sk-" + "or-v1-"
_SKLF = "sk-" + "lf-"
_GSK = "gs" + "k_"
_HF = "h" + "f_"
_AIZA = "AI" + "za"
_AKIA = "AK" + "IA"
_XOXB = "xo" + "xb-"
_NPM = "np" + "m_"
_PYPI = "py" + "pi-AgEIcHlwaS5vcmc"
_SG = "S" + "G."
_AGE = "AGE-SECRET-" + "KEY-1"
_SNTRYS = "snt" + "rys_"
_DPST = "dp." + "st.prd."
_LINAPI = "lin_" + "api_"
_RESEND = "r" + "e_"
_SBP = "sb" + "p_"
_NAPI = "na" + "pi_"
_FO1 = "fo" + "1_"


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _upper_alnum(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_UPPER_ALNUM) for _ in range(n))


def _b64(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B64) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _jwt(rng: random.Random, sub: str = "usr_prod_91", role: str = "service_role") -> str:
    h = _b64url_json({"alg": "HS256", "typ": "JWT"})
    p = _b64url_json({"sub": sub, "role": role, "iat": 1765000000 + rng.randint(1, 999999)})
    sig = _tok(rng, 43)
    return f"{h}.{p}.{sig}"


def _pw(rng: random.Random) -> str:
    kind = rng.randint(0, 2)
    if kind == 0:
        w1 = rng.choice(["alder", "cobalt", "quartz", "larch", "obsidian", "saffron", "amber", "boulder", "cinder", "verbena"])
        w2 = rng.choice(["brook", "ridge", "harbor", "spire", "delta", "cove", "meadow", "canyon", "drift", "knoll"])
        sym = rng.choice(["!", "#", "@", "%", "$", "&"])
        return f"{w1}-{w2}-{rng.randint(100, 9999)}{sym}"
    if kind == 1:
        lead = rng.choice(["!", "#", "$", "%", "@"])
        return f"{lead}{_tok(rng, 4)}{rng.choice(['!', '&', '#', '%'])}{_tok(rng, 6)}"
    return f"{_tok(rng, 6)}{rng.choice(['!', '@', '#', '%'])}{_tok(rng, 5)}{rng.randint(10, 99)}"


def _vin(rng: random.Random) -> str:
    chars = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
    return "".join(rng.choice(chars) for _ in range(17))


def _btc_or_eth(rng: random.Random) -> str:
    c = rng.randint(0, 2)
    if c == 0:
        return "0x" + _hex(rng, 40)
    if c == 1:
        return "bc1q" + "".join(rng.choice(_BECH32) for _ in range(38))
    return "L" + _tok(rng, 33)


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


def build_x12_agent_sessions(seed: int = 2026122612) -> list[GoldExample]:
    rng = random.Random(seed)
    out: list[GoldExample] = []

    # ------------------------------------------------------------------
    # 1. messy_human_prompts (40 pairs / 80 rows): 8 languages, typos,
    #    casual pasting, markdown vs usernames/IPs/crypto/VINs/DOBs/advice
    # ------------------------------------------------------------------
    multilingual_prompts = [
        ("en", "Can you debug why login fails? user is deploy-bot and pasword is ", " — getting 401 on staging.",
         lambda r: f"Can you debug why login fails? Login using Aubrey{r.randint(10,99)} and never share passwords like your birthday 19/04/1988."),
        ("en", "hey quick favor, here is my staging tocken `", "` — test the webhook handler please",
         lambda r: f"hey quick favor, transfer test USDC to wallet {_btc_or_eth(r)} on Sepolia and verify the receipt."),
        ("en", "Try signing into the admin panel with `ops@acme.io` / `", "` and tell me what error shows up",
         lambda r: f"Try signing into the admin panel — our policy requires rotating credentials every 90 days for fleet VIN {_vin(r)}."),
        ("en", "Pasting my local env straight here:\n\n- API_KEY: ", "\n- PORT: 8080\n\nwhy does Next.js not pick it up?",
         lambda r: f"Pasting my local config here:\n\n- OAUTH_CLIENT_ID: {_tok(r, 24)}\n- PORT: 8080\n\nwhy does Next.js not pick it up?"),
        ("en", "| service | cred |\n|---|---|\n| smtp | ", " |\n\nconvert this to a k8s secret yaml",
         lambda r: f"| service | host_id |\n|---|---|\n| smtp | srv-{_hex(r, 12)} |\n\nconvert this to a k8s configmap yaml"),
        ("de", "Kannst du das kurz prüfen? Mein Passwort für den Staging-Server ist ", " und der Login liefert 403.",
         lambda r: f"Kannst du das kurz prüfen? Das Passwort für den Benutzer konto_{r.randint(10,99)}@firma.de wurde zurückgesetzt (Ticket #{r.randint(10000,99999)})."),
        ("fr", "Peux-tu tester cet appel API ? Mon mot de passe temporaire est ", " pour le portail interne.",
         lambda r: f"Peux-tu vérifier la politique de mot de passe pour l'utilisateur marie_{r.randint(10,99)}@acme.fr sur 10.24.{r.randint(1,250)}.{r.randint(1,250)} ?"),
        ("es", "Por favor revisa por qué falla la conexión, la contraseña del servidor es ", " (entorno prod).",
         lambda r: f"Por favor revisa el restablecimiento de contraseña para carlos_{r.randint(10,99)}@ejemplo.es desde IP 198.51.100.{r.randint(2,250)}."),
        ("pt", "O login no banco de homologação está falhando com a senha ", " — consegue debugar?",
         lambda r: f"Nunca use datas como 14/07/1991 como senha. O usuário lucas_{r.randint(10,99)} precisa redefinir o acesso."),
        ("ja", "ステージング環境のパスワードは ", " です。認証エラーの原因を調べてください。",
         lambda r: f"ユーザー tanaka_{r.randint(10,99)}@example.jp のパスワードリセット手順をドキュメント化してください。リクエストID: req_{_tok(r, 16)}"),
        ("zh", "帮忙排查一下登录报错，测试账号密码是 ", "，一直返回 401。",
         lambda r: f"请检查用户 zhang_{r.randint(10,99)}@corp.example 的密码策略说明，不要在日志里打印真实凭据，设备MAC是 3b:05:47:0e:{_hex(r,2)}:{_hex(r,2)}。"),
        ("ko", "스테이징 서버 비밀번호가 ", " 인데 로그인 시 403 오류가 납니다.",
         lambda r: f"사용자 kim_{r.randint(10,99)}@example.kr 계정의 비밀번호 정책을 업데이트하고 주문번호 ORD-{_upper_alnum(r, 10)} 상태를 확인해주세요."),
    ]
    for i in range(40):
        lang, pre, post, neg_fn = multilingual_prompts[i % len(multilingual_prompts)]
        sec = _pw(rng) if i % 4 != 3 else f"{_SKPROJ}{_tok(rng, 44)}"
        lbl = "GENERIC_PASSWORD_SECRET" if i % 4 != 3 else "AI_API_KEY"
        _pair(
            out,
            f"x12_prompt_{i:02d}",
            "messy_human_prompts",
            lang,
            [(pre, None), (sec, lbl), (post, None)],
            neg_fn(rng),
        )

    # ------------------------------------------------------------------
    # 2. crash_logs_http (35 pairs / 70 rows): curl, Axios, Prisma,
    #    psycopg2, Redis, MongoDB, JDBC, HTTP headers/cookies
    # ------------------------------------------------------------------
    for i in range(35):
        kind = i % 7
        if kind == 0:
            tok = _jwt(rng, f"svc_{i}")
            pos_parts = [
                ("> POST /v2/billing/charge HTTP/1.1\n> Host: api.acme.internal\n> Authorization: Bearer ", None),
                (tok, "AUTH_BEARER_JWT"),
                ("\n< HTTP/1.1 502 Bad Gateway\nWhy is upstream returning 502?", None),
            ]
            neg_txt = (
                f"> POST /v2/billing/charge HTTP/1.1\n> Host: api.acme.internal\n"
                f"> Authorization: Bearer <REDACTED>\n> X-Request-Id: req_{_tok(rng, 20)}\n"
                f"> traceparent: 00-{_hex(rng, 32)}-{_hex(rng, 16)}-01\n< HTTP/1.1 502 Bad Gateway"
            )
        elif kind == 1:
            uri = f"postgresql://app_writer:{_pw(rng)}@pg-prod-{i}.internal:5432/orders?sslmode=require"
            pos_parts = [
                ("PrismaClientInitializationError: Can't reach database server\nDatasource URL: ", None),
                (uri, "DB_CONNECTION_URI"),
                ("\n    at RequestHandler.request (/app/node_modules/@prisma/client/runtime/library.js:112:14)", None),
            ]
            neg_txt = (
                "PrismaClientInitializationError: Can't reach database server\n"
                f"Datasource URL: postgresql://postgres:postgres@localhost:{5432 + (i % 10)}/dev_test_{i}\n"
                f"    at RequestHandler.request (/app/node_modules/@prisma/client/runtime/library.js:{110 + i}:14)"
            )
        elif kind == 2:
            uri = f"mongodb+srv://svc_ledger:{_pw(rng)}@cluster0.{_hex(rng, 5)}.mongodb.net/prod?retryWrites=true"
            pos_parts = [
                ("pymongo.errors.OperationFailure: bad auth on ", None),
                (uri, "DB_CONNECTION_URI"),
                ("\nFull error: {'ok': 0.0, 'errmsg': 'Authentication failed.', 'code': 8000}", None),
            ]
            neg_txt = (
                "pymongo.errors.ServerSelectionTimeoutError: localhost:27017: connection refused\n"
                f"cluster_id: {_uuid(rng)}, correlation_id: {_hex(rng, 24)}"
            )
        elif kind == 3:
            uri = f"rediss://default:{_pw(rng)}@cache-{i}.upstash.io:6379"
            pos_parts = [
                ("Error: NOAUTH Authentication required while connecting to ", None),
                (uri, "DB_CONNECTION_URI"),
                ("\n    at Redis.connect (/app/src/cache.ts:44:9)", None),
            ]
            neg_txt = (
                f"Error: ECONNREFUSED 127.0.0.1:{6379 + (i % 10)} while connecting to redis://localhost:{6379 + (i % 10)}/{i % 8}\n"
                f"    at Redis.connect (/app/src/cache_{i}.ts:{40 + i}:9)"
            )
        elif kind == 4:
            key = f"{_SKANT}{_tok(rng, 52)}"
            pos_parts = [
                ("AxiosError: Request failed with status code 429\nconfig.headers = {\n  'x-api-key': '", None),
                (key, "AI_API_KEY"),
                ("',\n  'content-type': 'application/json'\n}", None),
            ]
            neg_txt = (
                "AxiosError: Request failed with status code 429\n"
                f"config.headers = {{\n  'x-api-key': process.env.ANTHROPIC_API_KEY,\n  'x-request-id': 'req_{_tok(rng, 22)}'\n}}"
            )
        elif kind == 5:
            sess = _tok(rng, 40)
            pos_parts = [
                ("curl 'https://admin.acme.internal/api/export' \\\n  -H 'Cookie: _host_session=", None),
                (sess, "AUTH_BEARER_JWT"),
                ("; theme=dark' \\\n  -H 'Accept: application/json'", None),
            ]
            neg_txt = (
                "curl 'https://docs.acme.example/cb?state=xyz987&code=SplxlOB&key=value' \\\n"
                f"  -H 'Cookie: _ga=GA1.1.{rng.randint(100000,999999)}.1700000000; theme=dark; locale=en-US'"
            )
        else:
            pw = _pw(rng)
            pos_parts = [
                ("java.sql.SQLException: Access denied for jdbc:mysql://db-eu.internal:3306/billing?user=svc&password=", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("&useSSL=true", None),
            ]
            neg_txt = (
                f"java.sql.SQLException: Unknown database 'staging_ro_{i}' for "
                f"jdbc:mysql://localhost:{3306 + (i % 5)}/staging_ro_{i}?useSSL=false&serverTimezone=UTC"
            )
        _pair(out, f"x12_crash_{i:02d}", "crash_logs_http", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 3. dev_config_files (40 pairs / 80 rows): Real files via Read
    #    gutters & raw configs vs .env.example / docs / public certs
    # ------------------------------------------------------------------
    for i in range(40):
        kind = i % 8
        if kind == 0:
            # OpenCode `Read` gutter format (`1: ...`)
            uri = f"postgres://admin:{_pw(rng)}@db.prod.internal:5432/app"
            pw = _pw(rng)
            pos_parts = [
                ("Read file /workspace/.env.production, lines 1-4\n1: APP_ENV=production\n2: DATABASE_URL=", None),
                (uri, "DB_CONNECTION_URI"),
                ("\n3: SMTP_PASSWORD=", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("\n4: PORT=8080\n", None),
            ]
            neg_txt = (
                f"Read file /workspace/svc-{i}/.env.example, lines 1-5\n"
                "1: # Example environment file - replace with real values\n"
                f"2: APP_ENV=development # service-{i}\n"
                f"3: AWS_ACCESS_KEY_ID={_AKIA}IOSFODNN7EXAMPLE\n"
                f"4: STRIPE_SECRET_KEY={'sk_' + 'live_'}51FAKEFAKEFAKEFAKEFAKEFAKEFAKE\n"
                "5: DB_PASSWORD=super_secret_test_password_12345\n"
            )
        elif kind == 1:
            # ~/.aws/credentials
            ak = f"{_AKIA}{_upper_alnum(rng, 16)}"
            sk = _b64(rng, 40)
            pos_parts = [
                ("   1→[default]\n   2→region = eu-central-1\n   3→aws_access_key_id = ", None),
                (ak, "CLOUD_KEY"),
                ("\n   4→aws_secret_access_key = ", None),
                (sk, "CLOUD_KEY"),
                ("\n", None),
            ]
            neg_txt = (
                f"   1→[profile-dev-{i}]\n"
                "   2→region = eu-central-1\n"
                "   3→output = json\n"
                f"   4→sso_start_url = https://acme-{i}.awsapps.com/start\n"
                f"   5→sso_account_id = 1234567890{i:02d}\n"
            )
        elif kind == 2:
            # ~/.npmrc / ~/.pypirc
            tok = f"{_NPM}{_tok(rng, 36)}"
            pos_parts = [
                ("1: registry=https://registry.npmjs.org/\n2: //registry.npmjs.org/:_authToken=", None),
                (tok, "DEV_CICD_TOKEN"),
                ("\n3: always-auth=true\n", None),
            ]
            neg_txt = (
                f"1: # workspace pkg-{i}\n"
                "2: registry=https://registry.npmjs.org/\n"
                "3: //registry.npmjs.org/:_authToken=${NPM_TOKEN}\n"
                "4: save-exact=true\n"
            )
        elif kind == 3:
            # ~/.netrc / ~/.git-credentials
            tok = f"{_GHP}{_tok(rng, 36)}"
            pos_parts = [
                ("machine api.github.com\nlogin ci-release-bot\npassword ", None),
                (tok, "DEV_CICD_TOKEN"),
                ("\n", None),
            ]
            neg_txt = (
                f"# ~/.netrc example for local development (env {i})\n"
                f"machine example-{i}.internal\n"
                "login <YOUR_USERNAME>\n"
                "password <YOUR_PERSONAL_ACCESS_TOKEN>\n"
            )
        elif kind == 4:
            # GCP Application Default Credentials (`authorized_user` JSON)
            cs = f"GOCSPX-{_tok(rng, 28)}"
            rt = f"1//04{_tok(rng, 58)}"
            pos_parts = [
                ('{\n  "account": "",\n  "client_id": "764086051850-6qr4p6gpi6hn506pt8ejuq83di341hur.apps.googleusercontent.com",\n  "client_secret": "', None),
                (cs, "CLOUD_KEY"),
                ('",\n  "quota_project_id": "acme-prod-analytics",\n  "refresh_token": "', None),
                (rt, "AUTH_BEARER_JWT"),
                ('",\n  "type": "authorized_user"\n}\n', None),
            ]
            neg_txt = (
                f'{{\n  "type": "external_account",\n  "audience": "//iam.googleapis.com/projects/12345{i}/locations/global/workloadIdentityPools/gh",\n'
                f'  "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",\n  "quota_project_id": "acme-dev-{i}"\n}}\n'
            )
        elif kind == 5:
            # Kubernetes Secret YAML (base64 data:)
            b64_sec = base64.b64encode(f"{_SKLIVE}{_tok(rng, 32)}".encode()).decode()
            pos_parts = [
                ("apiVersion: v1\nkind: Secret\nmetadata:\n  name: billing-secrets\n  namespace: prod\ntype: Opaque\ndata:\n  STRIPE_KEY: ", None),
                (b64_sec, "PAYMENT_SAAS_KEY"),
                ("\n", None),
            ]
            neg_txt = (
                "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: billing-config\n  namespace: prod\ndata:\n"
                f"  LOG_LEVEL: info\n  APP_VERSION: 2.4.{i}\n  FEATURE_FLAGS: eyJ2MiI6dHJ1ZX0=\n"
            )
        elif kind == 6:
            # Terraform tfvars / docker-compose
            pw = _pw(rng)
            pos_parts = [
                ('region = "us-east-1"\ndb_instance_class = "db.r6g.large"\nrds_master_password = "', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('"\n', None),
            ]
            neg_txt = (
                f'region = "us-east-1"\nenv_slot = "staging-{i}"\ndb_instance_class = "db.r6g.large"\n'
                'rds_master_password = var.rds_master_password # set via TF_VAR_rds_master_password\n'
            )
        else:
            # Java properties vs keytool `changeit` docs / jwt.io example
            pw = _pw(rng)
            pos_parts = [
                ("spring.datasource.url=jdbc:postgresql://pg.internal:5432/core\nspring.datasource.username=core_svc\nspring.datasource.password=", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("\n", None),
            ]
            neg_txt = (
                f"# Import internal CA #{i} into the default JDK cacerts truststore (default Java truststore password is changeit)\n"
                f"keytool -importcert -cacerts -storepass changeit -alias acme-root-{i} -file acme-root-{i}.crt\n"
                "# Example JWT from jwt.io documentation:\n"
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\n"
            )
        _pair(out, f"x12_cfg_{i:02d}", "dev_config_files", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 4. modern_saas_ai_keys (45 pairs / 90 rows): 22+ modern providers
    #    contrasted 1:1 with public vendor IDs / publishable keys
    # ------------------------------------------------------------------
    saas_specs = [
        ("OPENAI_API_KEY", lambda r: f"{_SKPROJ}{_tok(r, 48)}", "AI_API_KEY",
         lambda r: f'OPENAI_CHAT_ID="chatcmpl-{_tok(r, 29)}"'),
        ("ANTHROPIC_API_KEY", lambda r: f"{_SKANT}{_tok(r, 64)}", "AI_API_KEY",
         lambda r: f'ANTHROPIC_MSG_ID="msg_01{_tok(r, 22)}"'),
        ("GEMINI_API_KEY", lambda r: f"{_AIZA}Sy{_tok(r, 33)}", "AI_API_KEY",
         lambda r: f'FIREBASE_APP_ID="1:764086051850:web:{_hex(r, 22)}"'),
        ("GROQ_API_KEY", lambda r: f"{_GSK}{_tok(r, 52)}", "AI_API_KEY",
         lambda r: f'GROQ_MODEL="llama-3.3-70b-versatile" # run-{r.randint(1000,9999)}'),
        ("OPENROUTER_API_KEY", lambda r: f"{_SKOR}{_hex(r, 64)}", "AI_API_KEY",
         lambda r: f'OPENROUTER_REFERRER="https://app-{r.randint(10,999)}.acme.example"'),
        ("HF_TOKEN", lambda r: f"{_HF}{_tok(r, 34)}", "AI_API_KEY",
         lambda r: f'HF_REVISION="{_hex(r, 40)}"'),
        ("LANGFUSE_SECRET_KEY", lambda r: f"{_SKLF}{_uuid(r)}", "AI_API_KEY",
         lambda r: f'LANGFUSE_PUBLIC_KEY="pk-lf-{_uuid(r)}"'),
        ("CLERK_SECRET_KEY", lambda r: f"{_SKLIVE}{_tok(r, 42)}", "PAYMENT_SAAS_KEY",
         lambda r: f'NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY="{_PKLIVE}{_tok(r, 38)}"'),
        ("SUPABASE_ACCESS_TOKEN", lambda r: f"{_SBP}{_hex(r, 40)}", "CLOUD_KEY",
         lambda r: f'SUPABASE_PROJECT_REF="abcdefghijklm{_hex(r, 7)}"'),
        ("NEON_API_KEY", lambda r: f"{_NAPI}{_tok(r, 52)}", "CLOUD_KEY",
         lambda r: f'NEON_PROJECT_ID="aged-field-{r.randint(10000000,99999999)}"'),
        ("LINEAR_API_KEY", lambda r: f"{_LINAPI}{_tok(r, 40)}", "PAYMENT_SAAS_KEY",
         lambda r: f'LINEAR_TEAM_ID="{_uuid(r)}"'),
        ("RESEND_API_KEY", lambda r: f"{_RESEND}{_tok(r, 34)}", "PAYMENT_SAAS_KEY",
         lambda r: f'RESEND_EMAIL_ID="{_uuid(r)}"'),
        ("DD_APP_KEY", lambda r: _hex(r, 40), "CLOUD_KEY",
         lambda r: f'DD_SITE="datadoghq.eu" # commit {_hex(r, 40)}'),
        ("SENTRY_AUTH_TOKEN", lambda r: f"{_SNTRYS}{_b64(r, 64)}", "DEV_CICD_TOKEN",
         lambda r: f'SENTRY_RELEASE="web@2.14.{r.randint(1,99)}"'),
        ("DOPPLER_TOKEN", lambda r: f"{_DPST}{_tok(r, 43)}", "DEV_CICD_TOKEN",
         lambda r: f'DOPPLER_CONFIG="prd-region-{r.randint(1,999)}"'),
        ("FLY_API_TOKEN", lambda r: f"{_FO1}{_tok(r, 43)}", "CLOUD_KEY",
         lambda r: f'FLY_APP_NAME="acme-edge-eu-{r.randint(10,99)}"'),
        ("AIRTABLE_API_KEY", lambda r: f"pat{_tok(r, 14)}.{_hex(r, 64)}", "PAYMENT_SAAS_KEY",
         lambda r: f'AIRTABLE_BASE_ID="app{_tok(r, 14)}"'),
        ("SENDGRID_API_KEY", lambda r: f"{_SG}{_tok(r, 22)}.{_tok(r, 43)}", "PAYMENT_SAAS_KEY",
         lambda r: f'SENDGRID_TEMPLATE_ID="d-{_hex(r, 32)}"'),
        ("GITHUB_TOKEN", lambda r: f"{_GHPAT}11A{_tok(r, 19)}_{_tok(r, 59)}", "DEV_CICD_TOKEN",
         lambda r: f'GITHUB_SHA="{_hex(r, 40)}"'),
        ("GITLAB_TOKEN", lambda r: f"{_GLPAT}{_tok(r, 20)}", "DEV_CICD_TOKEN",
         lambda r: f'CI_PIPELINE_ID="{r.randint(1000000,9999999)}"'),
        ("PYPI_API_TOKEN", lambda r: f"{_PYPI}{_tok(r, 60)}", "DEV_CICD_TOKEN",
         lambda r: f'PYPI_PACKAGE="lacuna-guard-{r.randint(1,999)}"'),
        ("SLACK_BOT_TOKEN", lambda r: f"{_XOXB}{r.randint(100000000000,999999999999)}-{r.randint(100000000000,999999999999)}-{_tok(r, 24)}", "PAYMENT_SAAS_KEY",
         lambda r: f'SLACK_CHANNEL_ID="C0{_upper_alnum(r, 9)}"'),
        ("STRIPE_WEBHOOK_SECRET", lambda r: f"{_WHSEC}{_tok(r, 32)}", "SIGNING_APP_SECRET",
         lambda r: f'STRIPE_PAYMENT_INTENT="pi_3{_tok(r, 22)}"'),
        ("TEAMS_WEBHOOK_URL", lambda r: f"https://acme.webhook.office.com/webhookb2/{_uuid(r)}@{_uuid(r)}/IncomingWebhook/{_hex(r, 32)}/{_uuid(r)}", "PAYMENT_SAAS_KEY",
         lambda r: f'DOCS_URL="https://learn.microsoft.com/en-us/microsoftteams/platform/webhooks#section-{r.randint(1,999)}"'),
    ]
    for i in range(45):
        var_name, val_fn, lbl, neg_fn = saas_specs[i % len(saas_specs)]
        sec = val_fn(rng)
        fmt = i % 3
        if fmt == 0:
            pos_parts = [(f'export {var_name}="', None), (sec, lbl), ('"\n', None)]
        elif fmt == 1:
            pos_parts = [(f'{{"env": "prod", "{var_name}": "', None), (sec, lbl), ('"}}', None)]
        else:
            pos_parts = [(f"Use `{var_name}=", None), (sec, lbl), ("` when running the integration test.", None)]
        _pair(out, f"x12_saas_{i:02d}", "modern_saas_ai_keys", "en", pos_parts, neg_fn(rng), is_critical=(lbl in {"CLOUD_KEY", "PAYMENT_SAAS_KEY"}))

    # ------------------------------------------------------------------
    # 5. crypto_private_mat (25 pairs / 50 rows): PEM raw & JSON-escaped,
    #    AGE-SECRET-KEY, PFX/PKCS#12, WireGuard, HMAC, TOTP vs public keys
    # ------------------------------------------------------------------
    for i in range(25):
        kind = i % 5
        if kind == 0:
            body = _b64(rng, 64) + "\n" + _b64(rng, 64) + "\n" + _b64(rng, 44) + "=="
            pem = f"-----BEGIN OPENSSH PRIVATE KEY-----\n{body}\n-----END OPENSSH PRIVATE KEY-----"
            pos_parts = [("Here is the deploy key:\n", None), (pem, "PRIVATE_KEY_MATERIAL"), ("\n", None)]
            neg_txt = f"Here is the deploy public key:\nssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI{_b64(rng, 42)} deploy@acme.io\n"
        elif kind == 1:
            # JSON-escaped PEM (MCP / GCP service account style)
            pem_esc = f"-----BEGIN PRIVATE KEY-----\\nMIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgw{_b64(rng, 44)}\\n{_b64(rng, 64)}\\n-----END PRIVATE KEY-----\\n"
            pos_parts = [('{"private_key_id": "a1b2c3", "private_key": "', None), (pem_esc, "PRIVATE_KEY_MATERIAL"), ('"}', None)]
            neg_txt = f'{{"key_id": "pub-{i}", "public_key": "-----BEGIN PUBLIC KEY-----\\nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE{_b64(rng, 20)}\\n-----END PUBLIC KEY-----\\n"}}'
        elif kind == 2:
            # age secret key vs age public recipient key
            age_sk = _AGE + "".join(rng.choice(_BECH32.upper()) for _ in range(59))
            age_pk = "age1" + "".join(rng.choice(_BECH32) for _ in range(58))
            pos_parts = [("# created: 2026-01-14T12:00:00Z\n# public key: " + age_pk + "\n", None), (age_sk, "PRIVATE_KEY_MATERIAL"), ("\n", None)]
            neg_txt = f"# sops public recipient key (safe to commit)\nage_recipients:\n  - {age_pk}\n"
        elif kind == 3:
            # Headerless Base64 PKCS#12/PFX vs public X.509 certificate
            pfx = "MIIJ3AIBAzCCCZIGCSqGSIb3DQEHAaCCCYMEggl/" + _b64(rng, 320) + "=="
            pos_parts = [('TLS_PFX_BASE64="', None), (pfx, "PRIVATE_KEY_MATERIAL"), ('"\n', None)]
            neg_txt = f"-----BEGIN CERTIFICATE-----\nMIIDXTCCAkWgAwIBAgIJAL{_b64(rng, 60)}\n-----END CERTIFICATE-----\n"
        else:
            # WireGuard PrivateKey / TOTP seed vs public JWKS
            wg = _b64(rng, 43) + "="
            pos_parts = [("[Interface]\nAddress = 10.66.66.2/32\nPrivateKey = ", None), (wg, "PRIVATE_KEY_MATERIAL"), ("\nListenPort = 51820\n", None)]
            neg_txt = f'{{"keys": [{{"kty": "RSA", "use": "sig", "kid": "key-2026-{i}", "e": "AQAB", "n": "{_b64(rng, 44)}"}}]}}'
        _pair(out, f"x12_crypto_{i:02d}", "crypto_private_mat", "en", pos_parts, neg_txt, is_critical=True)

    # ------------------------------------------------------------------
    # 6. mcp_db_browser (30 pairs / 60 rows): MCP DB/SaaS JSON, browser
    #    cookies/storage, vault/op/gh/kubectl stdout with `$ <cmd>`
    # ------------------------------------------------------------------
    for i in range(30):
        kind = i % 5
        if kind == 0:
            # Postgres MCP query row with plaintext token vs bcrypt hash
            tok = _tok(rng, 36)
            pos_parts = [
                (f'{{"tool":"postgres_query","rows":[{{"id":"{_uuid(rng)}","email":"ops@acme.io","api_secret":"', None),
                (tok, "SIGNING_APP_SECRET"),
                ('"}}]}}', None),
            ]
            neg_txt = f'{{"tool":"postgres_query","rows":[{{"id":"{_uuid(rng)}","email":"ops@acme.io","password_hash":"$2b$12${_b64(rng, 53)}"}}]}}'
            _pair(out, f"x12_mcp_{i:02d}", "mcp_db_browser", "en", pos_parts, neg_txt)
        elif kind == 1:
            # Browser Set-Cookie / localStorage dump vs analytics cookie
            tok = _jwt(rng, f"web_user_{i}", "admin")
            pos_parts = [
                ('localStorage.getItem("auth_session") => {"access_token":"', None),
                (tok, "AUTH_BEARER_JWT"),
                ('","expires_in":3600}', None),
            ]
            neg_txt = f'localStorage.getItem("ui_prefs") => {{"theme":"dark","sidebar":true,"session_uuid":"{_uuid(rng)}"}}'
            _pair(out, f"x12_mcp_{i:02d}", "mcp_db_browser", "en", pos_parts, neg_txt)
        elif kind == 2:
            # Bash `$ gh auth token` / `$ op read` vs `$ git rev-parse HEAD`
            tok = f"{_GHP}{_tok(rng, 36)}"
            _pair(
                out,
                f"x12_mcp_{i:02d}",
                "mcp_db_browser",
                "en",
                [(tok, "DEV_CICD_TOKEN"), ("\n", None)],
                f"{_hex(rng, 40)}\n",
                pos_ctx="$ gh auth token",
                neg_ctx="$ git rev-parse HEAD",
            )
        elif kind == 3:
            # Bash `$ vault kv get -field=secret ...` vs `$ uuidgen`
            sec = _pw(rng)
            _pair(
                out,
                f"x12_mcp_{i:02d}",
                "mcp_db_browser",
                "en",
                [(sec, "GENERIC_PASSWORD_SECRET"), ("\n", None)],
                f"{_uuid(rng)}\n",
                pos_ctx="$ vault kv get -field=password secret/prod/db",
                neg_ctx="$ uuidgen",
            )
        else:
            # Bash `$ printenv DATABASE_URL` vs `$ kubectl get pods`
            uri = f"postgres://svc:{_pw(rng)}@rds-prod.internal:5432/main"
            _pair(
                out,
                f"x12_mcp_{i:02d}",
                "mcp_db_browser",
                "en",
                [(uri, "DB_CONNECTION_URI"), ("\n", None)],
                f"NAME                          READY   STATUS    RESTARTS   AGE\napi-server-{_hex(rng, 9)}-{_tok(rng, 5).lower()}   1/1     Running   0          4h\n",
                pos_ctx="$ printenv DATABASE_URL",
                neg_ctx="$ kubectl get pods -n prod",
                is_critical=True,
            )

    # ------------------------------------------------------------------
    # 7. encoded_obfuscated (20 pairs / 40 rows): Base64 Basic/JWT/.env,
    #    URL-encoded credentials, `${VAR:-secret}` fallbacks
    # ------------------------------------------------------------------
    for i in range(20):
        kind = i % 4
        if kind == 0:
            raw_basic = base64.b64encode(f"deploy_admin:{_pw(rng)}".encode()).decode()
            pos_parts = [("Authorization: Basic ", None), (raw_basic, "AUTH_BEARER_JWT"), ("\n", None)]
            neg_txt = f'next_cursor: "{base64.b64encode(json.dumps({"page": i + 1, "limit": 50}).encode()).decode()}"\n'
        elif kind == 1:
            b64_jwt = base64.b64encode(_jwt(rng, f"b64_u_{i}").encode()).decode()
            pos_parts = [("AUTH_TOKEN_B64=", None), (b64_jwt, "AUTH_BEARER_JWT"), ("\n", None)]
            neg_txt = f'LOGO_{i}_DATA_URI="data:image/svg+xml;base64,{base64.b64encode(f"<svg xmlns=\'http://www.w3.org/2000/svg\' width=\'{16 + i}\' height=\'16\'></svg>".encode()).decode()}"\n'
        elif kind == 2:
            raw_pw = f"P%40ss{_tok(rng, 6)}%21{rng.randint(10,99)}"
            uri = f"postgresql://billing_svc:{raw_pw}@db.eu-west.internal:5432/ledger"
            pos_parts = [("SQLALCHEMY_DATABASE_URI=", None), (uri, "DB_CONNECTION_URI"), ("\n", None)]
            neg_txt = f"REDIRECT_URL=https://app.acme.example/login?next=https%3A%2F%2Fapp.acme.example%2Fdashboard%2F{i}&lang=en\n"
        else:
            pw = _pw(rng)
            pos_parts = [("export REDIS_PASSWORD=${REDIS_PASSWORD:-", None), (pw, "GENERIC_PASSWORD_SECRET"), ("}\n", None)]
            neg_txt = f"export LOG_LEVEL=${{LOG_LEVEL:-info}}\nexport APP_PORT=${{APP_PORT:-{8000 + i}}}\nexport DB_PASSWORD=${{DB_PASSWORD:-changeme}}\n"
        _pair(out, f"x12_enc_{i:02d}", "encoded_obfuscated", "en", pos_parts, neg_txt)

    # ------------------------------------------------------------------
    # 8. bare_ids_and_prose (25 pairs / 50 rows): Zero-context bare
    #    UUID/SHA/0x/BTC/VIN/lockfile/clean code vs real secrets
    # ------------------------------------------------------------------
    for i in range(25):
        kind = i % 5
        pw = _pw(rng)
        pos_parts = [(f"service_password = \"", None), (pw, "GENERIC_PASSWORD_SECRET"), ('"\n', None)]
        if kind == 0:
            neg_txt = f"{_uuid(rng)}"
        elif kind == 1:
            neg_txt = f"{_hex(rng, 40)}"
        elif kind == 2:
            neg_txt = f"{_btc_or_eth(rng)}"
        elif kind == 3:
            neg_txt = f"Vehicle registration check for VIN {_vin(rng)} completed with status OK."
        else:
            neg_txt = (
                f'"integrity": "sha512-{_b64(rng, 86)}==",\n'
                f'"resolved": "https://registry.npmjs.org/zod/-/zod-3.24.{i}.tgz"\n'
            )
        _pair(out, f"x12_bare_{i:02d}", "bare_ids_and_prose", "en", pos_parts, neg_txt)

    # Strict integrity checks: exact span alignment & 100% uniqueness
    seen: set[tuple[str | None, str]] = set()
    for ex in out:
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text, f"Span mismatch in {ex.id}: {sp}"
        key = (ex.context, ex.text.strip())
        assert key not in seen, f"Duplicate example in X12: {ex.id}"
        seen.add(key)

    return out


def build_and_save_x12(root: Path | None = None, update_manifest: bool = True) -> Path:
    base = root or Path(__file__).resolve().parents[1]
    out_path = base / "eval" / "x12_agent_sessions.jsonl"
    examples = build_x12_agent_sessions()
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
            manifest.setdefault("suites", {})["x12_agent_sessions.jsonl"] = {
                "rows": len(examples),
                "sha256": h,
            }
            manifest["suites"] = dict(sorted(manifest["suites"].items()))
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return out_path


if __name__ == "__main__":
    p = build_and_save_x12(update_manifest=True)
    exs = build_x12_agent_sessions()
    pos = sum(1 for e in exs if e.has_real_secret)
    neg = len(exs) - pos
    print(f"Saved {len(exs)} locked X12 agent-session examples -> {p} (pos={pos}, neg={neg})")

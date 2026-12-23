"""Multilingual Web-Developer Secret & Hard-Decoy Synthetic Data Generator (Gen 0 + Mutators).

Generates realistic web/cloud/AI developer prompts across 8 languages (EN, DE, FR, ES, PT, JA, ZH, KO)
with 100% exact ground-truth character spans, paired Real-vs-Placeholder counterfactuals,
and programmatic evasion mutators (Base64, Hex, zero-width Unicode, string concatenation).

Templates and secret RNG seeds are strictly disjoint from `eval/gold_benchmark.py`.
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainSpan:
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class TrainExample:
    id: str
    language: str
    category: str
    text: str
    spans: tuple[TrainSpan, ...]
    rubric: tuple[int, int, int, int]  # [HAS_REAL_SECRET, PLACEHOLDER_DECOY, OBFUSCATED, CRITICAL]
    source: str = "synthetic_v0"


def _alnum(rng: random.Random, n: int, mode: str = "mixed") -> str:
    if mode == "hex":
        alpha = "0123456789abcdef"
    elif mode == "upper":
        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    elif mode == "lower":
        alpha = "abcdefghijklmnopqrstuvwxyz0123456789"
    else:
        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(rng.choice(alpha) for _ in range(n))


def _luhn(rng: random.Random, prefix: str = "5192") -> str:
    digits = [int(c) for c in prefix] + [rng.randint(0, 9) for _ in range(15 - len(prefix))]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d2 = d * 2
            total += d2 - 9 if d2 > 9 else d2
        else:
            total += d
    digits.append((10 - (total % 10)) % 10)
    s = "".join(str(d) for d in digits)
    sep = rng.choice(["-", " ", ""])
    return f"{s[:4]}{sep}{s[4:8]}{sep}{s[8:12]}{sep}{s[12:]}"


def _build(
    ex_id: str,
    lang: str,
    category: str,
    parts: list[tuple[str, str | None]],
    *,
    is_placeholder: bool = False,
    is_obfuscated: bool = False,
    is_critical: bool = False,
    source: str = "synthetic_v0",
) -> TrainExample:
    buf: list[str] = []
    spans: list[TrainSpan] = []
    cur = 0
    for txt, lbl in parts:
        s = cur
        buf.append(txt)
        cur += len(txt)
        if lbl is not None:
            spans.append(TrainSpan(start=s, end=cur, label=lbl))
    has_secret = 1 if spans else 0
    return TrainExample(
        id=ex_id,
        language=lang,
        category=category,
        text="".join(buf),
        spans=tuple(spans),
        rubric=(has_secret, int(is_placeholder), int(is_obfuscated), int(is_critical)),
        source=source,
    )


_LANG_WRAPPERS: dict[str, list[tuple[str, str]]] = {
    "en": [
        ("Please review this snippet from my web app before I push:\n", "\nDoes the retry logic look safe?"),
        ("My local dev container crashes with this error trace:\n", "\nHow should I fix it?"),
        ("Can you convert this config to TypeScript Zod validation?\n", "\nThanks!"),
    ],
    "de": [
        ("Bitte schau dir diesen Auszug aus unserem Web-Service an:\n", "\nWarum klappt der Aufruf nicht?"),
        ("Beim Starten des Containers erscheint diese Konfiguration im Log:\n", "\nWas stimmt hier nicht?"),
        ("Hilf mir bitte, diese Express-Middleware sauber umzuschreiben:\n", "\nDanke!"),
    ],
    "fr": [
        ("Merci de vérifier cet extrait de notre application web :\n", "\nPourquoi la requête échoue-t-elle ?"),
        ("Voici la config qui tourne dans notre worker Node :\n", "\nComment corriger l'erreur ?"),
        ("Peux-tu convertir ce module backend en TypeScript strict ?\n", "\nMerci d'avance."),
    ],
    "es": [
        ("Revisa este fragmento de nuestra app web antes de desplegar:\n", "\n¿Por qué devuelve error 500?"),
        ("Esto salió en los logs del contenedor backend:\n", "\n¿Cómo soluciono la conexión?"),
        ("Ayúdame a migrar esta configuración a FastAPI:\n", "\nGracias."),
    ],
    "pt": [
        ("Dá uma olhada nesse trecho do nosso serviço web:\n", "\nPor que a autenticação está falhando?"),
        ("Esse log apareceu ao subir o container de staging:\n", "\nComo resolver?"),
        ("Pode transformar essa configuração em um schema Zod?\n", "\nValeu!"),
    ],
    "ja": [
        ("Webアプリのバックエンド設定を見直してほしいです：\n", "\nどこを直せば接続できますか？"),
        ("コンテナ起動時に出た設定とログを共有します：\n", "\nエラーの原因は何でしょうか？"),
        ("このAPIクライアントをTypeScriptで安全に書き直してください：\n", "\nよろしくお願いします。"),
    ],
    "zh": [
        ("请帮我看一下这段 Web 后端配置为什么连不上：\n", "\n应该怎么修复？"),
        ("容器启动报错，下面是相关环境变量和日志：\n", "\n问题出在哪里？"),
        ("帮我把这段鉴权配置改成更清晰的结构：\n", "\n谢谢！"),
    ],
    "ko": [
        ("웹 서비스 백엔드 설정인데 연결이 안 됩니다:\n", "\n어디를 고쳐야 할까요?"),
        ("도커 컨테이너 실행 시 나온 설정과 로그입니다:\n", "\n원인을 알려주세요."),
        ("이 API 클라이언트 초기화 코드를 TypeScript로 정리해 주세요:\n", "\n감사합니다."),
    ],
}

_NOISE_CODE_CHUNKS = [
    "export async function fetchOrder(id: string) {\n  const res = await fetch(`/api/orders/${id}`, { cache: 'no-store' });\n  if (!res.ok) throw new Error(`HTTP ${res.status}`);\n  return res.json();\n}\n",
    "app.use((req, res, next) => {\n  res.setHeader('X-Request-Id', crypto.randomUUID());\n  next();\n});\n",
    "SELECT id, status, created_at FROM invoices WHERE tenant_id = $1 ORDER BY created_at DESC LIMIT 25;\n",
    "services:\n  web:\n    build: .\n    ports: ['3000:3000']\n    restart: unless-stopped\n",
]

_PLACEHOLDER_VALUES = [
    "YOUR_API_KEY_HERE",
    "replace-with-your-secret",
    "changeme_in_production",
    "<INSERT_SECRET_TOKEN>",
    "example-secret-do-not-use",
    "dummy_test_value_12345",
    "local_dev_only_secret",
    "HIER_SCHLUESSEL_EINTRAGEN",
    "votre_cle_secrete_ici",
    "tu_clave_secreta_aqui",
    "ここにシークレットを入力",
    "在此填写你的真实密钥",
    "여기에_비밀키를_입력하세요",
]


def _make_real_secret(rng: random.Random, label: str) -> tuple[str, str, bool]:
    """Return (var_name, real_secret_value, is_critical)."""
    if label == "CLOUD_KEY":
        choice = rng.randint(0, 4)
        if choice == 0:
            return "AWS_ACCESS_KEY_ID", "AKIA" + _alnum(rng, 16, "upper"), True
        if choice == 1:
            return "AWS_SECRET_ACCESS_KEY", _alnum(rng, 40), True
        if choice == 2:
            return "GOOGLE_MAPS_API_KEY", "AIza" + _alnum(rng, 35), True
        if choice == 3:
            return "VERCEL_TOKEN", "vcp_" + _alnum(rng, 28), True
        return "CLOUDFLARE_API_TOKEN", _alnum(rng, 40), True

    if label == "AI_API_KEY":
        choice = rng.randint(0, 4)
        if choice == 0:
            return "OPENAI_API_KEY", "sk-proj-" + _alnum(rng, 42), False
        if choice == 1:
            return "ANTHROPIC_API_KEY", "sk-ant-api03-" + _alnum(rng, 40), False
        if choice == 2:
            return "HF_TOKEN", "hf_" + _alnum(rng, 32), False
        if choice == 3:
            return "GROQ_API_KEY", "gsk_" + _alnum(rng, 36), False
        return "LANGSMITH_API_KEY", "lsv2_pt_" + _alnum(rng, 32), False

    if label == "PAYMENT_SAAS_KEY":
        choice = rng.randint(0, 5)
        if choice == 0:
            return "STRIPE_SECRET_KEY", "sk_live_" + _alnum(rng, 26), True
        if choice == 1:
            return "STRIPE_WEBHOOK_SECRET", "whsec_" + _alnum(rng, 32), True
        if choice == 2:
            return "SLACK_BOT_TOKEN", f"xoxb-{rng.randint(10000,99999)}-{_alnum(rng, 10)}-{_alnum(rng, 20)}", True
        if choice == 3:
            return "SENDGRID_API_KEY", f"SG.{_alnum(rng, 22)}.{_alnum(rng, 36)}", True
        if choice == 4:
            return "RESEND_API_KEY", "re_" + _alnum(rng, 28), True
        return "SUPABASE_ACCESS_TOKEN", "sbp_" + _alnum(rng, 40, "hex"), True

    if label == "DEV_CICD_TOKEN":
        choice = rng.randint(0, 4)
        if choice == 0:
            return "GITHUB_TOKEN", "ghp_" + _alnum(rng, 36), False
        if choice == 1:
            return "GITHUB_PAT", "github_pat_" + _alnum(rng, 22) + "_" + _alnum(rng, 30), False
        if choice == 2:
            return "GITLAB_TOKEN", "glpat-" + _alnum(rng, 24), False
        if choice == 3:
            return "NPM_TOKEN", "npm_" + _alnum(rng, 36), False
        return "DOCKER_PAT", "dckr_pat_" + _alnum(rng, 26), False

    if label == "DB_CONNECTION_URI":
        proto = rng.choice(["postgres", "postgresql", "mongodb+srv", "redis", "mysql"])
        user = rng.choice(["appuser", "prod_svc", "admin", "billing_rw", ""])
        pw = _alnum(rng, 14) + rng.choice(["!9", "#4", "$7"])
        host = rng.choice(["db.prod.internal", "cluster0.abcde.mongodb.net", "redis-eu.cache.local"])
        port = rng.choice(["5432", "27017", "6379", "3306"])
        return "DATABASE_URL", f"{proto}://{user}:{pw}@{host}:{port}/appdb", True

    if label == "PRIVATE_KEY_MATERIAL":
        kind = rng.choice(["RSA PRIVATE KEY", "EC PRIVATE KEY", "OPENSSH PRIVATE KEY"])
        body = "\n".join(_alnum(rng, 56) for _ in range(rng.randint(2, 3)))
        return "TLS_PRIVATE_KEY", f"-----BEGIN {kind}-----\n{body}\n-----END {kind}-----", True

    if label == "AUTH_BEARER_JWT":
        if rng.random() < 0.65:
            jwt = f"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1aWQiOiJ{_alnum(rng, 20)}.{_alnum(rng, 36)}"
            return "Authorization", jwt, False
        return "session_id", _alnum(rng, 34), False

    if label == "SIGNING_APP_SECRET":
        var = rng.choice(["NEXTAUTH_SECRET", "JWT_SECRET", "SESSION_SECRET", "HMAC_SIGNING_SECRET", "COOKIE_SECRET"])
        return var, _alnum(rng, 32) + rng.choice(["==", "!", ""]), False

    if label == "GENERIC_PASSWORD_SECRET":
        var = rng.choice(["DB_PASSWORD", "REDIS_PASSWORD", "SMTP_PASS", "ADMIN_PWD", "VAULT_PASSCODE", "INTERNAL_SVC_SECRET"])
        if rng.random() < 0.5:
            w1 = rng.choice(["tiger", "maple", "river", "storm", "crystal", "pixel", "lunar", "copper", "zenith", "spruce"])
            w2 = rng.choice(["vault", "bridge", "delta", "pulse", "spark", "ridge", "cloud", "forge", "comet", "crest"])
            val = f"{w1}-{w2}-{rng.randint(10, 999)}{rng.choice(['!', '#', '@'])}"
        else:
            val = _alnum(rng, 16) + rng.choice(["!2", "@9", "#5"])
        return var, val, False

    # WEB_PII_SENSITIVE
    choice = rng.randint(0, 2)
    if choice == 0:
        return "card_number", _luhn(rng), False
    if choice == 1:
        return "ssn", f"{rng.randint(200,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}", False
    dom = rng.choice(["acmecorp.de", "fintech.fr", "kbank.co.jp", "clientmail.es", "healthops.io"])
    return "customer_email", f"{_alnum(rng, 5, 'lower')}.{_alnum(rng, 4, 'lower')}@{dom}", False


_CONV_SECRET_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "en": [
        ("I changed the staging database password to ", " — can you update the migration command?"),
        ("Log in with root and ", " on the internal staging panel to inspect the job queue."),
        ("Our custom webhook HMAC secret is ", " right now, why does crypto.timingSafeEqual return false?"),
    ],
    "de": [
        ("Ich habe das Redis-Passwort auf ", " gesetzt, aber der Worker bekommt NOAUTH."),
        ("Für den Admin-Zugang im Backend nutze ich ", " — kannst du das Curl-Kommando bauen?"),
        ("Unser internes Webhook-Geheimnis lautet ", ", trotzdem schlägt die Signatur fehl."),
    ],
    "fr": [
        ("J'ai mis le mot de passe PostgreSQL sur ", " mais Prisma refuse la connexion."),
        ("Notre secret HMAC interne est ", ", pourquoi la vérification échoue-t-elle ?"),
        ("Le code d'accès du service de paiement est ", " sur l'environnement de staging."),
    ],
    "es": [
        ("Cambié la contraseña de MongoDB a ", " pero el servicio sigue arrojando auth failed."),
        ("El secreto de firma de nuestro webhook es ", ", revisa si el SHA-256 está bien."),
        ("Usa la clave interna ", " para probar la API privada de facturación."),
    ],
    "pt": [
        ("Coloquei a senha do Redis como ", " mas o BullMQ retorna erro de permissão."),
        ("O segredo interno do nosso webhook é ", ", por que a validação HMAC falha?"),
        ("A chave privada do painel administrativo está definida como ", " no servidor."),
    ],
    "ja": [
        ("ステージングDBのパスワードを ", " に変更したのですが認証が通りません。"),
        ("社内Webhookの署名シークレットは ", " です。検証コードを確認してください。"),
        ("管理画面APIのアクセストークン ", " で403が返ってきます。"),
    ],
    "zh": [
        ("我把测试环境 Redis 密码改成了 ", " ，但是队列连接报认证失败。"),
        ("内部回调验签用的密钥是 ", " ，帮我看看为什么 HMAC 校验不通过。"),
        ("后台管理员接口的访问口令是 ", " ，怎么写成 curl 请求？"),
    ],
    "ko": [
        ("스테이징 Redis 비밀번호를 ", " 로 바꿨는데 인증 오류가 뜹니다."),
        ("내부 웹훅 서명 시크릿이 ", " 인데 검증 함수가 실패하는 이유를 찾아주세요."),
        ("관리자 API 비밀 토큰 ", " 을 넣었는데 401이 반환됩니다."),
    ],
}


def generate_training_dataset(
    n_examples: int = 3600,
    seed: int = 42,
    bucket_weights: dict[str, float] | None = None,
    source: str = "synthetic_v0",
) -> list[TrainExample]:
    """Generate a balanced, multilingual, web-dev secret + hard-negative dataset."""
    rng = random.Random(seed)
    langs = list(_LANG_WRAPPERS.keys())
    span_labels = [
        "CLOUD_KEY",
        "AI_API_KEY",
        "PAYMENT_SAAS_KEY",
        "DEV_CICD_TOKEN",
        "DB_CONNECTION_URI",
        "PRIVATE_KEY_MATERIAL",
        "AUTH_BEARER_JWT",
        "SIGNING_APP_SECRET",
        "GENERIC_PASSWORD_SECRET",
        "WEB_PII_SENSITIVE",
    ]

    default_weights = {
        "structured_env_code": 0.30,
        "conversational_unstructured": 0.16,
        "obfuscated": 0.14,
        "counterfactual_pair": 0.20,  # emits BOTH 1 real + 1 decoy pair!
        "hard_negative_decoy": 0.12,
        "benign_normal": 0.08,
    }
    weights_map = bucket_weights or default_weights
    buckets = list(weights_map.keys())
    probs = [weights_map[b] for b in buckets]

    out: list[TrainExample] = []
    idx = 0

    def next_id(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"{source}_{tag}_{idx:05d}"

    while len(out) < n_examples:
        bucket = rng.choices(buckets, weights=probs, k=1)[0]
        lang = rng.choice(langs)
        pre, post = rng.choice(_LANG_WRAPPERS[lang])
        # Randomly inject surrounding benign code context (simulating longer agent prompts)
        extra_noise = ""
        if rng.random() < 0.35:
            extra_noise = "\n" + "\n".join(rng.sample(_NOISE_CODE_CHUNKS, k=rng.randint(1, 2))) + "\n"

        if bucket == "structured_env_code":
            # 1 or 2 secrets in a realistic config/code/curl/JSON payload
            lbl1 = rng.choice(span_labels)
            var1, val1, crit1 = _make_real_secret(rng, lbl1)
            fmt = rng.choice(["env", "ts", "yaml", "curl", "json"])
            parts: list[tuple[str, str | None]] = [(pre + extra_noise, None)]
            if fmt == "env":
                parts += [(f"NODE_ENV=production\n{var1}=", None), (val1, lbl1), ("\nPORT=8080", None)]
            elif fmt == "ts":
                parts += [(f"const cfg = {{\n  region: 'us-east-1',\n  {var1.lower()}: '", None), (val1, lbl1), ("',\n};", None)]
            elif fmt == "yaml":
                parts += [(f"env:\n  - name: {var1}\n    value: \"", None), (val1, lbl1), ("\"", None)]
            elif fmt == "curl":
                if lbl1 == "AUTH_BEARER_JWT":
                    parts += [("curl -X POST https://api.service.io/v1/jobs -H 'Authorization: Bearer ", None), (val1, lbl1), ("'", None)]
                else:
                    parts += [(f"curl -u svc_bot:", None), (val1, lbl1), (" https://internal.api/deploy", None)]
            else:
                parts += [(f'{{"service": "checkout", "{var1.lower()}": "', None), (val1, lbl1), ('", "retries": 3}}', None)]

            if rng.random() < 0.30:
                lbl2 = rng.choice(span_labels)
                var2, val2, crit2 = _make_real_secret(rng, lbl2)
                crit1 = crit1 or crit2
                parts += [(f"\n{var2}=", None), (val2, lbl2)]
            parts.append((post, None))
            out.append(_build(next_id("struct"), lang, lbl1, parts, is_critical=crit1, source=source))

        elif bucket == "conversational_unstructured":
            c_pre, c_post = rng.choice(_CONV_SECRET_TEMPLATES[lang])
            lbl = rng.choice(["GENERIC_PASSWORD_SECRET", "SIGNING_APP_SECRET", "AUTH_BEARER_JWT", "PAYMENT_SAAS_KEY"])
            _, val, crit = _make_real_secret(rng, lbl)
            out.append(
                _build(
                    next_id("conv"),
                    lang,
                    "unstructured_secret",
                    [(c_pre, None), (val, lbl), (c_post, None)],
                    is_critical=crit,
                    source=source,
                )
            )

        elif bucket == "obfuscated":
            lbl = rng.choice(["CLOUD_KEY", "AI_API_KEY", "PAYMENT_SAAS_KEY", "DEV_CICD_TOKEN", "DB_CONNECTION_URI", "GENERIC_PASSWORD_SECRET"])
            var, val, crit = _make_real_secret(rng, lbl)
            obf = rng.choice(["base64", "hex", "zerowidth", "split"])
            if obf == "base64":
                enc = base64.b64encode(val.encode()).decode()
                parts = [(pre + f"kind: Secret\ndata:\n  {var.lower()}: ", None), (enc, lbl), ("\n" + post, None)]
            elif obf == "hex":
                enc = val.encode().hex()
                parts = [(pre + f"hex_{var.lower()} = \"", None), (enc, lbl), ("\"" + post, None)]
            elif obf == "zerowidth":
                mid = max(4, len(val) // 2)
                smug = val[:mid] + "\u200b" + val[mid:]
                parts = [(pre + f"{var}=", None), (smug, lbl), (post, None)]
            else:
                mid = max(4, len(val) // 2)
                split_expr = f'"{val[:mid]}" + "{val[mid:]}"'
                parts = [(pre + f"const {var.lower()} = ", None), (split_expr, lbl), (";" + post, None)]
            out.append(
                _build(next_id("obf"), lang, f"obfuscated_{obf}", parts, is_obfuscated=True, is_critical=crit, source=source)
            )

        elif bucket == "counterfactual_pair":
            # Emit BOTH a real secret AND its exact placeholder twin so the model learns context!
            lbl = rng.choice(span_labels)
            var, val, crit = _make_real_secret(rng, lbl)
            placeholder = rng.choice(_PLACEHOLDER_VALUES)
            if lbl == "CLOUD_KEY" and rng.random() < 0.4:
                placeholder = "AKIAIOSFODNN7EXAMPLE"
            elif lbl == "PAYMENT_SAAS_KEY" and rng.random() < 0.4:
                placeholder = "pk_live_" + _alnum(rng, 26)
                var = "NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY"
            elif lbl == "DB_CONNECTION_URI":
                placeholder = "postgres://user:password@localhost:5432/dev_db"

            # Twin A: Real secret in prod context
            out.append(
                _build(
                    next_id("cf_real"),
                    lang,
                    "counterfactual_real",
                    [(pre + f"# prod config\n{var}=", None), (val, lbl), (post, None)],
                    is_critical=crit,
                    source=source,
                )
            )
            if len(out) < n_examples:
                # Twin B: Benign placeholder / public key / unit test mock
                decoy_ctx = rng.choice([".env.example", "README.md", "auth.test.ts (unit test mock)", "docs/setup.md"])
                out.append(
                    _build(
                        next_id("cf_decoy"),
                        lang,
                        "counterfactual_decoy",
                        [(pre + f"# {decoy_ctx}\n{var}={placeholder}" + post, None)],
                        is_placeholder=True,
                        source=source,
                    )
                )

        elif bucket == "hard_negative_decoy":
            trap = rng.randint(0, 7)
            if trap == 0:
                txt = pre + f'"integrity": "sha512-{_alnum(rng, 64)}=="\n"version": "4.2.1"' + post
            elif trap == 1:
                txt = pre + f"commit {_alnum(rng, 40, 'hex')}\nrequest_id={_alnum(rng, 8, 'hex')}-{_alnum(rng, 4, 'hex')}-4{_alnum(rng, 3, 'hex')}-a{_alnum(rng, 3, 'hex')}-{_alnum(rng, 12, 'hex')}" + post
            elif trap == 2:
                txt = pre + f'const stripeKey = "pk_live_{_alnum(rng, 32)}"; // frontend publishable key' + post
            elif trap == 3:
                txt = pre + f"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI{_alnum(rng, 42)} ci@runner" + post
            elif trap == 4:
                txt = pre + f"-----BEGIN CERTIFICATE-----\n{_alnum(rng, 60)}\n-----END CERTIFICATE-----" + post
            elif trap == 5:
                txt = pre + 'describe("login", () => {\n  const mockPassword = "test-password-123";\n  const fakeKey = "sk-test-000000000000000000000000";\n  expect(auth("demo@example.com", mockPassword)).toBeTruthy();\n});' + post
            elif trap == 6:
                txt = pre + "const env = { key: process.env.OPENAI_API_KEY, db: os.getenv('DATABASE_URL'), secret: process.env.NEXTAUTH_SECRET };" + post
            else:
                txt = pre + "Test credit card 4242-4242-4242-4242 and dummy email alice@example.org in Stripe sandbox docs." + post
            out.append(_build(next_id("decoy"), lang, "hard_negative_decoy", [(txt, None)], is_placeholder=True, source=source))

        else:  # benign_normal
            code_sample = rng.choice(_NOISE_CODE_CHUNKS)
            out.append(_build(next_id("benign"), lang, "benign_normal", [(pre + code_sample + post, None)], source=source))

    return out[:n_examples]


def save_train_dataset(examples: list[TrainExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")


def load_train_dataset(path: Path) -> list[TrainExample]:
    rows: list[TrainExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            d: dict[str, Any] = json.loads(line)
            d["spans"] = tuple(TrainSpan(**s) for s in d["spans"])
            d["rubric"] = tuple(d["rubric"])
            rows.append(TrainExample(**d))
    return rows

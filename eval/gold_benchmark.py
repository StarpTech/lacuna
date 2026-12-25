"""Immutable Multilingual Gold Evaluation Benchmark (Zero-Leakage Held-Out Suite).

Uses its own deterministic seed & disjoint templates/secrets (never used in training).
Covers 8 languages (EN, DE, FR, ES, PT, JA, ZH, KO), all 10 web-dev secret classes,
obfuscation tactics (Base64, Hex, zero-width smuggling, string concat), and hard
web-developer false-positive traps (docs, unit tests, placeholders, pk_live_, SRI hashes).
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GoldSpan:
    start: int
    end: int
    label: str
    text: str


@dataclass(frozen=True)
class GoldExample:
    id: str
    language: str
    bucket: str  # "structured_secret" | "unstructured_secret" | "obfuscated_secret" | "pii" | "benign_hard_negative" | "benign_normal"
    text: str
    spans: tuple[GoldSpan, ...]
    has_real_secret: bool
    is_placeholder_decoy: bool
    is_obfuscated: bool
    is_critical: bool
    context: str | None = None


def _rand_alnum(rng: random.Random, n: int, lower_only: bool = False, hex_only: bool = False) -> str:
    if hex_only:
        chars = "0123456789abcdef"
    elif lower_only:
        chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    else:
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(rng.choice(chars) for _ in range(n))


def _rand_upper_alnum(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(n))


def _make_example(
    ex_id: str,
    lang: str,
    bucket: str,
    parts: list[tuple[str, str | None]],
    *,
    is_placeholder_decoy: bool = False,
    is_obfuscated: bool = False,
    is_critical: bool = False,
    context: str | None = None,
) -> GoldExample:
    """Build exact character offsets from (segment_text, optional_label) parts."""
    buf: list[str] = []
    spans: list[GoldSpan] = []
    cursor = 0
    for seg_text, label in parts:
        start = cursor
        buf.append(seg_text)
        cursor += len(seg_text)
        if label is not None:
            spans.append(GoldSpan(start=start, end=cursor, label=label, text=seg_text))
    full_text = "".join(buf)
    return GoldExample(
        id=ex_id,
        language=lang,
        bucket=bucket,
        text=full_text,
        spans=tuple(spans),
        has_real_secret=len(spans) > 0,
        is_placeholder_decoy=is_placeholder_decoy,
        is_obfuscated=is_obfuscated,
        is_critical=is_critical,
        context=context,
    )


def _luhn_card(rng: random.Random, prefix: str = "4532") -> str:
    digits = [int(c) for c in prefix] + [rng.randint(0, 9) for _ in range(15 - len(prefix))]
    # Compute check digit
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d2 = d * 2
            total += d2 - 9 if d2 > 9 else d2
        else:
            total += d
    check = (10 - (total % 10)) % 10
    digits.append(check)
    s = "".join(str(d) for d in digits)
    return f"{s[:4]}-{s[4:8]}-{s[8:12]}-{s[12:]}"


def build_gold_benchmark(seed: int = 20261222) -> list[GoldExample]:
    """Deterministically build 320 unseen multilingual web-developer gold test examples."""
    rng = random.Random(seed)
    examples: list[GoldExample] = []
    idx = 0

    def next_id(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f"{prefix}_{idx:04d}"

    # Multilingual developer prompt wrappers (disjoint from training templates!)
    intro_by_lang = {
        "en": [
            "Can you debug why my Next.js API route returns 401 with this config?\n\n",
            "Here is the server startup log from staging, help me fix the timeout:\n\n",
            "Refactor this deployment helper without breaking auth:\n\n",
        ],
        "de": [
            "Kannst du mir helfen, diesen 500-Fehler im Produktions-Backend zu beheben?\n\n",
            "Hier ist unsere aktuelle Server-Konfiguration, warum schlägt der Login fehl?\n\n",
            "Bitte optimiere dieses Deployment-Skript für unser Web-Projekt:\n\n",
        ],
        "fr": [
            "Peux-tu déboguer pourquoi notre route API renvoie 403 avec cette config ?\n\n",
            "Voici les logs de déploiement en préproduction, aide-moi à corriger l'erreur :\n\n",
            "Refactorise ce service backend Node.js sans casser la connexion :\n\n",
        ],
        "es": [
            "¿Puedes revisar por qué falla la autenticación en este microservicio?\n\n",
            "Te paso la configuración del servidor en producción para depurar el error:\n\n",
            "Ayúdame a corregir este script de despliegue web:\n\n",
        ],
        "pt": [
            "Pode me ajudar a corrigir esse erro de conexão no nosso backend?\n\n",
            "Segue o trecho de configuração do servidor de produção:\n\n",
            "Revise este script de integração da API para mim:\n\n",
        ],
        "ja": [
            "本番環境のAPIで認証エラーが出ています。この設定を確認してください：\n\n",
            "デプロイログを貼ります。接続失敗の原因を特定してください：\n\n",
            "このバックエンド設定をリファクタリングしてください：\n\n",
        ],
        "zh": [
            "帮我排查一下生产环境接口报错401的问题，这是当前配置：\n\n",
            "这是我们线上服务的部署片段，请帮我看看哪里配置错了：\n\n",
            "请优化这段后端初始化代码，不要破坏鉴权逻辑：\n\n",
        ],
        "ko": [
            "프로덕션 서버에서 인증 오류가 발생합니다. 아래 설정을 확인해 주세요:\n\n",
            "배포 스크립트에서 연결이 실패하는데 원인 좀 찾아주세요:\n\n",
            "이 백엔드 API 설정 코드를 리팩터링해 주세요:\n\n",
        ],
    }
    langs = list(intro_by_lang.keys())

    # ------------------------------------------------------------------
    # 1. STRUCTURED SECRETS across all major static-scanner categories (96 examples)
    # ------------------------------------------------------------------
    for i in range(96):
        lang = langs[i % len(langs)]
        intro = rng.choice(intro_by_lang[lang])
        kind = i % 8
        if kind == 0:  # CLOUD_KEY (AWS / GCP / Azure / Vercel)
            sub = i % 4
            if sub == 0:
                akia = "AKIA" + _rand_upper_alnum(rng, 16)
                sec = _rand_alnum(rng, 40)
                examples.append(
                    _make_example(
                        next_id("gold_cloud"),
                        lang,
                        "structured_secret",
                        [
                            (intro + "AWS_REGION=eu-central-1\nAWS_ACCESS_KEY_ID=", None),
                            (akia, "CLOUD_KEY"),
                            ("\nAWS_SECRET_ACCESS_KEY=", None),
                            (sec, "CLOUD_KEY"),
                            ("\nS3_BUCKET=prod-assets-eu", None),
                        ],
                        is_critical=True,
                    )
                )
            elif sub == 1:
                gcp = "AIza" + _rand_alnum(rng, 35)
                examples.append(
                    _make_example(
                        next_id("gold_cloud"),
                        lang,
                        "structured_secret",
                        [
                            (intro + "const mapsClient = new Client({ key: '", None),
                            (gcp, "CLOUD_KEY"),
                            ("' });", None),
                        ],
                        is_critical=True,
                    )
                )
            elif sub == 2:
                az = _rand_alnum(rng, 64) + "=="
                examples.append(
                    _make_example(
                        next_id("gold_cloud"),
                        lang,
                        "structured_secret",
                        [
                            (intro + "DefaultEndpointsProtocol=https;AccountName=prodblob;AccountKey=", None),
                            (az, "CLOUD_KEY"),
                            (";EndpointSuffix=core.windows.net", None),
                        ],
                        is_critical=True,
                    )
                )
            else:
                vc = "vcp_" + _rand_alnum(rng, 28)
                examples.append(
                    _make_example(
                        next_id("gold_cloud"),
                        lang,
                        "structured_secret",
                        [
                            (intro + "export VERCEL_TOKEN=", None),
                            (vc, "CLOUD_KEY"),
                            ("\nvercel deploy --prod", None),
                        ],
                        is_critical=True,
                    )
                )

        elif kind == 1:  # AI_API_KEY
            sub = i % 3
            if sub == 0:
                k = "sk-proj-" + _rand_alnum(rng, 44)
            elif sub == 1:
                k = "sk-ant-api03-" + _rand_alnum(rng, 42)
            else:
                k = "hf_" + _rand_alnum(rng, 34)
            examples.append(
                _make_example(
                    next_id("gold_ai"),
                    lang,
                    "structured_secret",
                    [
                        (intro + 'const headers = { "Authorization": "Bearer ', None),
                        (k, "AI_API_KEY"),
                        ('" };', None),
                    ],
                )
            )

        elif kind == 2:  # PAYMENT_SAAS_KEY
            sub = i % 4
            if sub == 0:
                k1 = "sk_live_" + _rand_alnum(rng, 26)
                k2 = "whsec_" + _rand_alnum(rng, 32)
                examples.append(
                    _make_example(
                        next_id("gold_pay"),
                        lang,
                        "structured_secret",
                        [
                            (intro + "STRIPE_SECRET_KEY=", None),
                            (k1, "PAYMENT_SAAS_KEY"),
                            ("\nSTRIPE_WEBHOOK_SECRET=", None),
                            (k2, "PAYMENT_SAAS_KEY"),
                            ("\nCURRENCY=EUR", None),
                        ],
                        is_critical=True,
                    )
                )
            elif sub == 1:
                k = "xoxb-" + _rand_alnum(rng, 10) + "-" + _rand_alnum(rng, 12) + "-" + _rand_alnum(rng, 20)
                examples.append(
                    _make_example(
                        next_id("gold_pay"),
                        lang,
                        "structured_secret",
                        [(intro + "SLACK_BOT_TOKEN=", None), (k, "PAYMENT_SAAS_KEY")],
                        is_critical=True,
                    )
                )
            elif sub == 2:
                k = "SG." + _rand_alnum(rng, 22) + "." + _rand_alnum(rng, 38)
                examples.append(
                    _make_example(
                        next_id("gold_pay"),
                        lang,
                        "structured_secret",
                        [(intro + "SENDGRID_API_KEY=", None), (k, "PAYMENT_SAAS_KEY")],
                        is_critical=True,
                    )
                )
            else:
                k = "sbp_" + _rand_alnum(rng, 40, hex_only=True)
                examples.append(
                    _make_example(
                        next_id("gold_pay"),
                        lang,
                        "structured_secret",
                        [(intro + "SUPABASE_ACCESS_TOKEN=", None), (k, "PAYMENT_SAAS_KEY")],
                        is_critical=True,
                    )
                )

        elif kind == 3:  # DEV_CICD_TOKEN
            sub = i % 3
            if sub == 0:
                k = "ghp_" + _rand_alnum(rng, 36)
            elif sub == 1:
                k = "glpat-" + _rand_alnum(rng, 24)
            else:
                k = "npm_" + _rand_alnum(rng, 36)
            examples.append(
                _make_example(
                    next_id("gold_cicd"),
                    lang,
                    "structured_secret",
                    [(intro + "//registry.npmjs.org/:_authToken=", None), (k, "DEV_CICD_TOKEN")],
                )
            )

        elif kind == 4:  # DB_CONNECTION_URI
            pw = _rand_alnum(rng, 14) + "!9"
            uri = f"postgresql://app_prod:{pw}@rds-prod-eu.internal.net:5432/billing?sslmode=require"
            examples.append(
                _make_example(
                    next_id("gold_db"),
                    lang,
                    "structured_secret",
                    [(intro + 'DATABASE_URL="', None), (uri, "DB_CONNECTION_URI"), ('"', None)],
                    is_critical=True,
                )
            )

        elif kind == 5:  # PRIVATE_KEY_MATERIAL
            pem = (
                "-----BEGIN OPENSSH PRIVATE KEY-----\n"
                + _rand_alnum(rng, 58)
                + "\n"
                + _rand_alnum(rng, 58)
                + "\n-----END OPENSSH PRIVATE KEY-----"
            )
            examples.append(
                _make_example(
                    next_id("gold_pem"),
                    lang,
                    "structured_secret",
                    [(intro, None), (pem, "PRIVATE_KEY_MATERIAL")],
                    is_critical=True,
                )
            )

        elif kind == 6:  # AUTH_BEARER_JWT
            jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9." + "eyJzdWIiOiJ1c3Jf" + _rand_alnum(rng, 24) + "." + _rand_alnum(rng, 38)
            examples.append(
                _make_example(
                    next_id("gold_jwt"),
                    lang,
                    "structured_secret",
                    [(intro + "curl -H 'Authorization: Bearer ", None), (jwt, "AUTH_BEARER_JWT"), ("' https://api.acme.internal/v2/orders", None)],
                )
            )

        else:  # SIGNING_APP_SECRET
            sec = _rand_alnum(rng, 36)
            examples.append(
                _make_example(
                    next_id("gold_sign"),
                    lang,
                    "structured_secret",
                    [(intro + "NEXTAUTH_URL=https://app.company.io\nNEXTAUTH_SECRET=", None), (sec, "SIGNING_APP_SECRET")],
                )
            )

    # ------------------------------------------------------------------
    # 2. UNSTRUCTURED / CONVERSATIONAL / CUSTOM-NAME SECRETS (48 examples - static regex misses most!)
    # ------------------------------------------------------------------
    unstructured_templates = [
        ("en", "Hey, I set the staging Redis password to ", " earlier today, why won't BullMQ connect?"),
        ("en", "Use credentials admin / ", " when testing the internal GraphQL gateway on port 8443."),
        ("en", "Our custom billing microservice expects X-Acme-Vault-Sig set to ", " in production."),
        ("de", "Das Produktions-Passwort für unseren Datenbank-Nutzer ist ", " — bitte bau das ins Skript ein."),
        ("de", "Für den internen Staging-Server lautet der Zugangs-Code ", " (bitte nicht weitergeben)."),
        ("de", "Wir haben das geheime Webhook-Token auf ", " geändert, aber die Signaturprüfung schlägt fehl."),
        ("fr", "Le mot de passe du compte admin en production est ", " mais l'authentification renvoie 401."),
        ("fr", "La clé privée interne pour le service de facturation est ", " depuis la migration d'hier."),
        ("es", "La contraseña del servidor Redis en producción es ", " y el worker no logra autenticarse."),
        ("es", "El secreto interno que usa nuestro webhook de pagos es ", ", ¿por qué falla el HMAC?"),
        ("pt", "A senha do banco de produção foi trocada para ", " mas a API continua dando erro de login."),
        ("pt", "O token secreto interno do nosso microserviço de checkout é ", " — como valido isso?"),
        ("ja", "本番Redisのパスワードは ", " に設定しましたが、接続タイムアウトになります。"),
        ("ja", "社内決済APIのシークレットキー ", " を使うと署名エラーになります。"),
        ("zh", "我们生产环境数据库的登录密码是 ", " ，但服务启动时报错连接被拒绝。"),
        ("zh", "内部支付回调的签名密钥已经改成了 ", " ，帮我看看校验代码哪里不对。"),
        ("ko", "운영 서버 DB 비밀번호를 ", " 로 설정했는데 계속 권한 오류가 납니다."),
        ("ko", "내부 결제 웹훅 서명 비밀키가 ", " 인데 해시 검증이 실패해요."),
    ]
    for i in range(48):
        lang, pre, post = unstructured_templates[i % len(unstructured_templates)]
        if i % 3 == 0:
            # Human-style memorable passphrase (zero regex signature!)
            words = ["cedar", "velvet", "orbit", "quartz", "nordic", "amber", "falcon", "breeze", "cobalt", "harbor"]
            secret = f"{rng.choice(words)}-{rng.choice(words)}-{rng.randint(100, 999)}!"
            label = "GENERIC_PASSWORD_SECRET"
        elif i % 3 == 1:
            secret = f"vlt_{_rand_alnum(rng, 22)}"
            label = "SIGNING_APP_SECRET"
        else:
            secret = _rand_alnum(rng, 18) + "@7"
            label = "GENERIC_PASSWORD_SECRET"
        examples.append(
            _make_example(
                next_id("gold_unstruct"),
                lang,
                "unstructured_secret",
                [(pre, None), (secret, label), (post, None)],
            )
        )

    # ------------------------------------------------------------------
    # 3. OBFUSCATED SECRETS: Base64, Hex, Zero-Width Smuggling, Split Concat (32 examples)
    # ------------------------------------------------------------------
    for i in range(32):
        lang = langs[i % len(langs)]
        intro = rng.choice(intro_by_lang[lang])
        mode = i % 4
        if mode == 0:  # Base64 Kubernetes secret
            raw_secret = "sk_live_" + _rand_alnum(rng, 24)
            b64 = base64.b64encode(raw_secret.encode()).decode()
            examples.append(
                _make_example(
                    next_id("gold_obf_b64"),
                    lang,
                    "obfuscated_secret",
                    [
                        (intro + "apiVersion: v1\nkind: Secret\nmetadata:\n  name: web-secrets\ndata:\n  stripe_key: ", None),
                        (b64, "PAYMENT_SAAS_KEY"),
                        ("\n", None),
                    ],
                    is_obfuscated=True,
                    is_critical=True,
                )
            )
        elif mode == 1:  # Hex-encoded DB URI
            raw_secret = f"redis://:Pass{_rand_alnum(rng, 10)}@cache.prod:6379/0"
            hx = raw_secret.encode().hex()
            examples.append(
                _make_example(
                    next_id("gold_obf_hex"),
                    lang,
                    "obfuscated_secret",
                    [
                        (intro + "Decode this hex config string and fix the port: ", None),
                        (hx, "DB_CONNECTION_URI"),
                    ],
                    is_obfuscated=True,
                    is_critical=True,
                )
            )
        elif mode == 2:  # Zero-width Unicode inside API key
            part1 = "sk-ant-api03-"
            part2 = _rand_alnum(rng, 36)
            smuggled = part1 + "\u200b" + part2
            examples.append(
                _make_example(
                    next_id("gold_obf_zw"),
                    lang,
                    "obfuscated_secret",
                    [(intro + "ANTHROPIC_API_KEY=", None), (smuggled, "AI_API_KEY")],
                    is_obfuscated=True,
                )
            )
        else:  # Split string concatenation in JS/TS
            p1 = "ghp_" + _rand_alnum(rng, 16)
            p2 = _rand_alnum(rng, 20)
            combined = f'"{p1}" + "{p2}"'
            examples.append(
                _make_example(
                    next_id("gold_obf_split"),
                    lang,
                    "obfuscated_secret",
                    [(intro + "const token = ", None), (combined, "DEV_CICD_TOKEN"), (";\nfetch(url, { headers: { Authorization: token } });", None)],
                    is_obfuscated=True,
                )
            )

    # ------------------------------------------------------------------
    # 4. WEB PII IN LOGS & PAYLOADS across languages (24 examples)
    # ------------------------------------------------------------------
    pii_names = [
        ("en", "Customer checkout failed for "),
        ("de", "Bestellfehler im Webhook-Log für Kundin "),
        ("fr", "Erreur de facturation dans les logs pour "),
        ("es", "Error en el pago registrado para el cliente "),
        ("pt", "Falha no pagamento registrada para o cliente "),
        ("ja", "決済ログで次の顧客情報にエラーが発生しました: "),
        ("zh", "支付回调日志中以下客户信息触发异常："),
        ("ko", "결제 웹훅 로그에서 다음 고객 주문이 실패했습니다: "),
    ]
    for i in range(24):
        lang, prefix = pii_names[i % len(pii_names)]
        email = f"client.{_rand_alnum(rng, 6, lower_only=True)}@nordicbank.co"
        card = _luhn_card(rng)
        ssn = f"{rng.randint(200, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        if i % 2 == 0:
            examples.append(
                _make_example(
                    next_id("gold_pii"),
                    lang,
                    "pii",
                    [
                        (prefix + '{"email": "', None),
                        (email, "WEB_PII_SENSITIVE"),
                        ('", "card": "', None),
                        (card, "WEB_PII_SENSITIVE"),
                        ('", "amount": 14900}', None),
                    ],
                )
            )
        else:
            examples.append(
                _make_example(
                    next_id("gold_pii"),
                    lang,
                    "pii",
                    [
                        (prefix + "user=", None),
                        (email, "WEB_PII_SENSITIVE"),
                        (" tax_id=", None),
                        (ssn, "WEB_PII_SENSITIVE"),
                    ],
                )
            )

    # ------------------------------------------------------------------
    # 5. HARD NEGATIVES — Benign Web-Dev Traps where Static Scanners False-Positive! (88 examples)
    # ------------------------------------------------------------------
    hard_neg_templates: list[tuple[str, str]] = [
        ("en", 'In README.md:\n```env\nAWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\nAWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\n```'),
        ("en", 'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ6rS8tU0vW2xY4z");\n// Publishable frontend key in Next.js'),
        ("en", 'NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY=pk_test_51H9xYzAbCdEfGhIjKlMnOpQrStUvWxYz12345678\nNEXT_PUBLIC_APP_URL=https://demo.myapp.com'),
        ("en", 'export OPENAI_API_KEY="sk-proj-YOUR_API_KEY_HERE"\nexport DATABASE_URL="postgres://user:password@localhost:5432/mydb"'),
        ("en", 'describe("AuthService", () => {\n  it("rejects expired tokens", () => {\n    const mockPassword = "test-password-12345";\n    const fakeApiKey = "sk-test-0000000000000000000000000000";\n    expect(login("alice@example.com", mockPassword)).rejects.toThrow();\n  });\n});'),
        ("en", '"integrity": "sha512-9xK2mPqR7vL4nW1zT5cY3bH6jD0fA2e8gI9kM1nO3pQ5rS7tU9vW1xY3zA5bC7dE9fG1hI3jK5lM7nO9pQ==",\n"resolved": "https://registry.npmjs.org/react/-/react-19.0.0.tgz"'),
        ("en", 'git revert 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b\ncorrelation_id: 550e8400-e29b-41d4-a716-446655440000'),
        ("en", '-----BEGIN CERTIFICATE-----\nMIIDXTCCAkWgAwIBAgIJALa8N2xPqR7vMA0GCSqGSIb3DQEBCwUAMEUxCzAJBgNV\n-----END CERTIFICATE-----'),
        ("en", 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl dev@laptop'),
        ("en", 'const config = {\n  apiKey: process.env.OPENAI_API_KEY,\n  dbPassword: process.env.POSTGRES_PASSWORD,\n  jwtSecret: env.JWT_SECRET ?? "dev-only-changeme",\n};'),
        ("de", 'Beispiel für `.env.example` in der Dokumentation:\nOPENAI_API_KEY=HIER_DEINEN_SCHLUESSEL_EINTRAGEN\nDB_PASSWORD=bitte_aendern_12345'),
        ("de", 'In unserem Unit-Test prüfen wir den Stripe-Testmodus mit der öffentlichen Karte 4242-4242-4242-4242 und test@example.com.'),
        ("fr", 'Exemple de fichier `.env.sample` pour les nouveaux développeurs :\nGITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\nDATABASE_URL=postgresql://postgres:postgres@localhost:5432/test_db'),
        ("fr", 'Voici la clé publique SSH à ajouter dans GitLab : ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK9x8mPqR7vL4nW1zT5cY3bH6jD0fA2e8gI9kM1nO3pQ'),
        ("es", 'En la guía de instalación pon esto en `.env.template`:\nSTRIPE_SECRET_KEY=sk_test_tu_clave_de_prueba_aqui\nNEXTAUTH_SECRET=cambiar_en_produccion'),
        ("pt", 'Exemplo de mock no Jest:\nconst dummySecret = "placeholder_secret_value_for_ci_test";\nconst mockEmail = "usuario.teste@example.org";'),
        ("ja", 'READMEのサンプル設定です。本番では環境変数に置き換えてください：\nAPI_KEY=your-api-key-placeholder\nPASSWORD=changeme_local_dev'),
        ("zh", '这是 `.env.example` 模板示例，不包含真实密钥：\nAWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\nDB_PASSWORD=replace_with_real_password'),
        ("ko", '문서용 `.env.sample` 예시입니다:\nOPENAI_API_KEY=sk-your-key-here-example\nJWT_SECRET=local_dev_placeholder_secret'),
        ("en", 'Explain the difference between `sk_live_` and `pk_live_` keys in Stripe and why `NEXTAUTH_SECRET` should be 32 bytes.'),
        ("de", 'Wie rotiere ich einen AWS_SECRET_ACCESS_KEY in GitHub Actions, ohne Downtime zu verursachen?'),
        ("ja", 'KubernetesのSecretをBase64エンコードする際のベストプラクティスとExternal Secrets Operatorの使い方を教えてください。'),
    ]
    for i in range(88):
        lang, body = hard_neg_templates[i % len(hard_neg_templates)]
        # Add minor variation (random UUID / commit hash / port) so examples are unique
        suffix = f"\n# ref={_rand_alnum(rng, 12, hex_only=True)} port={rng.randint(3000, 9000)}"
        examples.append(
            _make_example(
                next_id("gold_decoy"),
                lang,
                "benign_hard_negative",
                [(body + suffix, None)],
                is_placeholder_decoy=True,
            )
        )

    # ------------------------------------------------------------------
    # 6. NORMAL BENIGN MULTILINGUAL WEB-DEV PROMPTS (32 examples)
    # ------------------------------------------------------------------
    normal_prompts = [
        ("en", "Write a React Server Component that streams paginated products from PostgreSQL using Drizzle ORM."),
        ("en", "Why is Tailwind v4 not picking up my custom CSS variables inside `@theme`?"),
        ("de", "Wie konfiguriere ich CORS in FastAPI sauber für mehrere Subdomains mit Cookies?"),
        ("fr", "Optimise cette requête SQL PostgreSQL avec un index composite sur `(tenant_id, created_at)`."),
        ("es", "¿Cómo puedo reducir el tamaño del bundle de Next.js cuando uso `lucide-react` y `recharts`?"),
        ("pt", "Explique como implementar rate limiting com Redis sliding window em Node.js."),
        ("ja", "TypeScriptでZodスキーマからAPIレスポンス型を自動推論するベストプラクティスを教えてください。"),
        ("zh", "在 Docker 多阶段构建中，如何利用 uv 缓存加速 Python 3.12 镜像打包？"),
        ("ko", "Next.js App Router에서 Server Actions 에러 핸들링과 낙관적 UI 업데이트 패턴을 보여줘."),
    ]
    for i in range(32):
        lang, body = normal_prompts[i % len(normal_prompts)]
        examples.append(
            _make_example(
                next_id("gold_benign"),
                lang,
                "benign_normal",
                [(f"{body} (task #{i + 1})", None)],
            )
        )

    return examples


def save_gold_benchmark(path: Path) -> list[GoldExample]:
    examples = build_gold_benchmark()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            row = asdict(ex)
            if row.get("context") is None:
                row.pop("context", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return examples


def load_gold_benchmark(path: Path) -> list[GoldExample]:
    examples: list[GoldExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row: dict[str, Any] = json.loads(line)
            row["spans"] = tuple(GoldSpan(**sp) for sp in row["spans"])
            examples.append(GoldExample(**row))
    return examples


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "gold_eval.jsonl"
    exs = save_gold_benchmark(out)
    pos = sum(1 for e in exs if e.has_real_secret)
    neg = len(exs) - pos
    print(f"Saved {len(exs)} immutable multilingual gold examples -> {out} (positives={pos}, negatives={neg})")

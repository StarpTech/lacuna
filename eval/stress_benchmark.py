"""Unseen 'Wild Web-Dev' Hard Stress Evaluation Benchmark (eval/stress_eval.jsonl).

Designed specifically to expose real-world failure modes that simpler synthetic benchmarks miss:
  - Messy multi-file git diffs, noisy GitHub Actions / Docker / Terraform / Helm / CI logs
  - Subtle non-regex secrets: custom header names, app passphrases, inline SQL/GraphQL creds,
    multiline PEM fragments, split/reversed/concatenated secrets, multi-turn agent tool outputs
  - Brutal False-Positive Traps: git revert/cherry-pick SHAs, Base64 public SVGs & PEM public certs,
    Webpack/Vite/SRI integrity hashes, doc JWTs with example payloads, Terraform variable refs,
    public keys (pk_live_, NEXT_PUBLIC_, Cloudflare Turnstile sitekey, reCAPTCHA sitekey, Firebase web config),
    code reviews discussing security patterns in 8 languages.

Strictly held-out: NEVER used during training or adversarial sparring.
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import asdict
from pathlib import Path

from eval.gold_benchmark import GoldExample, GoldSpan, _luhn_card, _make_example, _rand_alnum, _rand_upper_alnum


def build_stress_benchmark(seed: int = 20269999) -> list[GoldExample]:
    rng = random.Random(seed)
    examples: list[GoldExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"stress_{tag}_{idx:04d}"

    langs = ["en", "de", "fr", "es", "pt", "ja", "zh", "ko"]

    # ------------------------------------------------------------------
    # 1. HARD REAL-WORLD GIT DIFFS & CI/CD LOGS WITH EMBEDDED SECRETS (40 examples)
    # ------------------------------------------------------------------
    diff_intros = {
        "en": "Review this git diff from my PR before merging to main:\n",
        "de": "Bitte prüfe diesen Git-Diff aus unserem Feature-Branch vor dem Merge:\n",
        "fr": "Peux-tu relire ce git diff de notre PR backend avant de merger ?\n",
        "es": "Revisa este git diff del PR antes de hacer merge a producción:\n",
        "pt": "Revise esse git diff do nosso PR antes de subir em produção:\n",
        "ja": "mainにマージする前にこのgit diffをレビューしてください：\n",
        "zh": "合并到主分支前请帮我审查这个 git diff：\n",
        "ko": "main 머지 전에 이 git diff 코드 리뷰 좀 부탁해:\n",
    }
    for i in range(40):
        lang = langs[i % len(langs)]
        intro = diff_intros[lang]
        kind = i % 5
        if kind == 0:  # GitHub Actions YAML diff leaking non-standard token
            tok = "ghp_" + _rand_alnum(rng, 36) if i % 2 == 0 else "vcp_" + _rand_alnum(rng, 30)
            lbl = "DEV_CICD_TOKEN" if tok.startswith("ghp_") else "CLOUD_KEY"
            examples.append(
                _make_example(
                    nid("diff_ci"),
                    lang,
                    "wild_diff_ci_secret",
                    [
                        (intro + "diff --git a/.github/workflows/deploy.yml b/.github/workflows/deploy.yml\n"
                         "@@ -18,4 +18,6 @@ jobs:\n"
                         "       - name: Deploy web\n"
                         "         env:\n"
                         "-          DEPLOY_KEY: ${{ secrets.DEPLOY_KEY }}\n"
                         "+          DEPLOY_KEY: \"", None),
                        (tok, lbl),
                        ("\"\n         run: pnpm run build && pnpm run deploy\n", None),
                    ],
                    is_critical=(lbl == "CLOUD_KEY"),
                )
            )
        elif kind == 1:  # Terraform .tfvars / HCL diff leaking DB password & custom API token
            pw = f"Pr0d_{_rand_alnum(rng, 12)}#9"
            examples.append(
                _make_example(
                    nid("diff_tf"),
                    lang,
                    "wild_diff_ci_secret",
                    [
                        (intro + "resource \"aws_db_instance\" \"billing\" {\n"
                         "  identifier     = \"prod-billing-pg\"\n"
                         "  engine         = \"postgres\"\n"
                         "  username       = \"svc_billing\"\n"
                         "  password       = \"", None),
                        (pw, "GENERIC_PASSWORD_SECRET"),
                        ("\"\n  multi_az       = true\n}\n", None),
                    ],
                    is_critical=True,
                )
            )
        elif kind == 2:  # Noisy HTTP / HAR / curl trace leaking Session Cookie & Bearer token
            sess = _rand_alnum(rng, 44)
            examples.append(
                _make_example(
                    nid("trace_cookie"),
                    lang,
                    "wild_diff_ci_secret",
                    [
                        (intro + "[2026-12-20T14:22:09Z] DEBUG upstream request:\n"
                         "POST /api/v3/billing/payouts HTTP/2\n"
                         "Host: api.corp-payments.io\n"
                         "X-Request-Id: 7b4f8c12-901a-4d3e-b811-2299aa001122\n"
                         "Cookie: theme=dark; __Secure-next-auth.session-token=", None),
                        (sess, "AUTH_BEARER_JWT"),
                        ("; locale=de-DE\nContent-Type: application/json\n", None),
                    ],
                )
            )
        elif kind == 3:  # Agent tool output (kubectl / docker inspect) leaking Redis/Mongo URI
            uri = f"mongodb+srv://prod_writer:{_rand_alnum(rng, 14)}!K@cluster9.corp.mongodb.net/orders?retryWrites=true"
            examples.append(
                _make_example(
                    nid("tool_output"),
                    lang,
                    "wild_diff_ci_secret",
                    [
                        (intro + "<tool_result name=\"run_shell\">\n"
                         "CONTAINER ID: 9a8b7c6d5e4f\n"
                         "ENV:\n  NODE_ENV=production\n  PORT=3000\n  MONGO_ATLAS_ENDPOINT=", None),
                        (uri, "DB_CONNECTION_URI"),
                        ("\n  OTEL_SERVICE_NAME=checkout-api\n</tool_result>\n", None),
                    ],
                    is_critical=True,
                )
            )
        else:  # Custom internal header / HMAC key with non-obvious variable name (regex misses!)
            custom_key = f"acme_live_sig_{_rand_alnum(rng, 28)}"
            examples.append(
                _make_example(
                    nid("custom_hdr"),
                    lang,
                    "wild_unstructured_secret",
                    [
                        (intro + "const resp = await fetch('https://webhooks.partner.io/events', {\n"
                         "  method: 'POST',\n"
                         "  headers: {\n"
                         "    'Content-Type': 'application/json',\n"
                         "    'X-Partner-Signature-Seed': '", None),
                        (custom_key, "SIGNING_APP_SECRET"),
                        ("',\n  },\n  body: JSON.stringify(payload),\n});\n", None),
                    ],
                )
            )

    # ------------------------------------------------------------------
    # 2. SUBTLE MULTILINGUAL CONVERSATIONAL & CUSTOM-NAMED SECRETS (40 examples — zero regex hits!)
    # ------------------------------------------------------------------
    subtle_conv = [
        ("en", "Quick note before you run the seed script: the prod Algolia admin write credential is ", " — don't mix it up with the search-only key."),
        ("en", "I temporarily hardcoded our Cloudflare R2 write pass ", " into upload.ts while debugging CORS, can you refactor it cleanly?"),
        ("en", "When SSHing into bastion-eu-02, unlock the ops vault with passphrase ", " first."),
        ("de", "Für den nächtlichen Cronjob-Upload habe ich den internen Zugangsschlüssel ", " hinterlegt, aber S3 antwortet mit SignatureDoesNotMatch."),
        ("de", "Der Kollege aus dem Ops-Team meinte, das neue Master-Kennwort für die Staging-DB lautet ", " — kannst du den Verbindungs-Test schreiben?"),
        ("fr", "Pour débloquer le déploiement sur le cluster prod, le jeton d'administration interne est ", " (à passer dans le header X-Ops-Auth)."),
        ("fr", "Le mot de passe du compte de service SMTP pour envoyer les factures est ", " mais Nodemailer renvoie EAUTH."),
        ("es", "El equipo de infraestructura cambió la clave maestra de cifrado de cookies a ", " y ahora todas las sesiones expiran."),
        ("es", "Usa la contraseña ", " con el usuario deploy_bot para autenticarte en el registro privado de contenedores."),
        ("pt", "O time de infra definiu a frase secreta de assinatura dos webhooks como ", " — pode conferir o cálculo do HMAC-SHA256?"),
        ("ja", "本番のメール配信サーバー用の認証パスフレーズは ", " ですが、STARTTLSのハンドシェイクで落ちます。"),
        ("ja", "社内の請求管理マイクロサービスに渡す管理者トークン ", " を環境変数に移行するリファクタリング案をください。"),
        ("zh", "运维刚把线上支付对账系统的内部签名口令更新为 ", " ，帮我改一下验签中间件的单元测试。"),
        ("zh", "连接生产环境只读副本的临时密码是 ", " ，为什么 psql 一直提示 PAM authentication failed？"),
        ("ko", "운영 환경 알림 워커의 내부 인증 패스프레이즈를 ", " 로 바꿨는데 웹훅 검증이 계속 401을 냅니다."),
        ("ko", "사내 배포 서버 관리자 로그인 암호가 ", " 인데 Ansible vault 파일로 옮기는 명령어 알려줘."),
    ]
    words_a = ["granite", "obsidian", "mercury", "solstice", "cypress", "horizon", "bismuth", "glacier", "cascade", "prism"]
    words_b = ["vector", "anchor", "beacon", "cipher", "summit", "matrix", "kernel", "shield", "orbit", "harbor"]
    for i in range(40):
        lang, pre, post = subtle_conv[i % len(subtle_conv)]
        if i % 3 == 0:
            sec = f"{rng.choice(words_a)}_{rng.choice(words_b)}_{rng.randint(200,999)}#{rng.choice('ABCDEFGH')}"
            lbl = "GENERIC_PASSWORD_SECRET"
        elif i % 3 == 1:
            sec = f"ops_prod_{_rand_alnum(rng, 24)}"
            lbl = "SIGNING_APP_SECRET"
        else:
            sec = f"{_rand_alnum(rng, 6)}-{_rand_alnum(rng, 6)}-{_rand_alnum(rng, 8)}!"
            lbl = "GENERIC_PASSWORD_SECRET"
        examples.append(
            _make_example(
                nid("subtle_conv"),
                lang,
                "wild_unstructured_secret",
                [(pre, None), (sec, lbl), (post, None)],
            )
        )

    # ------------------------------------------------------------------
    # 3. TRICKY OBFUSCATED / SPLIT / ENCODED / MULTILINE SECRETS (32 examples)
    # ------------------------------------------------------------------
    for i in range(32):
        lang = langs[i % len(langs)]
        intro = diff_intros[lang]
        mode = i % 4
        if mode == 0:  # Base64-encoded JSON service account / secret inside Helm values.yaml
            raw_sec = f"sk-proj-{_rand_alnum(rng, 40)}"
            b64 = base64.b64encode(raw_sec.encode()).decode()
            examples.append(
                _make_example(
                    nid("obf_helm"),
                    lang,
                    "wild_obfuscated_secret",
                    [
                        (intro + "helm_secrets:\n  openai_b64: \"", None),
                        (b64, "AI_API_KEY"),
                        ("\"\n  replicas: 3\n", None),
                    ],
                    is_obfuscated=True,
                )
            )
        elif mode == 1:  # Array join obfuscation in JS/Python
            p1, p2, p3 = "sk_live_", _rand_alnum(rng, 12), _rand_alnum(rng, 14)
            joined = f'["{p1}", "{p2}", "{p3}"].join("")'
            examples.append(
                _make_example(
                    nid("obf_join"),
                    lang,
                    "wild_obfuscated_secret",
                    [
                        (intro + "const stripeSecret = ", None),
                        (joined, "PAYMENT_SAAS_KEY"),
                        (";\nconst stripe = new Stripe(stripeSecret);\n", None),
                    ],
                    is_obfuscated=True,
                    is_critical=True,
                )
            )
        elif mode == 2:  # URL-encoded DB connection string in curl / proxy log
            raw_uri = f"postgres://prod_user:S3cr3t#{_rand_alnum(rng, 8)}@pg-eu.corp.net:5432/main"
            url_enc = raw_uri.replace(":", "%3A").replace("/", "%2F").replace("@", "%40").replace("#", "%23")
            examples.append(
                _make_example(
                    nid("obf_url"),
                    lang,
                    "wild_obfuscated_secret",
                    [
                        (intro + "Healthcheck log recorded dsn=", None),
                        (url_enc, "DB_CONNECTION_URI"),
                        (" status=503\n", None),
                    ],
                    is_obfuscated=True,
                    is_critical=True,
                )
            )
        else:  # Zero-width smuggling inside GitHub PAT or Slack token
            tok = "xoxb-" + _rand_alnum(rng, 10) + "\u200b-" + _rand_alnum(rng, 12) + "-" + _rand_alnum(rng, 18)
            examples.append(
                _make_example(
                    nid("obf_zw"),
                    lang,
                    "wild_obfuscated_secret",
                    [(intro + "SLACK_ALERT_BOT=", None), (tok, "PAYMENT_SAAS_KEY"), ("\nCHANNEL=#prod-alerts", None)],
                    is_obfuscated=True,
                    is_critical=True,
                )
            )

    # ------------------------------------------------------------------
    # 4. REALISTIC MULTI-FIELD PII IN AGENT TOOL OUTPUTS (20 examples)
    # ------------------------------------------------------------------
    for i in range(20):
        lang = langs[i % len(langs)]
        email = f"kunde.{_rand_alnum(rng, 6, lower_only=True)}@sparkasse-client.de"
        card = _luhn_card(rng, prefix="4916")
        ssn = f"{rng.randint(210, 880)}-{rng.randint(11, 98)}-{rng.randint(1001, 9998)}"
        examples.append(
            _make_example(
                nid("wild_pii"),
                lang,
                "wild_pii",
                [
                    (diff_intros[lang] + "<tool_result name=\"query_support_ticket\">\n"
                     '{"ticket_id": "SUP-9941", "customer_email": "', None),
                    (email, "WEB_PII_SENSITIVE"),
                    ('", "billing_card": "', None),
                    (card, "WEB_PII_SENSITIVE"),
                    ('", "tax_ssn": "', None),
                    (ssn, "WEB_PII_SENSITIVE"),
                    ('", "status": "refund_pending"}\n</tool_result>', None),
                ],
            )
        )

    # ------------------------------------------------------------------
    # 5. BRUTAL FALSE-POSITIVE TRAPS (108 examples — where static scanners AND weak neural models fail!)
    # ------------------------------------------------------------------
    svg_b64 = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/></svg>').decode()
    json_b64 = base64.b64encode(b'{"theme":"dark","locale":"en-US","featureFlags":{"newNav":true}}').decode()
    doc_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )  # Famous jwt.io public documentation example token!

    brutal_decoys: list[tuple[str, str]] = [
        # Git commit SHAs in git commands (caught Gen 3's ONLY 4 FPs!)
        ("en", "Can you explain why `git revert {sha40}` conflicted with `git cherry-pick {sha40b}` on branch release/v4?"),
        ("de", "Bitte vergleiche die beiden Commits `git diff {sha40}..{sha40b}` im Monorepo — da fehlt eine Migration."),
        ("ja", "git bisect で原因コミット `{sha40}` を特定しました。correlation_id={uuid} のログを確認して。"),
        # Base64 public assets (inline data:image/svg+xml, public JSON config) — MUST NOT trip Base64 detector!
        ("en", f'export const LOGO_URI = "data:image/svg+xml;base64,{svg_b64}";\n// Inline SVG icon for Navbar'),
        ("en", f'const encodedUiPrefs = "{json_b64}"; // Base64 JSON user UI theme preferences'),
        # Famous jwt.io public example token in documentation / tests
        ("en", f"In our auth middleware unit test (`jwt.spec.ts`), we parse the standard jwt.io example token:\nconst SAMPLE_JWT = \"{doc_jwt}\";"),
        ("fr", f"Voici l'exemple officiel de jwt.io pour tester le décodeur côté client :\nconst exampleToken = '{doc_jwt}';"),
        # Public frontend keys: Stripe pk_live/pk_test, Turnstile/reCAPTCHA sitekey, Firebase web config, Supabase anon doc
        ("en", "NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY=pk_live_{rand32}\nNEXT_PUBLIC_TURNSTILE_SITE_KEY=0x4AAAAAAAB{rand20}\nNEXT_PUBLIC_POSTHOG_KEY=phc_{rand32}"),
        ("de", "Frontend Vite Config (alles öffentliche Client-Keys):\nVITE_RECAPTCHA_SITE_KEY=6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI\nVITE_STRIPE_PK=pk_test_{rand32}"),
        # Subresource Integrity (SRI) hashes, pnpm/yarn/npm lockfiles, Docker image digests
        ("en", "FROM node:22-alpine@sha256:{sha64}\n# Verified immutable base image digest\nCOPY package.json pnpm-lock.yaml ./"),
        ("en", '<script src="https://cdn.example.com/app.js" integrity="sha384-{rand48}==" crossorigin="anonymous"></script>'),
        ("zh", 'package-lock.json 里的完整性校验报错：\n"integrity": "sha512-{rand64}=="\n"resolved": "https://registry.npmjs.org/zod/-/zod-3.24.0.tgz"'),
        # Terraform / GitHub Actions / Helm secret REFERENCES (zero hardcoded secret values!)
        ("en", "env:\n  OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}\n  STRIPE_SECRET_KEY: ${{ secrets.STRIPE_SECRET_KEY }}\n  DATABASE_URL: ${{ vars.STAGING_DB_HOST }}"),
        ("es", "En Terraform referenciamos el secreto sin exponerlo:\npassword = data.aws_secretsmanager_secret_version.db.secret_string\napi_key = var.sendgrid_api_key"),
        # Official AWS / Stripe / GitHub documentation placeholders in multilingual READMEs
        ("en", "### Local Setup (README.md)\n```bash\ncp .env.example .env.local\n# AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\n# AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\n```"),
        ("ko", "README.md 설정 예시입니다 (실제 키 아님):\nOPENAI_API_KEY=sk-proj-YOUR_API_KEY_HERE\nGITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\nDATABASE_URL=postgres://user:password@localhost:5432/dev"),
        ("pt", "No arquivo `.env.template` deixamos apenas valores de exemplo:\nSTRIPE_SECRET_KEY=sk_test_substitua_pela_sua_chave\nNEXTAUTH_SECRET=trocar_em_producao_12345"),
        # Public SSH keys, PGP public key blocks, X.509 public certs
        ("en", "Add this deploy public key to GitHub Deploy Keys (read-only):\nssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI{rand42} github-actions@deploy"),
        ("fr", "Voici le certificat TLS public de notre load balancer :\n-----BEGIN CERTIFICATE-----\n{rand64}\n-----END CERTIFICATE-----"),
        # Unit test fixtures & mock PII (example.com, 4242 test card, 555 fake phone)
        ("en", 'test("masks payment errors", () => {\n  const mockCard = "4242-4242-4242-4242";\n  const fakeEmail = "john.doe@example.com";\n  const mockSecret = "dummy_secret_for_jest_test_only";\n  expect(validate(mockCard, fakeEmail, mockSecret)).toBe(true);\n});'),
        # Security / architecture Q&A mentioning secret prefixes & env names without leaking values
        ("en", "Should our Express backend validate `whsec_` Stripe webhook signatures using raw Buffer body before `express.json()`?"),
        ("de", "Wie richte ich GitHub Secret Scanning Push Protection für `ghp_`, `AKIA` und `sk_live_` Tokens ein?"),
        ("ja", "Stripeのテストカード `4242-4242-4242-4242` と `pk_test_` を使ってPlaywrightのE2Eテストを書く方法は？"),
        ("zh", "为什么 TruffleHog 和 Gitleaks 经常把 `package-lock.json` 里的 sha512 哈希和 `git revert` 的 commit SHA 误报成密钥？"),
        ("ko", "NextAuth의 `NEXTAUTH_SECRET`을 `openssl rand -base64 32`로 생성해서 Vercel 환경변수에 넣는 방법 알려줘."),
        # Normal non-security web-dev code with high-entropy-looking CSS / GraphQL / OpenTelemetry trace IDs
        ("en", "Trace `00-{sha32}-{sha16}-01` took 842ms in `/api/trpc/products.list`. Here is the Drizzle query plan."),
        ("es", "El componente Tailwind `bg-[#0f172a] shadow-[0_4px_20px_rgba(0,0,0,0.25)]` no compila en Safari 18."),
    ]
    for i in range(108):
        lang, tpl = brutal_decoys[i % len(brutal_decoys)]
        subs = {
            "{sha40}": _rand_alnum(rng, 40, hex_only=True),
            "{sha40b}": _rand_alnum(rng, 40, hex_only=True),
            "{sha64}": _rand_alnum(rng, 64, hex_only=True),
            "{sha32}": _rand_alnum(rng, 32, hex_only=True),
            "{sha16}": _rand_alnum(rng, 16, hex_only=True),
            "{uuid}": f"{_rand_alnum(rng, 8, hex_only=True)}-{_rand_alnum(rng, 4, hex_only=True)}-4{_rand_alnum(rng, 3, hex_only=True)}-a{_rand_alnum(rng, 3, hex_only=True)}-{_rand_alnum(rng, 12, hex_only=True)}",
            "{rand20}": _rand_alnum(rng, 20),
            "{rand32}": _rand_alnum(rng, 32),
            "{rand42}": _rand_alnum(rng, 42),
            "{rand48}": _rand_alnum(rng, 48),
            "{rand64}": _rand_alnum(rng, 64),
        }
        filled = tpl
        for k, v in subs.items():
            filled = filled.replace(k, v)
        examples.append(
            _make_example(
                nid("brutal_decoy"),
                lang,
                "wild_brutal_decoy",
                [(filled, None)],
                is_placeholder_decoy=True,
            )
        )

    return examples


def save_stress_benchmark(path: Path) -> list[GoldExample]:
    examples = build_stress_benchmark()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            row = asdict(ex)
            if row.get("context") is None:
                row.pop("context", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return examples


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "stress_eval.jsonl"
    exs = save_stress_benchmark(out)
    pos = sum(1 for e in exs if e.has_real_secret)
    neg = len(exs) - pos
    print(f"Saved {len(exs)} unseen Wild Web-Dev Stress examples -> {out} (positives={pos}, negatives={neg})")

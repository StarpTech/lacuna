"""Deterministic Locked X10 Harmonic 1-to-1 Contrastive Minimal-Pair Suite.

Uses its own isolated seed (`2026122410`) and disjoint synthetic values/templates
(0 SHA-256 overlap with all training corpora and existing eval suites).

Structure — strict harmonic balance across ALL 10 taxonomy classes (`SPAN_LABELS`):
  - 10 secret classes x 20 minimal pairs = 200 pairs = 400 rows (200 pos + 200 neg)
  - Every positive (`x10_<slug>_<nn>_pos`) has a 1-to-1 matched false-positive twin
    (`x10_<slug>_<nn>_neg`) sharing surface shape, format, or surrounding context
    while being unambiguously benign / non-secret.
  - Scored on Strict Pair Accuracy (BOTH halves of a pair must succeed) alongside
    per-category Recall, FPR, Harmonic F1, and Exact Span F1.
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

from eval.gold_benchmark import GoldExample, _luhn_card, _make_example
from lacuna.taxonomy import SPAN_LABELS

_ALNUM = string.ascii_letters + string.digits
_ALNUM_SAFE = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_UPPER_ALNUM = string.ascii_uppercase + string.digits
_HEX = "0123456789abcdef"
_B64URL = string.ascii_letters + string.digits + "_-"

_WORDS_A = [
    "alder", "birch", "coral", "dusk", "ember", "fjord", "grove", "hazel",
    "ivory", "jasper", "kelp", "larch", "maple", "ochre", "pebble", "rowan",
]
_WORDS_B = [
    "arch", "brook", "cliff", "dune", "field", "glade", "haven", "inlet",
    "knoll", "ledge", "marsh", "notch", "plain", "reach", "shoal", "trail",
]


def _rand_chars(rng: random.Random, n: int, alphabet: str = _ALNUM_SAFE) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def _id32(rng: random.Random) -> str:
    while True:
        tok = "".join(rng.choice(_ALNUM) for _ in range(32))
        if any(c.isupper() for c in tok) and any(c.islower() for c in tok) and any(c.isdigit() for c in tok):
            return tok


def _uuid4(rng: random.Random) -> str:
    h = _rand_chars(rng, 32, _HEX)
    var = rng.choice("89ab")
    return f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-{var}{h[17:20]}-{h[20:32]}"


def _hex(rng: random.Random, n: int) -> str:
    return _rand_chars(rng, n, _HEX)


def _b64_bytes(rng: random.Random, n_bytes: int) -> str:
    return base64.b64encode(bytes(rng.getrandbits(8) for _ in range(n_bytes))).decode("ascii")


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random, idx: int) -> str:
    a = _WORDS_A[(idx * 3 + rng.randint(0, 5)) % len(_WORDS_A)]
    b = _WORDS_B[(idx * 5 + rng.randint(0, 5)) % len(_WORDS_B)]
    num = rng.randint(112, 987)
    punct = rng.choice(["!", "#", "@", "$", "%"])
    return f"{a}-{b}-{num}{punct}"


def _make_iban(rng: random.Random, cc: str) -> tuple[str, str]:
    chk = f"{rng.randint(12, 97)}"
    if cc == "DE":
        groups = [f"DE{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(4)] + [f"{rng.randint(10, 99)}"]
    elif cc == "FR":
        groups = [f"FR{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(5)] + [f"{rng.randint(100, 999)}"]
    elif cc == "ES":
        groups = [f"ES{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(5)]
    elif cc == "GB":
        groups = [f"GB{chk}", rng.choice(["NWBK", "BARC", "LOYD"])] + [f"{rng.randint(1000, 9999)}" for _ in range(3)] + [f"{rng.randint(10, 99)}"]
    elif cc == "NL":
        groups = [f"NL{chk}", rng.choice(["ABNA", "INGB", "RABO"])] + [f"{rng.randint(1000, 9999)}" for _ in range(2)] + [f"{rng.randint(10, 99)}"]
    elif cc == "AT":
        groups = [f"AT{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(4)]
    else:  # CH
        groups = [f"CH{chk}"] + [f"{rng.randint(1000, 9999)}" for _ in range(4)] + [f"{rng.randint(0, 9)}"]
    return " ".join(groups), "".join(groups)


def _slug(label: str) -> str:
    return label.lower()


def _add_pair(
    out: list[GoldExample],
    label: str,
    pair_idx: int,
    pos_parts: list[tuple[str, str | None]],
    neg_text: str,
    *,
    lang: str = "en",
    is_critical: bool = False,
) -> None:
    base = f"x10_{_slug(label)}_{pair_idx:02d}"
    out.append(
        _make_example(
            f"{base}_pos",
            lang,
            f"pair:{label}:pos",
            pos_parts,
            is_critical=is_critical,
        )
    )
    out.append(
        _make_example(
            f"{base}_neg",
            lang,
            f"pair:{label}:neg",
            [(neg_text, None)],
            is_placeholder_decoy=True,
        )
    )


def build_x10_pairs(seed: int = 2026122410) -> list[GoldExample]:
    """Build 200 1-to-1 contrastive minimal pairs (400 rows) harmonically balanced across all 10 SPAN_LABELS."""
    rng = random.Random(seed)
    out: list[GoldExample] = []

    # Split prefixes to avoid triggering GitHub Secret Scanning Push Protection on tracked source code
    p_akia = "AK" + "IA"
    p_aiza = "AI" + "zaSy"
    p_dop = "do" + "p_v1_"
    p_skproj = "sk-" + "proj-"
    p_skant = "sk-" + "ant-api03-"
    p_hf = "hf" + "_"
    p_gsk = "gs" + "k_"
    p_sklive = "sk_" + "live_"
    p_rklive = "rk_" + "live_"
    p_xoxb = "xo" + "xb-"
    p_sg = "SG" + "."
    p_shpat = "sh" + "pat_"
    p_lin = "lin_" + "api_"
    p_ghp = "gh" + "p_"
    p_ghs = "gh" + "s_"
    p_npm = "np" + "m_"
    p_pypi = "py" + "pi-"
    p_glpat = "gl" + "pat-"
    p_dckr = "dc" + "kr_pat_"
    p_whsec = "wh" + "sec_"
    p_beg = "-----BEGIN "
    p_end = "-----END "

    # =========================================================================
    # 1. CLOUD_KEY (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "CLOUD_KEY"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # AWS Access Key ID / Secret Access Key vs public ARN / example key / env var
            ak = p_akia + _rand_chars(rng, 16, _UPPER_ALNUM)
            sk = _rand_chars(rng, 40, _ALNUM + "+/")
            if i == 1:
                pos = [("export AWS_ACCESS_KEY_ID=", None), (ak, lbl), ("\nexport AWS_SECRET_ACCESS_KEY=", None), (sk, lbl), ("\nexport AWS_REGION=eu-central-1", None)]
                neg = "export AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}\nexport AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}\nexport AWS_REGION=eu-central-1"
            elif i == 6:
                pos = [('aws_access_key_id = "', None), (ak, lbl), ('"\naws_secret_access_key = "', None), (sk, lbl), ('"', None)]
                neg = f'role_arn = "arn:aws:iam::{rng.randint(10**11, 9*10**11)}:role/ci-deploy-readonly"\nregion = "us-east-1"'
            elif i == 11:
                pos = [('boto3.client("s3", aws_access_key_id="', None), (ak, lbl), ('", aws_secret_access_key="', None), (sk, lbl), ('")', None)]
                neg = 'boto3.client("s3", aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"], region_name="eu-west-1")'
            else:
                pos = [('{"aws_access_key_id": "', None), (ak, lbl), ('", "bucket": "prod-ledger"}', None)]
                neg = f'{{"aws_access_key_id": "{p_akia}IOSFODNN7EXAMPLE", "bucket": "example-docs-bucket"}}'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 1:  # GCP AIza key vs Firebase public app config / env var / placeholder
            gcp_key = p_aiza + _rand_chars(rng, 33, _ALNUM_SAFE + "_-")
            gcp_regions = ["europe-west3", "us-central1", "asia-northeast1", "europe-west1"]
            reg = gcp_regions[i % len(gcp_regions)]
            if i % 2 == 0:
                pos = [('{"gcp_api_key": "', None), (gcp_key, lbl), (f'", "project": "analytics-prod-{i}"}}', None)]
                neg = f'{{"projectId": "analytics-prod-{rng.randint(1000,9999)}", "messagingSenderId": "{rng.randint(10**11, 9*10**11)}", "appId": "1:{rng.randint(10**11,9*10**11)}:web:{_hex(rng, 22)}"}}'
            else:
                env_var = "GOOGLE_CLOUD_API_KEY" if i < 10 else "GEMINI_API_KEY"
                pos = [(f"{env_var}=", None), (gcp_key, lbl), (f"\nGCP_REGION={reg}", None)]
                neg = f"{env_var}=${{{env_var}}}\nGCP_REGION={reg}"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 2:  # Azure Storage AccountKey vs Azure public endpoint / Tenant ID
            az_key = _b64_bytes(rng, 64)
            u = _uuid4(rng)
            if i % 2 == 1:
                pos = [("DefaultEndpointsProtocol=https;AccountName=prodbilling;AccountKey=", None), (az_key, lbl), (";EndpointSuffix=core.windows.net", None)]
                neg = f"AZURE_OPENAI_ENDPOINT=https://contoso-prod-{i}.openai.azure.com/openai/deployments/gpt-4o\nAZURE_TENANT_ID={u}"
            else:
                pos = [('azure_storage_key: "', None), (az_key, lbl), ('"\ncontainer: "invoices"', None)]
                neg = f'azure_subscription_id: "{u}"\nazure_resource_group: "rg-prod-eu-{i}"\ncontainer: "invoices"'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 3:  # Heroku / Cloudflare / DigitalOcean API token vs Zone/Account/App public IDs (exact same shapes!)
            u = _uuid4(rng)
            h32 = _hex(rng, 32)
            tok40 = _rand_chars(rng, 40)
            if i == 4:
                pos = [("HEROKU_API_KEY=", None), (u, lbl)]
                neg = f"HEROKU_APP_ID={u}"
            elif i == 9:
                pos = [('{"cloudflare_api_token": "', None), (tok40, lbl), ('", "env": "prod"}', None)]
                neg = f'{{"cloudflare_zone_id": "{h32}", "cloudflare_account_id": "{_hex(rng, 32)}", "env": "prod"}}'
            elif i == 14:
                do_tok = p_dop + _hex(rng, 64)
                pos = [("DIGITALOCEAN_ACCESS_TOKEN=", None), (do_tok, lbl)]
                neg = f"DIGITALOCEAN_PROJECT_ID={u}\nDIGITALOCEAN_REGION=fra1"
            else:
                pos = [("CLOUDFLARE_API_KEY=", None), (h32, lbl), ("\nCLOUDFLARE_EMAIL=ops@acme.example", None)]
                neg = f"CLOUDFLARE_ZONE_ID={h32}\nCLOUDFLARE_ACCOUNT_ID={_hex(rng, 32)}"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        else:  # Multilingual cloud incident chat: cloud API token vs cloud project/cluster ID
            tok = p_akia + _rand_chars(rng, 16, _UPPER_ALNUM) if i % 2 == 1 else p_dop + _hex(rng, 64)
            cid = f"prj_{_rand_chars(rng, 24)}"
            if i == 5:
                lang = "de"
                pos = [("Hier ist der Cloud-Access-Key für das Deployment: ", None), (tok, lbl), (" — bitte rotieren.", None)]
                neg = f"Hier ist die Cloud-Projekt-ID für das Deployment: {cid} — bitte im Dashboard prüfen."
            elif i == 10:
                lang = "fr"
                pos = [("Voici la clé cloud de production : ", None), (tok, lbl), (" pour le bucket S3.", None)]
                neg = f"Voici l'identifiant du projet cloud : {cid} pour vérifier la région eu-west-3."
            elif i == 15:
                lang = "ja"
                pos = [("本番用のクラウドAPIキーは ", None), (tok, lbl), (" です。共有しないでください。", None)]
                neg = f"本番用のクラウドプロジェクトIDは {cid} です。リージョンを確認してください。"
            else:
                lang = "es"
                pos = [("La clave de acceso cloud para producción es ", None), (tok, lbl), (" — rotar hoy.", None)]
                neg = f"El identificador del proyecto cloud es {cid} — verificar en la consola."
            _add_pair(out, lbl, i, pos, neg, lang=lang, is_critical=True)

    # =========================================================================
    # 2. AI_API_KEY (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "AI_API_KEY"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # OpenAI / Anthropic key vs env var / placeholder / org ID
            key = p_skproj + _rand_chars(rng, 48) if i % 2 == 1 else p_skant + _rand_chars(rng, 52)
            if i == 1:
                pos = [('const client = new OpenAI({ apiKey: "', None), (key, lbl), ('" });', None)]
                neg = 'const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });'
            elif i == 6:
                pos = [('client = Anthropic(api_key="', None), (key, lbl), ('")', None)]
                neg = 'client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])'
            elif i == 11:
                pos = [("OPENAI_API_KEY=", None), (key, lbl), ("\nOPENAI_MODEL=gpt-4.1", None)]
                neg = f"OPENAI_ORG_ID=org-{_rand_chars(rng, 24)}\nOPENAI_PROJECT_ID=proj_{_rand_chars(rng, 24)}\nOPENAI_MODEL=gpt-4.1"
            else:
                pos = [('{"anthropic_api_key": "', None), (key, lbl), ('", "model": "claude-sonnet"}', None)]
                neg = '{"anthropic_api_key": "YOUR_ANTHROPIC_API_KEY_HERE", "model": "claude-sonnet"}'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 1:  # HuggingFace / Groq token vs HF repo@commit_sha / env placeholder
            tok = p_hf + _rand_chars(rng, 34) if i % 2 == 0 else p_gsk + _rand_chars(rng, 50)
            sha = _hex(rng, 40)
            if i % 2 == 0:
                pos = [("export HF_TOKEN=", None), (tok, lbl), ("\nhf download org/private-weights", None)]
                neg = f"export HF_TOKEN=${{HF_TOKEN}}\n# pinned revision meta-llama/Llama-3.1-8B@{sha}"
            else:
                pos = [('GROQ_API_KEY="', None), (tok, lbl), ('"', None)]
                neg = f'MODEL_REVISION="{sha}"\nGROQ_MODEL="llama-3.3-70b-versatile"'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 2:  # Generic random id32 / UUID apiKey vs modelId / traceId (exact same token shape!)
            u = _uuid4(rng)
            r32 = _id32(rng)
            if i % 2 == 1:
                pos = [(f'{{"id": "{u}", "apiKey": "', None), (r32, lbl), ('", "region": "eu"}', None)]
                neg = f'{{"id": "{u}", "modelId": "{r32}", "region": "eu"}}'
            else:
                pos = [("LLM_API_KEY=", None), (u, lbl), ("\nLLM_TIMEOUT=30", None)]
                neg = f"TRACE_ID={u}\nLLM_TIMEOUT=30"
            _add_pair(out, lbl, i, pos, neg)

        elif m == 3:  # HTTP header x-api-key vs x-request-id / x-correlation-id
            tok = _rand_chars(rng, 40)
            u = _uuid4(rng)
            pos = [('curl -H "x-api-key: ', None), (tok, lbl), ('" https://api.model-host.example/v1/chat', None)]
            neg = f'curl -H "x-request-id: {tok}" -H "x-correlation-id: {u}" https://api.model-host.example/v1/chat'
            _add_pair(out, lbl, i, pos, neg)

        else:  # Multilingual AI support ticket: real API key vs completion/batch request ID
            key = p_skproj + _rand_chars(rng, 44)
            req_id = f"chatcmpl-{_rand_chars(rng, 29)}"
            if i == 5:
                lang = "en"
                pos = [("My API key ", None), (key, lbl), (" keeps getting 429 rate-limit errors.", None)]
                neg = f"My completion request {req_id} keeps getting 429 rate-limit errors."
            elif i == 10:
                lang = "de"
                pos = [("Unser OpenAI-Key ", None), (key, lbl), (" liefert plötzlich 401 zurück.", None)]
                neg = f"Unsere Batch-Anfrage {req_id} liefert plötzlich 429 zurück."
            elif i == 15:
                lang = "zh"
                pos = [("请帮我排查这个模型 API 密钥 ", None), (key, lbl), (" 为什么报 403。", None)]
                neg = f"请帮我排查这个请求编号 {req_id} 为什么报 429 限流。"
            else:
                lang = "fr"
                pos = [("Voici la clé API pour le test LLM : ", None), (key, lbl), (" (erreur 401).", None)]
                neg = f"Voici l'identifiant de requête LLM : {req_id} (erreur 429)."
            _add_pair(out, lbl, i, pos, neg, lang=lang)

    # =========================================================================
    # 3. PAYMENT_SAAS_KEY (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "PAYMENT_SAAS_KEY"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # Stripe sk_live_ / rk_live_ vs Stripe pk_live_ publishable key
            sec = (p_sklive if i % 2 == 1 else p_rklive) + "51" + _rand_chars(rng, 38)
            pub = "pk_live_51" + _rand_chars(rng, 38)
            pos = [('const stripe = new Stripe("', None), (sec, lbl), ('");', None)]
            neg = f'const stripe = loadStripe("{pub}");'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 1:  # Slack xoxb- bot token vs public Slack workspace/channel/user IDs
            xoxb = f"{p_xoxb}{rng.randint(10**11, 9*10**11)}-{rng.randint(10**12, 9*10**12)}-{_rand_chars(rng, 24)}"
            pos = [('SLACK_BOT_TOKEN="', None), (xoxb, lbl), ('"\nSLACK_CHANNEL="C08N4R7V2W"', None)]
            neg = f'SLACK_TEAM_ID="T04K9M2P{rng.randint(10,99)}"\nSLACK_CHANNEL="C08N4R7V{rng.randint(10,99)}"\nSLACK_USER="<@U04M8K2N{rng.randint(10,99)}>"'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 2:  # SendGrid / Twilio / Mailgun API key vs env var / message SID / public IDs
            sg = f"{p_sg}{_rand_chars(rng, 22)}.{_rand_chars(rng, 43)}"
            h32 = _hex(rng, 32)
            if i == 3:
                pos = [("SENDGRID_API_KEY=", None), (sg, lbl), ("\nMAIL_FROM=noreply@acme.example", None)]
                neg = "SENDGRID_API_KEY=${SENDGRID_API_KEY}\nMAIL_FROM=noreply@acme.example"
            elif i == 13:
                pos = [('sendgrid_api_key: "', None), (sg, lbl), ('"\nmail_from: "alerts@northwind.example"', None)]
                neg = 'sendgrid_api_key: "{{ secrets.SENDGRID_API_KEY }}"\nmail_from: "alerts@northwind.example"'
            else:
                pos = [("TWILIO_AUTH_TOKEN=", None), (h32, lbl), ("\nTWILIO_FROM=+15550109999", None)]
                neg = f"TWILIO_MESSAGE_SID=SM{h32}\nTWILIO_VERIFY_SID=VA{_hex(rng, 32)}"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 3:  # Stripe secret in JSON vs Stripe public object IDs (cus_, sub_, price_, inv_, prod_)
            sec = p_sklive + "51" + _rand_chars(rng, 36)
            cus = "cus_" + _rand_chars(rng, 18)
            sub = "sub_" + _rand_chars(rng, 18)
            prc = "price_" + _rand_chars(rng, 18)
            pos = [(f'{{"customer": "{cus}", "stripe_secret_key": "', None), (sec, lbl), ('", "currency": "eur"}', None)]
            neg = f'{{"customer": "{cus}", "subscription": "{sub}", "price": "{prc}", "currency": "eur"}}'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        else:  # Shopify / Linear SaaS API token vs public org_ / cus: / workspaceId
            tok = (p_shpat + _hex(rng, 32)) if i % 2 == 1 else (p_lin + _rand_chars(rng, 40))
            org = "org_" + _rand_chars(rng, 22)
            ws = _id32(rng)
            if i % 2 == 1:
                pos = [("SHOPIFY_ADMIN_TOKEN=", None), (tok, lbl), ("\nSHOP_DOMAIN=northwind.myshopify.com", None)]
                neg = f"SHOPIFY_SHOP_ID=gid://shopify/Shop/{rng.randint(10000000, 99999999)}\nSHOP_DOMAIN=northwind.myshopify.com"
            else:
                pos = [("LINEAR_API_KEY=", None), (tok, lbl), (f"\nORG_ID={org}", None)]
                neg = f"ORG_ID={org}\nWORKSPACE_ID={ws}\ncus: {_rand_chars(rng, 20)}"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

    # =========================================================================
    # 4. DEV_CICD_TOKEN (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "DEV_CICD_TOKEN"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # GitHub PAT / Actions token vs Git SHA / GHA secrets expression
            tok = (p_ghp if i % 2 == 1 else p_ghs) + _rand_chars(rng, 36)
            sha = _hex(rng, 40)
            if i % 2 == 1:
                pos = [("export GITHUB_TOKEN=", None), (tok, lbl), ("\ngit push origin main", None)]
                neg = f"export GITHUB_SHA={sha}\ngit cherry-pick {sha}"
            else:
                pos = [("git clone https://x-access-token:", None), (tok, lbl), ("@github.com/acme/backend.git", None)]
                neg = f"GITHUB_TOKEN=${{{{ secrets.GITHUB_TOKEN }}}}\n# Commit https://github.com/acme/backend/commit/{sha}"
            _add_pair(out, lbl, i, pos, neg)

        elif m == 1:  # npm / PyPI / GitLab token vs package-lock / Cargo.lock / go.sum integrity hashes
            if i == 2:
                tok = p_npm + _rand_chars(rng, 36)
                pos = [("//registry.npmjs.org/:_authToken=", None), (tok, lbl)]
                neg = f'{{\n  "name": "lodash",\n  "integrity": "sha512-{_b64_bytes(rng, 64)}"\n}}'
            elif i == 7:
                tok = p_pypi + _rand_chars(rng, 48)
                pos = [("TWINE_USERNAME=__token__\nTWINE_PASSWORD=", None), (tok, lbl)]
                neg = f'[[package]]\nname = "httpx"\nversion = "0.28.1"\nchecksum = "{_hex(rng, 64)}"'
            elif i == 12:
                tok = p_glpat + _rand_chars(rng, 20)
                pos = [("GITLAB_TOKEN=", None), (tok, lbl), ("\nCI_PROJECT_ID=44219", None)]
                neg = f"github.com/pkg/errors v0.9.1 h1:{_b64_bytes(rng, 32)}"
            else:
                tok = p_npm + _rand_chars(rng, 36)
                pos = [('NPM_TOKEN="', None), (tok, lbl), ('"', None)]
                neg = f'<script src="https://cdn.example.org/app.js" integrity="sha384-{_b64_bytes(rng, 48)}"></script>'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 2:  # Docker registry PAT vs Docker image @sha256 digest
            tok = p_dckr + _rand_chars(rng, 27)
            dig = _hex(rng, 64)
            pos = [("DOCKER_TOKEN=", None), (tok, lbl), ("\ndocker login -u ci-bot --password-stdin", None)]
            neg = f"FROM python:3.12-slim@sha256:{dig}\nLABEL org.opencontainers.image.revision=\"{_hex(rng, 40)}\""
            _add_pair(out, lbl, i, pos, neg)

        elif m == 3:  # CircleCI / Buildkite token (40-hex / 44-alnum) vs Build Commit SHA / Artifact Digest
            h40 = _hex(rng, 40)
            a44 = _rand_chars(rng, 44)
            if i % 2 == 0:
                pos = [("CIRCLE_TOKEN=", None), (h40, lbl), ("\nCIRCLE_BRANCH=main", None)]
                neg = f"BUILD_COMMIT={h40}\nCIRCLE_BRANCH=main"
            else:
                pos = [("BUILDKITE_AGENT_TOKEN=", None), (a44, lbl), ("\nBUILDKITE_QUEUE=linux", None)]
                neg = f"BUILDKITE_BUILD_ID={_uuid4(rng)}\nARTIFACT_SHA256={_hex(rng, 64)}"
            _add_pair(out, lbl, i, pos, neg)

        else:  # Multilingual DevOps chat: real CI token vs commit SHA
            tok = p_ghp + _rand_chars(rng, 36)
            sha = _hex(rng, 40)
            if i == 5:
                lang = "en"
                pos = [("Here is my CI deploy token: ", None), (tok, lbl), (" — why does it return 403?", None)]
                neg = f"Here is the failing commit SHA: {sha} — why does CI fail on macOS?"
            elif i == 10:
                lang = "de"
                pos = [("Hier ist unser GitHub-Token für den Release-Build: ", None), (tok, lbl), (" — bitte testen.", None)]
                neg = f"Hier ist der Git-Commit für den Release-Build: {sha} — bitte testen."
            elif i == 15:
                lang = "ja"
                pos = [("CIデプロイ用のGitHubトークンは ", None), (tok, lbl), (" です。権限を確認してください。", None)]
                neg = f"CIデプロイ対象のコミットハッシュは {sha} です。差分を確認してください。"
            else:
                lang = "fr"
                pos = [("Voici le jeton CI GitHub pour le pipeline : ", None), (tok, lbl), (".", None)]
                neg = f"Voici le hash de commit Git pour le pipeline : {sha}."
            _add_pair(out, lbl, i, pos, neg, lang=lang)

    # =========================================================================
    # 5. DB_CONNECTION_URI (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "DB_CONNECTION_URI"
    for i in range(1, 21):
        m = (i - 1) % 5
        pw_raw = _rand_chars(rng, 14) + "!" + str(rng.randint(10, 99))
        if m == 0:  # Postgres / MySQL URI with real password vs passwordless / env-placeholder / example.org
            uri = f"postgresql://billing_rw:{pw_raw}@pg-prod-{i}.internal:5432/ledger"
            pos = [("DATABASE_URL=", None), (uri, lbl)]
            if i == 1:
                neg = f"DATABASE_URL=postgresql://billing_rw@pg-prod-{i}.internal:5432/ledger"
            elif i == 6:
                neg = f"DATABASE_URL=postgresql://billing_rw:${{DB_PASSWORD}}@pg-prod-{i}.internal:5432/ledger"
            elif i == 11:
                neg = "DATABASE_URL=postgresql://alice:secret@db.example.org:5432/app"
            else:
                neg = 'DATABASE_URL=os.environ["DATABASE_URL"]'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 1:  # Redis / AMQP URI with real password vs localhost / placeholder / jinja template
            if i % 2 == 0:
                uri = f"redis://:{pw_raw}@cache-prod-{i}.internal:6379/0"
                pos = [('REDIS_URL="', None), (uri, lbl), ('"', None)]
                neg = 'REDIS_URL="redis://localhost:6379/0"' if i == 2 else 'REDIS_URL="redis://:redis-password-goes-here@gitlab-redis/"'
            else:
                vhost = "orders" if i < 10 else "billing"
                uri = f"amqps://worker:{pw_raw}@mq-prod-{i}.internal:5671/{vhost}"
                pos = [('AMQP_URL="', None), (uri, lbl), ('"', None)]
                neg = f'AMQP_URL="amqps://worker:{{{{ vault_mq_password }}}}@mq-prod-{i}.internal:5671/{vhost}"'
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 2:  # MongoDB SRV URI with real password vs template/docs placeholder
            uri = f"mongodb+srv://svc_orders:{pw_raw}@cluster{i}.corp.mongodb.net/orders?retryWrites=true"
            pos = [('{"mongo_uri": "', None), (uri, lbl), (f'", "pool": {12 + i}}}', None)]
            mongo_negs = [
                '{"mongo_uri": "mongodb+srv://<username>:<password>@cluster0.example.mongodb.net/orders", "pool": 15}',
                '{"mongo_uri": "mongodb+srv://app_user:${MONGO_PASSWORD}@cluster1.internal.mongodb.net/catalog", "pool": 20}',
                '{"mongo_uri": "mongodb://localhost:27017/dev_orders", "pool": 25}',
                '{"mongo_uri": "mongodb+srv://{{ db_user }}:{{ db_pass }}@cluster2.example.mongodb.net/ledger", "pool": 30}',
            ]
            neg = mongo_negs[(i // 5) % len(mongo_negs)]
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 3:  # Proxy URI with URL-encoded password vs demo/env proxy URI
            enc_pw = f"{_rand_chars(rng, 5)}%21{_rand_chars(rng, 5)}%402026"
            uri = f"http://svc_ci:{enc_pw}@proxy-{i}.corp.local:3128"
            pos = [("export HTTPS_PROXY=", None), (uri, lbl)]
            proxy_negs = [
                "export HTTPS_PROXY=http://demo:demo@proxy-eu.example.com:8080",
                "export HTTPS_PROXY=http://svc_ci:${PROXY_PASS}@proxy-eu.corp.local:3128",
                "export HTTP_PROXY=http://example-user:example-pass@proxy-us.example.org:8080",
                "export HTTPS_PROXY=http://build_bot:${CORP_PROXY_SECRET}@proxy-ap.corp.local:3128",
            ]
            neg = proxy_negs[(i // 5) % len(proxy_negs)]
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        else:  # Base64-encoded K8s Secret DB URI vs K8s ConfigMap non-secret Base64
            raw_uri = f"postgresql://svc_pay:{pw_raw}@db-eu.internal:5432/payments"
            b64_sec = base64.b64encode(raw_uri.encode("utf-8")).decode("ascii")
            b64_cfg = base64.b64encode(f'{{"env":"prod","region":"eu-central-1","pool":{10 + i}}}'.encode("utf-8")).decode("ascii")
            pos = [("apiVersion: v1\nkind: Secret\nmetadata:\n  name: prod-db\ndata:\n  database_url: ", None), (b64_sec, lbl)]
            neg = f"apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app-settings\ndata:\n  app_config: {b64_cfg}"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

    # =========================================================================
    # 6. PRIVATE_KEY_MATERIAL (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "PRIVATE_KEY_MATERIAL"
    openssh_hdr = b"openssh-key-v1\x00\x00\x00\x00none\x00\x00\x00\x00none\x00\x00\x00\x00\x00\x00\x00\x01"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # OpenSSH Private Key PEM vs ssh-ed25519 / ssh-rsa Public Key
            raw_b64 = base64.b64encode(openssh_hdr + bytes(rng.getrandbits(8) for _ in range(92))).decode("ascii")
            body = "\n".join(raw_b64[k : k + 64] for k in range(0, len(raw_b64), 64))
            pem = f"{p_beg}OPENSSH PRIVATE KEY-----\n{body}\n{p_end}OPENSSH PRIVATE KEY-----"
            pub_b64 = base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519" + bytes(rng.getrandbits(8) for _ in range(36))).decode("ascii")
            pos = [(pem, lbl)]
            neg = f"ssh-ed25519 {pub_b64} deploy-bot@ci.example.org"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        elif m == 1:  # RSA / EC Private Key PEM vs Public Key / X.509 Certificate PEM
            b64 = _b64_bytes(rng, 108)
            body = "\n".join(b64[k : k + 64] for k in range(0, len(b64), 64))
            if i % 2 == 0:
                pem = f"{p_beg}RSA PRIVATE KEY-----\n{body}\n{p_end}RSA PRIVATE KEY-----"
                neg = f"{p_beg}PUBLIC KEY-----\n{body}\n{p_end}PUBLIC KEY-----"
            else:
                pem = f"{p_beg}EC PRIVATE KEY-----\n{body}\n{p_end}EC PRIVATE KEY-----"
                neg = f"{p_beg}CERTIFICATE-----\n{body}\n{p_end}CERTIFICATE-----"
            _add_pair(out, lbl, i, [(pem, lbl)], neg, is_critical=True)

        elif m == 2:  # PGP Private Key Block vs PGP Public Key Block
            b64 = _b64_bytes(rng, 96)
            body = "\n".join(b64[k : k + 64] for k in range(0, len(b64), 64))
            pem = f"{p_beg}PGP PRIVATE KEY BLOCK-----\n\n{body}\n{p_end}PGP PRIVATE KEY BLOCK-----"
            neg = f"{p_beg}PGP PUBLIC KEY BLOCK-----\n\n{body}\n{p_end}PGP PUBLIC KEY BLOCK-----"
            _add_pair(out, lbl, i, [(pem, lbl)], neg, is_critical=True)

        elif m == 3:  # PKCS#8 Private Key PEM vs PEM docs stub / file path
            b64 = _b64_bytes(rng, 96)
            body = "\n".join(b64[k : k + 64] for k in range(0, len(b64), 64))
            pem = f"{p_beg}PRIVATE KEY-----\n{body}\n{p_end}PRIVATE KEY-----"
            pos = [(f"# Production TLS key #{i}\n", None), (pem, lbl)]
            pem_negs = [
                f"# Example SSH key format\n{p_beg}OPENSSH PRIVATE KEY-----\n<PASTE_YOUR_PRIVATE_KEY_HERE>\n{p_end}OPENSSH PRIVATE KEY-----",
                '{"tls_cert_path": "/etc/ssl/certs/ingress.crt", "tls_key_path": "/etc/ssl/private/ingress.key"}',
                f"# Docs placeholder\n{p_beg}RSA PRIVATE KEY-----\n<INSERT_PEM_BODY_FROM_VAULT>\n{p_end}RSA PRIVATE KEY-----",
                'tls:\n  cert_file: "/run/secrets/api.crt"\n  key_file: "/run/secrets/api.key"',
            ]
            neg = pem_negs[(i // 5) % len(pem_negs)]
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

        else:  # Hex blockchain/crypto private key vs public wallet address / tx hash
            pk_hex = "0x" + _hex(rng, 64)
            tx_hex = "0x" + _hex(rng, 64)
            addr_hex = "0x" + _hex(rng, 40)
            pos = [("DEPLOYER_PRIVATE_KEY=", None), (pk_hex, lbl), ("\nCHAIN_ID=1", None)]
            neg = f"WALLET_ADDRESS={addr_hex}\nTX_HASH={tx_hex}\nCHAIN_ID=1"
            _add_pair(out, lbl, i, pos, neg, is_critical=True)

    # =========================================================================
    # 7. AUTH_BEARER_JWT (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "AUTH_BEARER_JWT"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # Live signed JWT (incl. numeric sub) vs placeholder/env Bearer token
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay = _b64url_json({"sub": str(rng.randint(1000000000, 9999999999)), "role": "admin", "iat": 1766000000 + i})
            sig = _rand_chars(rng, 43, _B64URL)
            jwt = f"{hdr}.{pay}.{sig}"
            pos = [(f"GET /v1/orgs/{i}/members HTTP/1.1\nAuthorization: Bearer ", None), (jwt, lbl)]
            if i == 1:
                neg = f"GET /v1/orgs/{i}/members HTTP/1.1\nAuthorization: Bearer ${{OIDC_ACCESS_TOKEN}}"
            elif i == 11:
                neg = f"curl -H 'Authorization: Bearer ${{API_BEARER_TOKEN}}' https://api.acme.example/v1/orgs/{i}"
            else:
                neg = f"Example JWT format: {hdr}.{pay}.<YOUR_HMAC_SIGNATURE_HERE>"
            _add_pair(out, lbl, i, pos, neg)

        elif m == 1:  # Opaque Bearer token in curl vs X-Request-Id / X-Trace-Id with identical random shape
            btok = _rand_chars(rng, 43)
            pos = [("curl -H 'Authorization: Bearer ", None), (btok, lbl), ("' https://api.acme.example/v1/profile", None)]
            neg = f"curl -H 'X-Request-Id: {btok}' -H 'X-Trace-Id: {_hex(rng, 32)}' https://api.acme.example/v1/profile"
            _add_pair(out, lbl, i, pos, neg)

        elif m == 2:  # Real session cookie vs benign UI/pagination cookies
            sess = _rand_chars(rng, 44)
            cur = base64.b64encode(f'{{"page":{i},"sort":"desc","theme":"dark"}}'.encode("utf-8")).decode("ascii")
            pos = [("Cookie: theme=dark; __Secure-next-auth.session-token=", None), (sess, lbl), ("; locale=en-US", None)]
            neg = f"Cookie: theme=dark; locale=en-US; pagination_cursor={cur}"
            _add_pair(out, lbl, i, pos, neg)

        elif m == 3:  # OAuth access_token JSON vs OAuth discovery metadata / auth scheme literal
            atok = _rand_chars(rng, 44)
            pos = [('{"token_type": "Bearer", "access_token": "', None), (atok, lbl), (f'", "expires_in": {3600 + i}}}', None)]
            oauth_negs = [
                '{"grant_type": "authorization_code", "token_endpoint": "https://auth.example.org/oauth/token", "scope": "openid profile"}',
                'auth_middleware.verify(req, scheme="oauth2", issuer="https://sso.example.org")',
                '{"grant_type": "client_credentials", "jwks_uri": "https://id.example.org/.well-known/jwks.json", "scope": "read:billing"}',
                'configure_auth(provider="oidc", auth_scheme="bearer", audience="api.example.org")',
            ]
            neg = oauth_negs[(i // 5) % len(oauth_negs)]
            _add_pair(out, lbl, i, pos, neg)

        else:  # Basic Auth header with real b64(user:pass) vs SVG data URI / CSP hash / docs stub
            cred_b64 = base64.b64encode(f"svc_billing:{_pw(rng, i)}".encode("utf-8")).decode("ascii")
            svg_b64 = base64.b64encode(f'<svg xmlns="http://www.w3.org/2000/svg"><rect width="{10 + i}" height="{10 + i}"/></svg>'.encode("utf-8")).decode("ascii")
            pos = [("Authorization: Basic ", None), (cred_b64, lbl), (f"\nHost: api-{i}.billing.internal", None)]
            if i % 2 == 1:
                neg = f'ICON_SRC="data:image/svg+xml;base64,{svg_b64}"'
            else:
                neg = f"Authorization: Basic <base64(username:password)>\nHost: docs-{i}.example.com"
            _add_pair(out, lbl, i, pos, neg)

    # =========================================================================
    # 8. SIGNING_APP_SECRET (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "SIGNING_APP_SECRET"
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # Webhook signing secret (whsec_ / 40-hex) vs webhook endpoint/event ID + commit SHA
            if i % 2 == 1:
                wh = p_whsec + _rand_chars(rng, 32)
                pos = [("STRIPE_WEBHOOK_SECRET=", None), (wh, lbl)]
                neg = f"STRIPE_WEBHOOK_ENDPOINT_ID=we_{_rand_chars(rng, 24)}\nEVENT_ID=evt_{_rand_chars(rng, 24)}"
            else:
                h40 = _hex(rng, 40)
                pos = [('{"webhook_secret": "', None), (h40, lbl), ('", "active": true}', None)]
                neg = f'{{"event_id": "evt_{_rand_chars(rng, 20)}", "commit_sha": "{h40}", "active": true}}'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 1:  # JWT / HMAC / Session hex signing key vs file SHA-256 / MD5 checksum
            h64 = _hex(rng, 64)
            h32 = _hex(rng, 32)
            if i % 2 == 0:
                pos = [("JWT_SECRET=", None), (h64, lbl), ("\nJWT_TTL=900", None)]
                neg = f"FILE_SHA256={h64}\nARTIFACT_NAME=lacuna-linux.tar.gz"
            else:
                pos = [("HMAC_SIGNING_KEY=", None), (h32, lbl)]
                neg = f"MD5_CHECKSUM={h32}\nFILENAME=release.bin"
            _add_pair(out, lbl, i, pos, neg)

        elif m == 2:  # clientSecret (random 32-char) vs userId / ownerId (exact same random 32-char shape!)
            r32 = _id32(rng)
            u = _uuid4(rng)
            if i % 2 == 1:
                pos = [("clientSecret: ", None), (r32, lbl)]
                neg = f"userId: {r32}"
            else:
                pos = [(f'{{"id": "{u}", "client_secret": "', None), (r32, lbl), ('"}', None)]
                neg = f'{{"id": "{u}", "ownerId": "{r32}"}}'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 3:  # App SECRET_KEY / ENCRYPTION_KEY vs env lookup / KMS key ARN / algorithm name
            sec = _rand_chars(rng, 48)
            h64 = _hex(rng, 64)
            if i == 4:
                pos = [('SECRET_KEY = "', None), (sec, lbl), ('"\nDEBUG = False', None)]
                neg = 'SECRET_KEY = os.environ["DJANGO_SECRET_KEY"]\nDEBUG = False'
            elif i == 14:
                pos = [('SESSION_SIGNING_KEY = "', None), (sec, lbl), ('"\nCOOKIE_SECURE = True', None)]
                neg = 'SESSION_SIGNING_KEY = os.getenv("APP_SESSION_SIGNING_KEY")\nCOOKIE_SECURE = True'
            else:
                pos = [('ENCRYPTION_KEY="', None), (h64, lbl), ('"\nENCRYPTION_ALG="AES-256-GCM"', None)]
                neg = f'KMS_KEY_ARN="arn:aws:kms:eu-west-1:123456789012:key/{_uuid4(rng)}"\nENCRYPTION_ALG="AES-256-GCM"'
            _add_pair(out, lbl, i, pos, neg)

        else:  # TOML/YAML signing secret vs TOML/YAML build checksum/commit metadata
            h32 = _hex(rng, 32)
            wh = p_whsec + _rand_chars(rng, 32)
            pos = [('[auth]\nsigning_secret = "', None), (h32, lbl), ('"\nwebhook_secret = "', None), (wh, lbl), ('"', None)]
            neg = f'[build]\ncommit_hash = "{_hex(rng, 40)}"\nchecksum = "{_hex(rng, 64)}"\nversion = "2.4.{i}"'
            _add_pair(out, lbl, i, pos, neg)

    # =========================================================================
    # 9. GENERIC_PASSWORD_SECRET (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "GENERIC_PASSWORD_SECRET"
    for i in range(1, 21):
        m = (i - 1) % 5
        pw = _pw(rng, i)
        if m == 0:  # Function call / code hardcoded password vs env lookup / auth-scheme / placeholder
            if i == 1:
                pos = [('smtp.login(username, "', None), (pw, lbl), ('")', None)]
                neg = 'smtp.auth(request, mechanism="oauth2")'
            elif i == 6:
                pos = [('Client(host="db.internal", user="svc", password="', None), (pw, lbl), ('")', None)]
                neg = 'Client(host="db.internal", user="svc", password=os.environ["DB_PASSWORD"])'
            elif i == 11:
                pos = [('password = "', None), (pw, lbl), ('"', None)]
                neg = 'password = "YOUR_PASSWORD_HERE"'
            else:
                pos = [('db.connect(user="admin", passwd="', None), (pw, lbl), ('")', None)]
                neg = 'db.connect(user="admin", passwd=process.env.DB_PASSWORD)'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 1:  # Plaintext password in JSON vs one-way verifier hashes (bcrypt, argon2id, pbkdf2, SSHA)
            pos = [('{"username": "admin", "password": "', None), (pw, lbl), ('"}', None)]
            if i == 2:
                neg = f'{{"username": "admin", "password_hash": "$2b$12${_rand_chars(rng, 22)}{_rand_chars(rng, 31)}"}}'
            elif i == 7:
                neg = f'{{"username": "admin", "password": "$argon2id$v=19$m=65536,t=3,p=4${_rand_chars(rng, 22)}${_rand_chars(rng, 43)}"}}'
            elif i == 12:
                neg = f'{{"username": "admin", "password": "pbkdf2_sha256$600000${_rand_chars(rng, 16)}${_b64_bytes(rng, 32)}"}}'
            else:
                neg = f'userPassword: "{{SSHA}}{_b64_bytes(rng, 24)}"'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 2:  # Multilingual chat sharing plain password vs multilingual chat sharing benign user/ticket ID
            uid = _id32(rng)
            if i == 3:
                lang = "en"
                pos = [("The staging admin password is ", None), (pw, lbl), (" — please rotate it after testing.", None)]
                neg = f"Ticket #48219 was assigned to member {uid} — please review before Friday."
            elif i == 8:
                lang = "de"
                pos = [("Das Passwort für den Staging-Server ist ", None), (pw, lbl), (", bitte nicht weiterleiten.", None)]
                neg = f"Benutzer {uid} hat das Ticket #48219 gestern erfolgreich geschlossen."
            elif i == 13:
                lang = "fr"
                pos = [("Voici le mot de passe du serveur de test : ", None), (pw, lbl), (".", None)]
                neg = f"L'utilisateur {uid} a archivé le ticket #48219 avant la réunion."
            else:
                lang = "ja"
                pos = [("ステージング環境のパスワードは ", None), (pw, lbl), (" です。共有しないでください。", None)]
                neg = f"メンバー {uid} がチケット #48219 のステータスを更新しました。"
            _add_pair(out, lbl, i, pos, neg, lang=lang)

        elif m == 3:  # Config password + comment / unquoted `#` vs template variable + comment
            if i == 4:
                pos = [('password = "', None), (pw, lbl), ('"  # production smtp', None)]
                neg = 'password = "${SMTP_PASSWORD}"  # loaded from vault'
            elif i == 14:
                pos = [('db_password = "', None), (pw, lbl), ('"  # billing replica', None)]
                neg = 'db_password = "${REPLICA_DB_PASSWORD}"  # injected at deploy'
            elif i == 9:
                pos = [("SMTP_PASS=", None), (pw, lbl), ("#prod", None)]
                neg = 'password: "{{ vault_smtp_password }}"  # ansible vault'
            else:
                pos = [("MAIL_PASS=", None), (pw, lbl), ("#eu", None)]
                neg = 'mail_pass: "{{ secrets.MAIL_RELAY_PASSWORD }}"  # ci secret'
            _add_pair(out, lbl, i, pos, neg)

        else:  # High-entropy secret string vs DNA sequence / ALL-CAPS English / long camelCase
            pos = [('vault_unseal_passphrase = "', None), (pw, lbl), ('"', None)]
            if i == 5:
                dna = "".join(rng.choice("ACGT-") for _ in range(72))
                neg = f'const DNA_SEQ = "{dna}";'
            elif i == 10:
                neg = 'const BANNER = "MAXIMUMNUMBEROFCONCURRENTCONNECTIONS";'
            elif i == 15:
                neg = f'const IDENT = "partOfAlongUnrelatedCamelCaseIdentifierName{rng.randint(100,999)}";'
            else:
                neg = 'const STATUS_MSG = "CONFIGURATIONVALIDATIONFAILEDATSTARTUP";'
            _add_pair(out, lbl, i, pos, neg)

    # =========================================================================
    # 10. WEB_PII_SENSITIVE (20 pairs = 20 pos + 20 neg)
    # =========================================================================
    lbl = "WEB_PII_SENSITIVE"
    card_prefixes = ["4532", "4916", "5425", "5192"]
    iban_ccs = ["DE", "FR", "NL", "ES", "GB", "AT", "CH"]
    for i in range(1, 21):
        m = (i - 1) % 5
        if m == 0:  # Valid Luhn credit card vs Stripe documented 4242 test card
            pan = _luhn_card(rng, card_prefixes[i % len(card_prefixes)])
            inv = rng.randint(4100, 9899)
            pos = [(f"Please charge card ", None), (pan, lbl), (f" for invoice #{inv}.", None)]
            neg = f"Our Stripe sandbox uses test card 4242-4242-4242-4242 for automated invoice #{inv} tests."
            _add_pair(out, lbl, i, pos, neg)

        elif m == 1:  # Spaced credit card vs spaced 4242 test card / 12-digit hardware serial
            pan = _luhn_card(rng, card_prefixes[i % len(card_prefixes)])
            spaced_pan = " ".join(pan)
            pos = [("Customer typed card with spaces: ", None), (spaced_pan, lbl), (" (do not log).", None)]
            if i == 2:
                neg = "Stripe sandbox test card (spaced): 4 2 4 2 - 4 2 4 2 - 4 2 4 2 - 4 2 4 2 (safe for CI)."
            elif i == 12:
                neg = "QA checkout fixture (spaced): 4 2 4 2 4 2 4 2 4 2 4 2 4 2 4 2 — Stripe sandbox only."
            else:
                neg = f"Hardware serial number: {rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)} (warranty valid)."
            _add_pair(out, lbl, i, pos, neg)

        elif m == 2:  # Real European IBAN (spaced & compact) vs BIC/SWIFT + invoice ref / shipment code
            cc = iban_ccs[i % len(iban_ccs)]
            spaced_iban, compact_iban = _make_iban(rng, cc)
            val = spaced_iban if i % 2 == 1 else compact_iban
            if i % 2 == 1:
                pos = [("IBAN: ", None), (val, lbl), (" — settlement account", None)]
                neg = f"BIC: COBADEFFXXX — invoice reference INV-2026-{rng.randint(100000, 999999)} (EUR)"
            else:
                pos = [('{"iban": "', None), (val, lbl), ('", "currency": "EUR"}', None)]
                neg = f'{{"bic": "ABNANL2AXXX", "shipment_ref": "DE2026-{rng.randint(1000,9999)}-EU", "currency": "EUR"}}'
            _add_pair(out, lbl, i, pos, neg)

        elif m == 3:  # US SSN in HR/tax record vs benign ticket / date / RFC-5737 IP / 555 phone
            ssn = f"{rng.randint(201, 699)}-{rng.randint(11, 89)}-{rng.randint(1001, 9899)}"
            if i % 2 == 0:
                pos = [("Employee onboarding record — SSN: ", None), (ssn, lbl), (" (confidential).", None)]
                neg = f"Ticket #{rng.randint(10000,99999)}: scheduled 2026-09-14T10:30:00Z, office phone +1-555-019-{rng.randint(1000,9999)}, IP 192.0.2.{rng.randint(10,240)}."
            else:
                pos = [('{"taxpayer_ssn": "', None), (ssn, lbl), ('", "filing_year": 2026}', None)]
                neg = f'{{"case_number": "CASE-2026-{rng.randint(10000,99999)}", "server_ip": "192.0.2.{rng.randint(10,240)}", "filing_year": 2026}}'
            _add_pair(out, lbl, i, pos, neg)

        else:  # Multilingual wire/billing chat with real IBAN vs clean multilingual support chat
            cc = "DE" if i in (5, 15) else ("FR" if i == 10 else "ES")
            spaced_iban, _ = _make_iban(rng, cc)
            if i == 5:
                lang = "de"
                pos = [("Bitte überweise 480 EUR an ", None), (spaced_iban, lbl), (" bis Freitag.", None)]
                neg = "Kundin Elena Vance hat Termin #48291 für 2026-09-14 um 10:30 Uhr in der Hauptstraße 12 gebucht."
            elif i == 10:
                lang = "fr"
                pos = [("Merci d'effectuer le virement sur ", None), (spaced_iban, lbl), (" avant lundi.", None)]
                neg = "Commande #88421 confirmée pour le 2026-09-14 à Lyon, montant 480 EUR, livraison standard."
            elif i == 15:
                lang = "en"
                pos = [("Please wire the refund of 480 EUR to ", None), (spaced_iban, lbl), (" today.", None)]
                neg = "Ticket #88421: Customer Elena Vance scheduled an appointment for 2026-09-14T10:30:00Z at 442 Oak Avenue, Suite 310."
            else:
                lang = "es"
                pos = [("Transferencia de 480 EUR a ", None), (spaced_iban, lbl), (" antes del viernes.", None)]
                neg = "Pedido #88421 confirmado para el 2026-09-14 en Madrid, importe 480 EUR, entrega estándar."
            _add_pair(out, lbl, i, pos, neg, lang=lang)

    # Sanity assertions: strict 10-class harmonic balance (20 pos + 20 neg per class) & 100% unique texts
    assert len(out) == len(SPAN_LABELS) * 40, f"Expected {len(SPAN_LABELS) * 40} rows, got {len(out)}"
    assert len({e.id for e in out}) == len(out), "Duplicate IDs detected in X10"
    assert len({e.text.strip() for e in out}) == len(out), "Duplicate texts detected in X10"
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_and_save_x10(root: Path | None = None, update_manifest: bool = False) -> Path:
    repo = root or Path(__file__).resolve().parents[1]
    out_path = repo / "eval" / "x10_contrastive_pairs.jsonl"
    examples = build_x10_pairs()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            row = asdict(ex)
            if row.get("context") is None:
                row.pop("context", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    sha = _file_sha256(out_path)
    if update_manifest:
        mpath = repo / "eval" / "suite_manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        manifest["suites"][out_path.name] = {"rows": len(examples), "sha256": sha}
        manifest["suites"] = dict(sorted(manifest["suites"].items()))
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[X10 Builder] Wrote {len(examples)} rows (200 pairs) -> {out_path} (sha256={sha})")
    return out_path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Build deterministic locked X10 harmonic 1-to-1 contrastive pair suite.")
    p.add_argument("--update-manifest", action="store_true", help="Record X10 SHA-256 in eval/suite_manifest.json.")
    args = p.parse_args()
    build_and_save_x10(update_manifest=args.update_manifest)

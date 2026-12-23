"""Gen 10 Controlled Upgrade & Retain/Drop Experiment Suite.

Implements and strictly A/B benchmarks all proposed model upgrades on the EXACT same zero-leakage
corpus and ALL 11+ evaluation suites (7 core + 4 blind external third-party suites):

  1. `--phase data`:
     Builds `data/gen10_pure_train.jsonl` (strictly 0 SHA-256 overlap across ALL 11 eval suites + raw dumps)
     using live `Gen 9` INT8 ONNX failure mining over targeted contrastives (mixed Slack/Jira threads,
     PCI-DSS/financial PII vs dummy test cards/finance prose, bare/ODBC/JDBC vendor keys vs near-misses)
     plus strictly disjoint unseen rows from `ai4privacy`, `fleet*`, and `creddata`.

  2. `--phase teacher_gemma4`:
     Trains Offline Teacher #1: `google/gemma-4-E2B-it` (text backbone + LoRA r=16) for 1 cosine epoch,
     calibrates temperature, and caches `data/gen10_gemma4_rubric_logits.pt`.

  3. `--phase teacher_mmbert_base`:
     Trains Offline Teacher #2: `jhu-clsp/mmBERT-base + CRF` (3 epochs guided by Gemma-4 rubric KD),
     calibrates temperature, saves `checkpoints/gen_10_teacher_mmbert_base` (used online for exact
     same-tokenizer token-level BIO emission KD!), and builds `data/gen10_ensemble_rubric_logits.pt`
     (`0.65 * Gemma-4-E2B-it + 0.35 * mmBERT-base`).

  4. `--phase train_10a`:
     Trains Candidate 10a (`mmBERT-small + CRF`, clean architecture) with multi-teacher rubric + token KD
     and exports FP32 + per-channel INT8 ONNX (`checkpoints/gen_10a_onnx`).

  5. `--phase train_10b_charcnn`:
     Trains Candidate 10b (`mmBERT-small + CharCNNFusion + CRF`, exact same data/seed/KD) and exports
     FP32 + per-channel INT8 ONNX (`checkpoints/gen_10b_onnx`).

  6. `--phase train_qat --base-ckpt <ckpt_dir> --out-tag <tag>`:
     Runs 1 cosine epoch of per-channel Fake-INT8 Quantization-Aware Training (STE on encoder Linear
     layers, exact FP32 heads + CRF), unwraps, and exports INT8 ONNX for head-to-head PTQ vs QAT A/B.

  7. `--phase eval_compare --models <spec...>`:
     Runs standardized zero-leakage evaluation across core + blind external suites (with CPU latency
     and ONNX size) so every upgrade passes or fails on hard evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from eval.gold_benchmark import GoldExample, load_gold_benchmark
from eval.metrics import EvalReport, evaluate_predictions
from eval.public_real_benchmark import _map_prowl_label, _parse_span
from training.run_gen6_pure_neural import (
    _LengthGroupedBatchSampler,
    _RubricOnlyDataset,
    _make_qwen_collate,
)
from training.synthetic_webdev import (
    TrainExample,
    TrainSpan,
    _alnum,
    _build,
    load_train_dataset,
    save_train_dataset,
)
from training.train import align_spans_to_bio
from lacuna.crf_model import (
    CHAR_PAD_ID,
    PureNeuralMMBertCRF,
    build_token_char_ids,
    disable_qat_fake_int8,
    enable_qat_fake_int8,
)
from lacuna.export_crf_onnx import export_gen9_onnx_bundle
from lacuna.gemma4_teacher import Gemma4RubricTeacher
from lacuna.onnx_crf_engine import OnnxCRFEngine
from lacuna.taxonomy import PolicyConfig


def _dh(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def _load_all_eval_hashes(root: Path) -> set[str]:
    """Load SHA-256 hashes from EVERY .jsonl file under eval/ (all 7 core + 4 blind external + raw dumps)."""
    hashes: set[str] = set()
    eval_dir = root / "eval"
    for p in sorted(eval_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "text" in row and row["text"]:
                    hashes.add(_dh(str(row["text"])))
    return hashes


def _luhn_card(rng: random.Random, prefix: str, length: int = 16) -> str:
    digits = [int(c) for c in prefix]
    while len(digits) < length - 1:
        digits.append(rng.randint(0, 9))
    # Compute Luhn check digit
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 0:
            v = d * 2
            total += v - 9 if v > 9 else v
        else:
            total += d
    check = (10 - (total % 10)) % 10
    digits.append(check)
    return "".join(str(d) for d in digits)


def _format_card(card: str, mode: int) -> str:
    if mode == 0:
        return f"{card[0:4]}-{card[4:8]}-{card[8:12]}-{card[12:]}"
    if mode == 1:
        return f"{card[0:4]} {card[4:8]} {card[8:12]} {card[12:]}"
    if mode == 2:
        return card
    if mode == 3:
        # Space-obfuscated digits (common DLP bypass pattern!)
        return " ".join(card[0:4]) + " - " + " ".join(card[4:8]) + " - " + " ".join(card[8:12]) + " - " + " ".join(card[12:])
    return f"{card[0:4]}.{card[4:8]}.{card[8:12]}.{card[12:]}"


def _build_gen10_curriculum(rng: random.Random) -> list[TrainExample]:
    """Strictly synthetic multilingual contrastives targeting Suite F, PCI-DSS/Financial PII, and near-miss vendors."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g10_{tag}_{idx:05d}"

    langs = ["en", "de", "fr", "es", "pt", "ja", "zh", "ko"]

    def _gen_secret() -> tuple[str, str, bool]:
        k = rng.randint(0, 9)
        if k == 0:
            return "sk_live_" + _alnum(rng, 28), "PAYMENT_SAAS_KEY", True
        if k == 1:
            return "ghp_" + _alnum(rng, 36), "DEV_CICD_TOKEN", True
        if k == 2:
            return "sk-proj-" + _alnum(rng, 42), "AI_API_KEY", True
        if k == 3:
            return "AIzaSy" + _alnum(rng, 33), "CLOUD_KEY", True
        if k == 4:
            return "AKIA" + _alnum(rng, 16, "upper"), "CLOUD_KEY", True
        if k == 5:
            return f"xoxb-{rng.randint(100000,999999)}-{rng.randint(1000000,9999999)}-{_alnum(rng, 24)}", "PAYMENT_SAAS_KEY", True
        if k == 6:
            return f"postgres://svc:{_alnum(rng, 14)}@db.prod.internal:5432/app", "DB_CONNECTION_URI", True
        if k == 7:
            return "glpat-" + _alnum(rng, 20), "DEV_CICD_TOKEN", True
        if k == 8:
            return f"SG.{_alnum(rng, 22)}.{_alnum(rng, 43)}", "PAYMENT_SAAS_KEY", True
        return "npm_" + _alnum(rng, 36), "DEV_CICD_TOKEN", True

    # ------------------------------------------------------------------
    # BLOCK 1A: MIXED MULTI-TURN SLACK/JIRA/SUPPORT THREADS (300 POS + 200 NEG)
    # ------------------------------------------------------------------
    decoys = ["#ff00aa", "REPLACE_ME", "YOUR_KEY_HERE", "sk_test_0000xxxx", "00000000-0000-0000-0000-000000000000", "${PROD_TOKEN}"]
    for i in range(300):
        lang = langs[i % len(langs)]
        sec, lbl, crit = _gen_secret()
        dec = rng.choice(decoys)
        mode = i % 4
        if mode == 0:
            parts = [
                (f"Slack #incidents-prod\n@sre-oncall (14:02): Checked the config, {dec} is just the staging template.\n"
                 f"@backend-dev (14:04): Right, the real worker key that failed auth is ", None),
                (sec, lbl),
                ("\n@sre-oncall (14:05): Got it, rotating in Vault now.", None),
            ]
        elif mode == 1:
            parts = [
                (f"JIRA SEC-{rng.randint(100,999)}: Webhook delivery failing after deploy\n"
                 f"Description: Ignore {dec} in docs; the failing curl used:\n"
                 f"curl -s -H 'Authorization: Bearer ", None),
                (sec, lbl),
                ("' https://hooks.internal.acme.io/v1/events", None),
            ]
        elif mode == 2:
            parts = [
                (f"PR Review Comment (src/config/billing.ts):\n"
                 f"Looks like someone accidentally committed the live credential instead of {dec}:\n"
                 f"+ const liveSecret = \"", None),
                (sec, lbl),
                ("\";\nPlease revoke and move to env vars.", None),
            ]
        else:
            intros = {
                "en": f"Support ticket #{rng.randint(1000,9999)}: customer pasted their live key (not {dec}): ",
                "de": f"Support-Ticket #{rng.randint(1000,9999)}: Kunde hat echten Schlüssel gepostet (nicht {dec}): ",
                "fr": f"Ticket #{rng.randint(1000,9999)} : le client a collé sa vraie clé (pas {dec}) : ",
                "es": f"Ticket #{rng.randint(1000,9999)}: el cliente pegó su clave real (no {dec}): ",
                "pt": f"Ticket #{rng.randint(1000,9999)}: o cliente colou a chave real (não {dec}): ",
                "ja": f"チケット #{rng.randint(1000,9999)}: 顧客が本番キーを貼り付けました（{dec} ではありません）：",
                "zh": f"工单 #{rng.randint(1000,9999)}：客户粘贴了生产密钥（不是 {dec}）：",
                "ko": f"티켓 #{rng.randint(1000,9999)}: 고객이 실제 운영 키를 붙여넣었습니다 ({dec} 아님): ",
            }
            parts = [(intros[lang], None), (sec, lbl), (" — please scrub.", None)]
        out.append(_build(nid("thread_pos"), lang, f"g10_thread_pos_{mode}", parts, is_critical=crit, source="gen10_threads"))

    for i in range(200):
        lang = langs[i % len(langs)]
        d1, d2 = rng.sample(decoys, 2)
        mode = i % 3
        if mode == 0:
            txt = (
                f"Slack #incidents-prod\n@sre-oncall (14:02): Checked the config, {d1} is just the staging template.\n"
                f"@backend-dev (14:04): Confirmed, prod reads {d2} from AWS Secrets Manager — zero secrets hardcoded."
            )
        elif mode == 1:
            txt = (
                f"JIRA SEC-{rng.randint(100,999)}: Secret rotation checklist\n"
                f"1. Remove {d1} from README\n2. Inject credentials via Vault CSI driver\n3. Verify 200 OK on /healthz"
            )
        else:
            txt = (
                f"PR Review Comment: Good catch replacing {d1} with process.env.API_KEY. "
                f"Also verified commit sha {_alnum(rng, 40, 'hex')} has no leaked tokens."
            )
        out.append(_build(nid("thread_neg"), lang, f"g10_thread_neg_{mode}", [(txt, None)], is_placeholder=True, source="gen10_threads"))

    # ------------------------------------------------------------------
    # BLOCK 1B: PCI-DSS & FINANCIAL PII PROSE vs DUMMY CARDS / FINANCE ARTICLES (360 POS + 260 NEG)
    # ------------------------------------------------------------------
    card_prefixes = [("4532", 16), ("4916", 16), ("5425", 16), ("5182", 16), ("6011", 16), ("3782", 15)]
    iban_countries = [("DE", 20), ("GB", 20), ("FR", 25), ("ES", 22), ("NL", 16), ("CH", 19)]
    first_names = ["Elena", "Marcus", "Hanna", "Kenji", "Sofia", "Liam", "Priya", "Mateo"]
    last_names = ["Kowalski", "Vance", "Berger", "Tanaka", "Alvarez", "Mercer", "Patel", "Silva"]

    for i in range(360):
        lang = langs[i % len(langs)]
        mode = i % 5
        fn, ln = rng.choice(first_names), rng.choice(last_names)
        if mode in (0, 1):
            pref, clen = rng.choice(card_prefixes)
            raw_card = _luhn_card(rng, pref, clen)
            card_str = _format_card(raw_card, i % 5)
            exp = f"{rng.randint(1,12):02d}/{rng.randint(27,31)}"
            cvv = f"{rng.randint(100,999)}"
            if mode == 0:
                parts = [
                    (f"Billing support email from {fn} {ln}:\nPlease charge my corporate card ", None),
                    (card_str, "WEB_PII_SENSITIVE"),
                    (f" (exp {exp}, security code ", None),
                    (cvv, "WEB_PII_SENSITIVE"),
                    (") for invoice #INV-8841.", None),
                ]
            else:
                parts = [
                    ("Payment card on file: ", None),
                    (card_str, "WEB_PII_SENSITIVE"),
                    (f" | Holder: {fn} {ln} | Exp: {exp}", None),
                ]
            out.append(_build(nid("pci_card"), lang, "g10_pci_card", parts, is_obfuscated=(i % 5 == 3), source="gen10_pci"))
        elif mode == 2:
            cc, rem = rng.choice(iban_countries)
            iban = f"{cc}{rng.randint(10,99)}{_alnum(rng, rem - 2, 'digits')}"
            if i % 2 == 0:
                iban = " ".join(iban[j : j + 4] for j in range(0, len(iban), 4))
            parts = [
                (f"SEPA wire transfer details for {fn} {ln}: IBAN ", None),
                (iban, "WEB_PII_SENSITIVE"),
                (" (please settle within 5 business days).", None),
            ]
            out.append(_build(nid("pci_iban"), lang, "g10_pci_iban", parts, source="gen10_pci"))
        elif mode == 3:
            routing = f"{rng.randint(100000000, 999999999)}"
            acct = f"{rng.randint(1000000000, 9999999999)}"
            parts = [
                (f"ACH direct deposit form ({fn} {ln}) — Routing: ", None),
                (routing, "WEB_PII_SENSITIVE"),
                (", Account Number: ", None),
                (acct, "WEB_PII_SENSITIVE"),
                (" (Checking).", None),
            ]
            out.append(_build(nid("pci_ach"), lang, "g10_pci_ach", parts, source="gen10_pci"))
        else:
            ssn = f"{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
            tax_id = f"{rng.randint(10,99)}-{rng.randint(1000000,9999999)}"
            parts = [
                (f"HR payroll onboarding ({fn} {ln}): SSN ", None),
                (ssn, "WEB_PII_SENSITIVE"),
                (" and Employer EIN ", None),
                (tax_id, "WEB_PII_SENSITIVE"),
                (" verified.", None),
            ]
            out.append(_build(nid("pci_ssn"), lang, "g10_pci_ssn", parts, source="gen10_pci"))

    dummy_cards = [
        "4242-4242-4242-4242",
        "4111 1111 1111 1111",
        "4000-0000-0000-0002",
        "5555 5555 5555 4444",
        "****-****-****-4242",
        "XXXX-XXXX-XXXX-1234",
        "0000-0000-0000-0000",
    ]
    benign_finance_texts = [
        "PCI-DSS Requirement 3.4 mandates rendering primary account numbers (PAN) unreadable using strong cryptography.",
        "Our Stripe sandbox checkout uses the official test card {dc} with any future expiry date and CVV 123.",
        "Order #ORD-{ord_id} totaling ${amt}.00 was shipped to warehouse B-14; tracking ID: TRK-{trk}.",
        "Masked card ending in {dc} was declined due to insufficient funds. No full PAN is stored in logs.",
        "Invoice summary: Q3 revenue reached $4,820,150.00 across 12,410 active SaaS subscriptions (YoY +18.4%).",
        "SEPA IBAN format specification: 2-letter ISO country code + 2 check digits + up to 30 alphanumeric BBAN characters.",
        "Never paste customer SSNs, routing numbers, or unmasked credit cards into support tickets or LLM prompts.",
        'const STRIPE_TEST_CARD = "{dc}"; // documented Stripe test number',
    ]
    for i in range(260):
        lang = langs[i % len(langs)]
        tpl = benign_finance_texts[i % len(benign_finance_texts)]
        txt = tpl.format(
            dc=rng.choice(dummy_cards),
            ord_id=rng.randint(1000000, 9999999),
            amt=rng.randint(12, 9999),
            trk=_alnum(rng, 10, "upper"),
        )
        out.append(_build(nid("pci_neg"), lang, "g10_pci_neg", [(txt, None)], is_placeholder=True, source="gen10_pci_neg"))

    # ------------------------------------------------------------------
    # BLOCK 1C: BARE / CLI / ODBC / JDBC VENDOR CREDENTIALS vs NEAR-MISS / PUBLIC NEGATIVES (320 POS + 240 NEG)
    # ------------------------------------------------------------------
    vendor_shapes = [
        ("DATADOG_API_KEY", "", 32, "hex", "PAYMENT_SAAS_KEY"),
        ("TWILIO_AUTH_TOKEN", "", 32, "hex", "PAYMENT_SAAS_KEY"),
        ("STRIPE_RESTRICTED_KEY", "rk_live_", 32, "alnum", "PAYMENT_SAAS_KEY"),
        ("OPENAI_ADMIN_KEY", "sk-admin-", 40, "alnum", "AI_API_KEY"),
        ("ANTHROPIC_API_KEY", "sk-ant-api03-", 48, "alnum", "AI_API_KEY"),
        ("HF_TOKEN", "hf_", 34, "alnum", "AI_API_KEY"),
        ("GITHUB_FINE_GRAINED", "github_pat_", 44, "alnum", "DEV_CICD_TOKEN"),
        ("NPM_TOKEN", "npm_", 36, "alnum", "DEV_CICD_TOKEN"),
        ("PYPI_API_TOKEN", "pypi-AgEIcHlwaS5vcmc", 40, "alnum", "DEV_CICD_TOKEN"),
        ("MAPBOX_SECRET", "sk.eyJ1", 44, "alnum", "CLOUD_KEY"),
        ("DOPPLER_TOKEN", "dp.pt.", 43, "alnum", "DEV_CICD_TOKEN"),
        ("CLOUDFLARE_API_TOKEN", "", 40, "alnum", "CLOUD_KEY"),
    ]
    for i in range(320):
        lang = langs[i % len(langs)]
        mode = i % 5
        if mode == 0:
            # Bare prefixed vendor key on its own line (like scanner fixture inputs!)
            var, pref, nlen, kind, lbl = vendor_shapes[i % len(vendor_shapes)]
            if not pref:
                var, pref, nlen, kind, lbl = vendor_shapes[2 + (i % (len(vendor_shapes) - 2))]
            val = pref + _alnum(rng, nlen, kind if kind != "alnum" else "alnum")
            parts = [(val, lbl)]
            out.append(_build(nid("bare_pos"), lang, "g10_bare_vendor", parts, is_critical=True, source="gen10_vendors"))
        elif mode == 1:
            # ODBC / JDBC connection string with embedded password!
            u = rng.choice(["svc_app", "sa", "dbwriter", "analytics_ro"])
            pw = _alnum(rng, 14) + rng.choice(["!9", "@k", "#4"])
            host = rng.choice(["sql.prod.internal", "10.20.4.18", "warehouse.corp.local"])
            if i % 2 == 0:
                conn = f"Server={host},1433;Database=billing;User Id={u};Password={pw};Encrypt=True;"
                parts = [(f"Server={host},1433;Database=billing;User Id={u};Password=", None), (pw, "DB_CONNECTION_URI"), (";Encrypt=True;", None)]
            else:
                parts = [(f"jdbc:postgresql://{host}:5432/orders?user={u}&password=", None), (pw, "DB_CONNECTION_URI"), ("&sslmode=require", None)]
            out.append(_build(nid("odbc_pos"), lang, "g10_odbc_jdbc", parts, is_critical=True, source="gen10_vendors"))
        elif mode == 2:
            # CLI flag with secret value
            var, pref, nlen, kind, lbl = vendor_shapes[i % len(vendor_shapes)]
            val = pref + _alnum(rng, nlen, kind)
            flag = rng.choice(["--api-key", "--token", "--secret", "-p"])
            parts = [(f"mycli deploy --env prod {flag}=", None), (val, lbl)]
            out.append(_build(nid("cli_pos"), lang, "g10_cli_flag", parts, source="gen10_vendors"))
        elif mode == 3:
            # JSON/TOML config snippet
            var, pref, nlen, kind, lbl = vendor_shapes[i % len(vendor_shapes)]
            val = pref + _alnum(rng, nlen, kind)
            parts = [(f'{{"service": "worker", "{var.lower()}": "', None), (val, lbl), ('"}}', None)]
            out.append(_build(nid("json_pos"), lang, "g10_json_cfg", parts, source="gen10_vendors"))
        else:
            # Env assignment
            var, pref, nlen, kind, lbl = vendor_shapes[i % len(vendor_shapes)]
            val = pref + _alnum(rng, nlen, kind)
            parts = [(f"{var}=", None), (val, lbl)]
            out.append(_build(nid("env_pos"), lang, "g10_env_cfg", parts, source="gen10_vendors"))

    for i in range(240):
        lang = langs[i % len(langs)]
        mode = i % 5
        var, pref, nlen, kind, _ = vendor_shapes[i % len(vendor_shapes)]
        if mode == 0:
            # Truncated / too-short near-miss token (e.g. prefix + 4 chars or repeated char)
            bad = pref + rng.choice(["xxxx", "123456", "a" * 16, "0" * 24, "test_key_placeholder"])
            txt = f'{var}="{bad}"'
        elif mode == 1:
            # Public URL / API endpoint (NOT a secret!)
            txt = rng.choice(
                [
                    f"API_URL=https://api.service-{rng.randint(1,99)}.internal/v2/events",
                    "ENDPOINT=https://o123456.ingest.sentry.io/450123456",
                    "Server=sql.prod.internal,1433;Database=billing;Integrated Security=True;Encrypt=True;",
                    "jdbc:postgresql://db.internal:5432/orders?user=app&sslmode=require",
                ]
            )
        elif mode == 2:
            # Public Stripe publishable key / public resource ID / UUID
            txt = rng.choice(
                [
                    f'NEXT_PUBLIC_STRIPE_KEY="pk_live_{_alnum(rng, 28)}"',
                    f'PUBLISHABLE_KEY="pk_test_{_alnum(rng, 28)}"',
                    f'PROJECT_ID="{_alnum(rng,8,"hex")}-{_alnum(rng,4,"hex")}-{_alnum(rng,4,"hex")}-{_alnum(rng,4,"hex")}-{_alnum(rng,12,"hex")}"',
                ]
            )
        elif mode == 3:
            # Redacted / env-var reference in CLI/JSON
            txt = rng.choice(
                [
                    f"mycli deploy --env prod --api-key=${{{var}}}",
                    f'{{"service": "worker", "{var.lower()}": "<REDACTED>"}}',
                    f"{var}=<YOUR_{var}_HERE>",
                ]
            )
        else:
            # Benign SHA / git hash / Docker digest
            txt = rng.choice(
                [
                    f"image: ghcr.io/acme/api@sha256:{_alnum(rng, 64, 'hex')}",
                    f"integrity: sha512-{_alnum(rng, 64)}",
                    f"git_commit={_alnum(rng, 40, 'hex')}",
                ]
            )
        out.append(_build(nid("vendor_neg"), lang, f"g10_vendor_neg_{mode}", [(txt, None)], is_placeholder=True, source="gen10_vendor_neg"))

    return out


def build_gen10_corpus(root: Path, seed: int = 20261010) -> list[TrainExample]:
    """Build strictly 11-suite-disjoint Gen 10 corpus using Gen 9 INT8 ONNX live RSI failure mining."""
    rng = random.Random(seed)
    eval_hashes = _load_all_eval_hashes(root)
    print(f"[Gen 10 Leakage Shield] Loaded {len(eval_hashes)} locked eval hashes across ALL eval/*.jsonl files.")

    # 1. Start from Gen 9 corpus (purged strictly against ALL 11 eval suites incl. blind X1..X4!)
    g9_raw = load_train_dataset(root / "data" / "gen9_pure_train.jsonl")
    base_corpus = [ex for ex in g9_raw if _dh(ex.text) not in eval_hashes]
    removed_g9 = len(g9_raw) - len(base_corpus)
    if removed_g9:
        print(f"  Purged {removed_g9} rows from gen9 base that matched newly added blind eval hashes.")
    seen_hashes = {_dh(ex.text) for ex in base_corpus}

    # 2. Fresh synthetic contrastives
    syn_raw = _build_gen10_curriculum(rng)
    syn_clean = [ex for ex in syn_raw if _dh(ex.text) not in eval_hashes and _dh(ex.text) not in seen_hashes]
    for ex in syn_clean:
        seen_hashes.add(_dh(ex.text))

    # 3. Strictly disjoint real-world arena from Podric/prowl-secrets-corpus (fleet* + creddata + ai4privacy passwords)
    #    PLUS genuine financial/PCI PII (CREDITCARDNUMBER, IBAN, SSN, ACCOUNTNUM, TAXNUM) from ai4privacy/pii-masking-300k train split!
    prowl = load_dataset("Podric/prowl-secrets-corpus", split="train")
    buckets: dict[str, dict[str, dict[str, Any]]] = {
        "prose_pw_pos": {},
        "fleet_pos": {},
        "fleet_neg": {},
        "code_pos": {},
        "code_neg": {},
    }
    for r in prowl:
        origin = str(r["origin"])
        t = str(r["text"])
        if len(t) < 20 or len(t) > 1600:
            continue
        h = _dh(t)
        if h in eval_hashes or h in seen_hashes:
            continue

        is_pos = int(r["label_binary"]) == 1
        lt = str(r["label_type"]).lower()

        # CRITICAL: Skip `neg_pii` rows in prowl because prowl labels real PII as 0 whereas Lacuna redacts PII!
        if (not is_pos) and lt == "neg_pii":
            continue

        if origin == "hf:ai4privacy":
            if not is_pos:
                continue
            bkey = "prose_pw_pos"
        elif origin.startswith("fleet"):
            bkey = "fleet_pos" if is_pos else "fleet_neg"
        elif origin == "creddata":
            bkey = "code_pos" if is_pos else "code_neg"
        else:
            continue

        rec = buckets[bkey].setdefault(h, {"text": t, "spans": [], "origin": origin})
        if is_pos:
            sp = _parse_span(r["span"], t, str(r["value"]))
            if sp is not None:
                rec["spans"].append((sp[0], sp[1], _map_prowl_label(lt)))

    # Also sample strictly disjoint multilingual financial/PCI PII from ai4privacy/pii-masking-300k TRAIN split!
    fin_pii_exs: list[TrainExample] = []
    fin_tags = {"CREDITCARDNUMBER", "IBAN", "SSN", "SOCIALNUM", "ACCOUNTNUM", "TAXNUM"}
    lang_map = {"English": "en", "German": "de", "French": "fr", "Spanish": "es", "Italian": "it", "Dutch": "nl"}
    try:
        ai4p_train = load_dataset("ai4privacy/pii-masking-300k", split="train", streaming=True)
        for row in ai4p_train:
            if len(fin_pii_exs) >= 550:
                break
            t = str(row.get("source_text") or "")
            if len(t) < 25 or len(t) > 1000:
                continue
            h = _dh(t)
            if h in eval_hashes or h in seen_hashes:
                continue
            mask_list = row.get("privacy_mask") or []
            spans_found: list[TrainSpan] = []
            for m in mask_list:
                lbl_raw = str(m.get("label") or "").upper()
                if lbl_raw in fin_tags:
                    s, e = int(m["start"]), int(m["end"])
                    if 0 <= s < e <= len(t):
                        spans_found.append(TrainSpan(start=s, end=e, label="WEB_PII_SENSITIVE"))
            if not spans_found:
                continue
            seen_hashes.add(h)
            lcode = lang_map.get(str(row.get("language") or "English"), "en")
            fin_pii_exs.append(
                TrainExample(
                    id=f"g10_ai4p_fin_{len(fin_pii_exs):05d}",
                    language=lcode,
                    category="g10_ai4p_financial_pii",
                    text=t,
                    spans=tuple(sorted(set(spans_found), key=lambda x: x.start)),
                    rubric=(1, 0, 0, 0),
                    source="gen10_ai4p_fin",
                )
            )
    except Exception as exc:
        print(f"  [Warn] Skipped streaming ai4privacy/pii-masking-300k train split: {exc}")

    def _sample_docs(d: dict[str, dict[str, Any]], cap: int, is_pos: bool, prefix: str) -> list[TrainExample]:
        items = [v for v in d.values() if (bool(v["spans"]) if is_pos else True)]
        rng.shuffle(items)
        res: list[TrainExample] = []
        for idx_i, rec in enumerate(items[:cap]):
            h = _dh(rec["text"])
            if h in seen_hashes or h in eval_hashes:
                continue
            seen_hashes.add(h)
            if is_pos:
                spans = tuple(TrainSpan(start=s, end=e, label=l) for s, e, l in sorted(set(rec["spans"])))
                if not spans:
                    continue
                crit = int(any(s.label in ("CLOUD_KEY", "DB_CONNECTION_URI", "PRIVATE_KEY_MATERIAL", "PAYMENT_SAAS_KEY") for s in spans))
                res.append(
                    TrainExample(
                        id=f"g10_{prefix}_{idx_i:05d}",
                        language="en",
                        category=f"g10_{prefix}",
                        text=rec["text"],
                        spans=spans,
                        rubric=(1, 0, 0, crit),
                        source=f"gen10_{prefix}",
                    )
                )
            else:
                res.append(
                    TrainExample(
                        id=f"g10_{prefix}_{idx_i:05d}",
                        language="en",
                        category=f"g10_{prefix}",
                        text=rec["text"],
                        spans=(),
                        rubric=(0, 1, 0, 0),
                        source=f"gen10_{prefix}",
                    )
                )
        return res

    arena_exs = (
        fin_pii_exs
        + _sample_docs(buckets["prose_pw_pos"], 300, True, "prose_pw_pos")
        + _sample_docs(buckets["fleet_pos"], 800, True, "fleet_pos")
        + _sample_docs(buckets["fleet_neg"], 800, False, "fleet_neg")
        + _sample_docs(buckets["code_pos"], 450, True, "cred_pos")
        + _sample_docs(buckets["code_neg"], 550, False, "cred_neg")
    )

    # 4. Fast Live RSI Failure Mining using frozen Gen 9 INT8 ONNX (~4-6 ms/doc on CPU!)
    print(f"[Gen 10 Live RSI Mining] Scoring Gen 9 INT8 ONNX on {len(syn_clean)} contrastives + {len(arena_exs)} unseen real docs...")
    t_mine = time.perf_counter()
    guard_g9 = OnnxCRFEngine(model_dir=root / "checkpoints" / "gen_9_onnx", onnx_file="model_int8.onnx")
    pol = PolicyConfig()

    syn_counts = Counter()
    syn_weighted: list[TrainExample] = []
    for ex in syn_clean:
        dec = guard_g9.scan(ex.text, pol)
        pred_has = dec.action != "allow"
        gold_has = ex.rubric[0] == 1
        if gold_has and not pred_has:
            syn_counts["SYN_FN"] += 1
            syn_weighted.extend([ex] * 3)
        elif (not gold_has) and pred_has:
            syn_counts["SYN_FP"] += 1
            syn_weighted.extend([ex] * 2)
        else:
            syn_counts["SYN_OK"] += 1
            syn_weighted.append(ex)

    real_counts = Counter()
    real_selected: list[TrainExample] = []
    for ex in arena_exs:
        dec = guard_g9.scan(ex.text, pol)
        pred_has = dec.action != "allow"
        gold_has = ex.rubric[0] == 1
        p_real = dec.rubric_probs.get("HAS_REAL_SECRET", 0.0)
        if gold_has and not pred_has:
            real_counts["REAL_FN"] += 1
            real_selected.extend([ex] * 2)
        elif (not gold_has) and pred_has:
            real_counts["REAL_FP"] += 1
            real_selected.extend([ex] * 2)
        elif 0.15 <= p_real <= 0.85:
            real_counts["REAL_EDGE"] += 1
            real_selected.extend([ex] * 2)
        else:
            real_counts["REAL_OK"] += 1
            if rng.random() < 0.20:
                real_selected.append(ex)
    del guard_g9
    print(
        f"  Gen 9 RSI mining done in {time.perf_counter()-t_mine:.1f}s -> "
        f"syn={dict(syn_counts)} (kept {len(syn_weighted)}) | real={dict(real_counts)} (kept {len(real_selected)})"
    )

    full = base_corpus + syn_weighted + real_selected
    leaks = sum(1 for ex in full if _dh(ex.text) in eval_hashes)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} rows overlapped locked eval suites!"

    out_path = root / "data" / "gen10_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(
        f"[Gen 10 Corpus] base={len(base_corpus)} + g10_syn={len(syn_weighted)} + "
        f"g10_real={len(real_selected)} => TOTAL={len(full)} | all_11_suite_overlap=0"
    )
    return full


# ----------------------------------------------------------------------
# DATASET + COLLATE WITH OPTIONAL CHAR-CNN BYTE IDS
# ----------------------------------------------------------------------
class _CRFCharDistillDataset(Dataset):
    def __init__(
        self,
        examples: list[TrainExample],
        soft_logits: torch.Tensor | None,
        tokenizer: AutoTokenizer,
        max_length: int = 768,
        include_char_ids: bool = False,
        max_token_chars: int = 16,
    ) -> None:
        self.include_char_ids = include_char_ids
        self.max_token_chars = max_token_chars
        self.items: list[dict[str, Any]] = []
        for i, ex in enumerate(examples):
            enc = tokenizer(ex.text, truncation=True, max_length=max_length, return_offsets_mapping=True)
            offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
            spans = [(sp.start, sp.end, sp.label) for sp in ex.spans]
            bio = align_spans_to_bio(offsets, spans)
            item: dict[str, Any] = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "bio_targets": bio,
                "rubric_targets": list(ex.rubric),
                "teacher_logits": soft_logits[i].tolist() if soft_logits is not None else None,
            }
            if include_char_ids:
                item["char_ids"] = build_token_char_ids(ex.text, offsets, max_chars=max_token_chars)
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.items[i]


def _make_crf_char_collate(pad_id: int, include_char_ids: bool = False, max_token_chars: int = 16):
    pad_char_row = [CHAR_PAD_ID] * max_token_chars

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
        max_len = max(len(x["input_ids"]) for x in batch)
        ids, masks, bios, rubs, t_logs, c_ids = [], [], [], [], [], []
        has_kd = batch[0]["teacher_logits"] is not None
        for x in batch:
            pad = max_len - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad)
            masks.append(x["attention_mask"] + [0] * pad)
            bios.append(x["bio_targets"] + [-100] * pad)
            rubs.append(x["rubric_targets"])
            if has_kd:
                t_logs.append(x["teacher_logits"])
            if include_char_ids:
                c_ids.append(x["char_ids"] + [pad_char_row] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "bio_targets": torch.tensor(bios, dtype=torch.long),
            "rubric_targets": torch.tensor(rubs, dtype=torch.float32),
            "teacher_logits": torch.tensor(t_logs, dtype=torch.float32) if has_kd else None,
            "char_ids": torch.tensor(c_ids, dtype=torch.long) if include_char_ids else None,
        }

    return collate


def _calibrate_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    best_t, best_nll = 1.0, float("inf")
    for ts in range(5, 31):
        tv = ts / 10.0
        nll = torch.nn.functional.binary_cross_entropy_with_logits(logits / tv, targets).item()
        if nll < best_nll:
            best_nll, best_t = nll, tv
    return best_t


# ----------------------------------------------------------------------
# PHASE 2: OFFLINE TEACHER #1 — google/gemma-4-E2B-it (Text Backbone + LoRA)
# ----------------------------------------------------------------------
def train_teacher_gemma4(root: Path) -> None:
    examples = load_train_dataset(root / "data" / "gen10_pure_train.jsonl")
    dedup: list[TrainExample] = []
    seen: set[str] = set()
    for ex in examples:
        h = _dh(ex.text)
        if h not in seen:
            seen.add(h)
            dedup.append(ex)

    rng = random.Random(1001)
    rng.shuffle(dedup)
    val_n = max(600, int(0.07 * len(dedup)))
    val_data = dedup[:val_n]
    raw_train = dedup[val_n:]
    # Keep 100% of Gen 8/9/10 high-signal boundary/contrastive examples + stratified core up to 14,500 unique docs
    priority = [ex for ex in raw_train if ex.source.startswith(("gen10_", "gen9_", "gen8_", "gen7_", "gen6_contrastive"))]
    older = [ex for ex in raw_train if not ex.source.startswith(("gen10_", "gen9_", "gen8_", "gen7_", "gen6_contrastive"))]
    rng.shuffle(older)
    train_data = priority + older[: max(0, 14500 - len(priority))]
    rng.shuffle(train_data)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "google/gemma-4-E2B-it"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.perf_counter()
    tr_ds = _RubricOnlyDataset(train_data, tok, max_length=256)
    va_ds = _RubricOnlyDataset(val_data, tok, max_length=256)
    collate = _make_qwen_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=12, seed=1001)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=24, seed=1002)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    model = Gemma4RubricTeacher(model_id=model_id, use_lora=True, lora_r=16, lora_alpha=32.0).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.backbone.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[Teacher #1: google/gemma-4-E2B-it] train={len(train_data)} (priority={len(priority)}) val={len(val_data)} "
        f"batches={len(tr_loader)} trainable={sum(p.numel() for p in trainable_params)/1e6:.2f}M "
        f"(prep {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=1.5e-4, weight_decay=0.01)
    grad_accum = 3
    total_steps = math.ceil(len(tr_loader) / grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    out_dir = root / "checkpoints" / "gen_10_teacher_gemma4_e2b"
    t_start = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    run_loss = 0.0
    for step, batch in enumerate(tr_loader, start=1):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        y = batch["rubric_targets"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            logits = model(ids, mask)
            loss = model.compute_loss(logits, y)
        (loss / grad_accum).backward()
        run_loss += float(loss.item())
        if step % grad_accum == 0 or step == len(tr_loader):
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 100 == 0 or step == len(tr_loader):
            if device.type == "mps":
                torch.mps.empty_cache()
            print(
                f"    [Gemma-4-E2B-it] step={step}/{len(tr_loader)} "
                f"avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    if hasattr(model.backbone, "gradient_checkpointing_disable"):
        model.backbone.gradient_checkpointing_disable()
    model.eval()
    v_loss = 0.0
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["rubric_targets"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                l = model(ids, mask)
                v_loss += float(model.compute_loss(l, y).item())
            all_l.append(l.float().cpu())
            all_y.append(y.float().cpu())
    avg_va = v_loss / max(1, len(va_loader))
    best_t = _calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    model.rubric_temperature.fill_(best_t)
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 10,
            "role": "offline_teacher_gemma4_e2b",
            "val_loss": round(avg_va, 4),
            "calibrated_temperature": best_t,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(f"  [Gemma-4-E2B-it Done] val_loss={avg_va:.4f} | T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s -> {out_dir}", flush=True)

    # Cache soft logits across FULL gen10_pure_train.jsonl (scoring unique texts once!)
    print(f"[Distillation] Caching Gemma-4-E2B-it soft logits across {len(examples)} rows...", flush=True)
    t_kd = time.perf_counter()
    model.merge_lora()
    model.eval()
    unique_texts = list(dict.fromkeys(ex.text for ex in examples))
    uniq_ds = _RubricOnlyDataset(
        [TrainExample(id=str(i), language="en", category="", text=t, spans=(), rubric=(0, 0, 0, 0)) for i, t in enumerate(unique_texts)],
        tok,
        max_length=256,
    )
    len_order = sorted(range(len(unique_texts)), key=lambda i: len(uniq_ds.items[i]["input_ids"]))
    ordered_batches = [len_order[i : i + 24] for i in range(0, len(len_order), 24)]
    uniq_loader = DataLoader(uniq_ds, batch_sampler=ordered_batches, collate_fn=collate)
    uniq_mat = torch.zeros((len(unique_texts), 4), dtype=torch.float32)
    with torch.inference_mode():
        for b_idx, batch in enumerate(uniq_loader):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                l = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            uniq_mat[ordered_batches[b_idx]] = l.float().cpu()
            if (b_idx + 1) % 200 == 0:
                if device.type == "mps":
                    torch.mps.empty_cache()
                print(f"    [Gemma-4 KD cache] {b_idx+1}/{len(ordered_batches)} batches ({time.perf_counter()-t_kd:.1f}s)", flush=True)

    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    full_soft = torch.stack([uniq_mat[text_to_idx[ex.text]] for ex in examples], dim=0)
    kd_path = root / "data" / "gen10_gemma4_rubric_logits.pt"
    torch.save(full_soft, kd_path)
    print(f"  Cached Gemma-4-E2B-it soft logits {tuple(full_soft.shape)} in {time.perf_counter()-t_kd:.1f}s -> {kd_path}", flush=True)


# ----------------------------------------------------------------------
# PHASE 3: OFFLINE TEACHER #2 — jhu-clsp/mmBERT-base + CRF (Token & Rubric Teacher!)
# ----------------------------------------------------------------------
def train_teacher_mmbert_base(root: Path) -> None:
    examples = load_train_dataset(root / "data" / "gen10_pure_train.jsonl")
    gemma_kd_path = root / "data" / "gen10_gemma4_rubric_logits.pt"
    gemma_soft = torch.load(gemma_kd_path, map_location="cpu", weights_only=True) if gemma_kd_path.exists() else None

    idxs = list(range(len(examples)))
    random.Random(1003).shuffle(idxs)
    val_n = max(600, int(0.07 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    tr_exs = [examples[i] for i in tr_idx]
    va_exs = [examples[i] for i in val_idx]
    tr_kd = gemma_soft[tr_idx] if gemma_soft is not None else None
    va_kd = gemma_soft[val_idx] if gemma_soft is not None else None

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "jhu-clsp/mmBERT-base"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _CRFCharDistillDataset(tr_exs, tr_kd, tok, max_length=768, include_char_ids=False)
    va_ds = _CRFCharDistillDataset(va_exs, va_kd, tok, max_length=768, include_char_ids=False)
    collate = _make_crf_char_collate(pad_id, include_char_ids=False)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=12, seed=1004)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=24, seed=1005)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    model = PureNeuralMMBertCRF(model_id=model_id, use_char_cnn=False).to(device)
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    crf_params = [p for n, p in model.named_parameters() if n.startswith("crf.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "crf."))]

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 4e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 2e-4, "weight_decay": 0.01},
            {"params": crf_params, "lr": 5e-3, "weight_decay": 0.0},
        ]
    )
    epochs = 3
    grad_accum = 3
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(25, int(0.08 * total_steps)), total_steps)

    print(
        f"[Teacher #2: jhu-clsp/mmBERT-base + CRF] train={len(tr_exs)} val={len(va_exs)} "
        f"batches={len(tr_loader)} epochs={epochs} (prep {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    out_dir = root / "checkpoints" / "gen_10_teacher_mmbert_base"
    best_val = float("inf")
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(tr_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            bio_y = batch["bio_targets"].to(device)
            rub_y = batch["rubric_targets"].to(device)
            t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                em, r_l = model(ids, mask)
            loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=t_l, kd_alpha=0.35, kd_temp=2.0)
            (loss / grad_accum).backward()
            run_loss += float(loss.item())
            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 400 == 0:
                print(
                    f"    [mmBERT-base] ep={ep} step={step}/{len(tr_loader)} "
                    f"avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

        model.eval()
        v_loss = 0.0
        with torch.inference_mode():
            for batch in va_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                bio_y = batch["bio_targets"].to(device)
                rub_y = batch["rubric_targets"].to(device)
                t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    em, r_l = model(ids, mask)
                vl, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=t_l, kd_alpha=0.35, kd_temp=2.0)
                v_loss += float(vl.item())
        avg_va = v_loss / max(1, len(va_loader))
        print(
            f"  [mmBERT-base] Epoch {ep}/{epochs} | train_loss={run_loss/len(tr_loader):.4f} | "
            f"val_loss={avg_va:.4f} | elapsed={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )
        if avg_va < best_val:
            best_val = avg_va
            model.save_checkpoint(out_dir, extra_meta={"generation": 10, "role": "offline_teacher_mmbert_base", "best_val_loss": round(best_val, 4)})

    best_m = PureNeuralMMBertCRF.load_checkpoint(out_dir, device=device)
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl = best_m(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_l.append((rl * best_m.rubric_temperature).float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    best_t = _calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    best_m.rubric_temperature.fill_(best_t)
    best_m.save_checkpoint(
        out_dir,
        extra_meta={"generation": 10, "role": "offline_teacher_mmbert_base", "best_val_loss": round(best_val, 4), "calibrated_temperature": best_t, "train_seconds": round(time.perf_counter() - t_start, 1)},
    )
    print(f"  [mmBERT-base Teacher Calibrated] T={best_t:.2f} -> {out_dir}")

    # Cache mmBERT-base rubric soft logits AND build the Multi-Family Ensemble soft logits!
    t_kd = time.perf_counter()
    unique_texts = list(dict.fromkeys(ex.text for ex in examples))
    uniq_ds = _RubricOnlyDataset(
        [TrainExample(id=str(i), language="en", category="", text=t, spans=(), rubric=(0, 0, 0, 0)) for i, t in enumerate(unique_texts)],
        tok,
        max_length=768,
    )
    len_order = sorted(range(len(unique_texts)), key=lambda i: len(uniq_ds.items[i]["input_ids"]))
    ordered_batches = [len_order[i : i + 32] for i in range(0, len(len_order), 32)]
    uniq_loader = DataLoader(uniq_ds, batch_sampler=ordered_batches, collate_fn=_make_qwen_collate(pad_id))
    uniq_mat = torch.zeros((len(unique_texts), 4), dtype=torch.float32)
    with torch.inference_mode():
        for b_idx, batch in enumerate(uniq_loader):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl = best_m(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            uniq_mat[ordered_batches[b_idx]] = rl.float().cpu()
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    base_soft = torch.stack([uniq_mat[text_to_idx[ex.text]] for ex in examples], dim=0)
    torch.save(base_soft, root / "data" / "gen10_mmbert_base_rubric_logits.pt")

    if gemma_soft is not None:
        ens_soft = 0.65 * gemma_soft + 0.35 * base_soft
    else:
        ens_soft = base_soft
    ens_path = root / "data" / "gen10_ensemble_rubric_logits.pt"
    torch.save(ens_soft, ens_path)
    print(f"  Cached Multi-Family Ensemble soft logits (0.65*Gemma-4-E2B-it + 0.35*mmBERT-base) {tuple(ens_soft.shape)} in {time.perf_counter()-t_kd:.1f}s -> {ens_path}")


# ----------------------------------------------------------------------
# PHASE 4 & 5: CONTROLLED STUDENT TRAINING (10a Clean vs 10b Char-CNN)
# ----------------------------------------------------------------------
def train_student_gen10(root: Path, use_char_cnn: bool, out_name: str, onnx_out_name: str) -> None:
    examples = load_train_dataset(root / "data" / "gen10_pure_train.jsonl")
    ens_path = root / "data" / "gen10_ensemble_rubric_logits.pt"
    soft_logits = torch.load(ens_path, map_location="cpu", weights_only=True) if ens_path.exists() else None

    idxs = list(range(len(examples)))
    random.Random(1010).shuffle(idxs)
    val_n = max(600, int(0.07 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    tr_exs = [examples[i] for i in tr_idx]
    va_exs = [examples[i] for i in val_idx]
    tr_kd = soft_logits[tr_idx] if soft_logits is not None else None
    va_kd = soft_logits[val_idx] if soft_logits is not None else None

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "jhu-clsp/mmBERT-small"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _CRFCharDistillDataset(tr_exs, tr_kd, tok, max_length=768, include_char_ids=use_char_cnn)
    va_ds = _CRFCharDistillDataset(va_exs, va_kd, tok, max_length=768, include_char_ids=use_char_cnn)
    collate = _make_crf_char_collate(pad_id, include_char_ids=use_char_cnn)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1011)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1012)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    # Load frozen same-tokenizer mmBERT-base teacher for ONLINE token-level BIO emission KD!
    base_teacher_dir = root / "checkpoints" / "gen_10_teacher_mmbert_base"
    tok_teacher: PureNeuralMMBertCRF | None = None
    if base_teacher_dir.exists():
        tok_teacher = PureNeuralMMBertCRF.load_checkpoint(base_teacher_dir, device=device)
        tok_teacher.eval()
        for p in tok_teacher.parameters():
            p.requires_grad_(False)
        print(f"  Loaded frozen same-tokenizer mmBERT-base teacher for online token-level emission KL KD!")

    model = PureNeuralMMBertCRF(model_id=model_id, use_char_cnn=use_char_cnn).to(device)
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    crf_params = [p for n, p in model.named_parameters() if n.startswith("crf.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "crf."))]

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 6e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 2.5e-4, "weight_decay": 0.01},
            {"params": crf_params, "lr": 5e-3, "weight_decay": 0.0},
        ]
    )
    epochs = 4
    grad_accum = 2
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(25, int(0.08 * total_steps)), total_steps)

    tag = "Gen 10b (Char-CNN)" if use_char_cnn else "Gen 10a (Clean)"
    print(
        f"[Train {tag}] train={len(tr_exs)} val={len(va_exs)} batches={len(tr_loader)} "
        f"use_char_cnn={use_char_cnn} tok_kd={tok_teacher is not None} (prep {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    out_dir = root / "checkpoints" / out_name
    best_val = float("inf")
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(tr_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            bio_y = batch["bio_targets"].to(device)
            rub_y = batch["rubric_targets"].to(device)
            t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None
            c_ids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None

            t_em = None
            if tok_teacher is not None:
                with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    t_em, _ = tok_teacher(ids, mask)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                em, r_l = model(ids, mask, char_ids=c_ids)
            loss, _, _ = model.compute_loss(
                em,
                r_l,
                bio_y,
                rub_y,
                mask,
                teacher_rubric_logits=t_l,
                teacher_emissions=t_em,
                kd_alpha=0.50,
                tok_kd_weight=0.35 if t_em is not None else 0.0,
                kd_temp=2.0,
            )
            (loss / grad_accum).backward()
            run_loss += float(loss.item())
            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 400 == 0:
                print(
                    f"    [{tag}] ep={ep} step={step}/{len(tr_loader)} "
                    f"avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

        model.eval()
        v_loss = 0.0
        with torch.inference_mode():
            for batch in va_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                bio_y = batch["bio_targets"].to(device)
                rub_y = batch["rubric_targets"].to(device)
                t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None
                c_ids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    em, r_l = model(ids, mask, char_ids=c_ids)
                vl, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=t_l, kd_alpha=0.50, tok_kd_weight=0.0, kd_temp=2.0)
                v_loss += float(vl.item())
        avg_va = v_loss / max(1, len(va_loader))
        gate_str = f" | char_gate={model.char_cnn.gate.item():.4f}" if model.char_cnn is not None else ""
        print(
            f"  [{tag}] Epoch {ep}/{epochs} | train_loss={run_loss/len(tr_loader):.4f} | "
            f"val_loss={avg_va:.4f}{gate_str} | elapsed={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )
        if avg_va < best_val:
            best_val = avg_va
            model.save_checkpoint(out_dir, extra_meta={"generation": 10, "variant": out_name, "best_val_loss": round(best_val, 4)})

    best_m = PureNeuralMMBertCRF.load_checkpoint(out_dir, device=device)
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            c_ids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl = best_m(batch["input_ids"].to(device), batch["attention_mask"].to(device), char_ids=c_ids)
            all_l.append((rl * best_m.rubric_temperature).float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    best_t = _calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    best_m.rubric_temperature.fill_(best_t)
    best_m.save_checkpoint(
        out_dir,
        extra_meta={"generation": 10, "variant": out_name, "best_val_loss": round(best_val, 4), "calibrated_temperature": best_t, "train_seconds": round(time.perf_counter() - t_start, 1)},
    )
    print(f"  [{tag} Calibrated] T={best_t:.2f} -> exporting ONNX bundle to checkpoints/{onnx_out_name}...")
    export_gen9_onnx_bundle(ckpt_dir=out_dir, out_dir=root / "checkpoints" / onnx_out_name, save_bf16_safetensors=True, generation=10)


# ----------------------------------------------------------------------
# PHASE 6: QUANTIZATION-AWARE TRAINING (QAT) A/B EXPERIMENT
# ----------------------------------------------------------------------
def train_qat_experiment(root: Path, base_ckpt: Path, out_name: str, onnx_out_name: str) -> None:
    examples = load_train_dataset(root / "data" / "gen10_pure_train.jsonl")
    ens_path = root / "data" / "gen10_ensemble_rubric_logits.pt"
    soft_logits = torch.load(ens_path, map_location="cpu", weights_only=True) if ens_path.exists() else None

    idxs = list(range(len(examples)))
    random.Random(1010).shuffle(idxs)
    val_n = max(600, int(0.07 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PureNeuralMMBertCRF.load_checkpoint(base_ckpt, device=device)
    model.rubric_temperature.fill_(1.0)
    use_char = bool(model.use_char_cnn)

    tok = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    tr_ds = _CRFCharDistillDataset([examples[i] for i in tr_idx], soft_logits[tr_idx] if soft_logits is not None else None, tok, max_length=768, include_char_ids=use_char)
    va_ds = _CRFCharDistillDataset([examples[i] for i in val_idx], soft_logits[val_idx] if soft_logits is not None else None, tok, max_length=768, include_char_ids=use_char)
    collate = _make_crf_char_collate(pad_id, include_char_ids=use_char)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1020)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1021)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True)
    print(f"[QAT Fake-INT8] Warm-starting from {base_ckpt.name} | wrapped {n_wrapped} encoder Linear layers (heads/CRF exact FP32)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
    grad_accum = 2
    total_steps = math.ceil(len(tr_loader) / grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(20, int(0.10 * total_steps)), total_steps)

    t_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    run_loss = 0.0
    for step, batch in enumerate(tr_loader, start=1):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        bio_y = batch["bio_targets"].to(device)
        rub_y = batch["rubric_targets"].to(device)
        t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None
        c_ids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
            em, r_l = model(ids, mask, char_ids=c_ids)
        loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=t_l, kd_alpha=0.50, kd_temp=2.0)
        (loss / grad_accum).backward()
        run_loss += float(loss.item())
        if step % grad_accum == 0 or step == len(tr_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 400 == 0:
            print(f"    [QAT] step={step}/{len(tr_loader)} avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    # Calibrate temperature UNDER fake-INT8 quantization so INT8 ONNX logits are calibrated!
    model.eval()
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            c_ids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), char_ids=c_ids)
            all_l.append(rl.float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    best_t = _calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    model.rubric_temperature.fill_(best_t)

    # Unwrap FakeInt8Linear back to clean nn.Linear before saving & exporting ONNX!
    disable_qat_fake_int8(model)
    out_dir = root / "checkpoints" / out_name
    model.save_checkpoint(
        out_dir,
        extra_meta={"generation": 10, "variant": out_name, "qat_from": base_ckpt.name, "calibrated_temperature": best_t, "train_seconds": round(time.perf_counter() - t_start, 1)},
    )
    print(f"  [QAT Done] T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s -> exporting ONNX bundle to checkpoints/{onnx_out_name}...")
    export_gen9_onnx_bundle(ckpt_dir=out_dir, out_dir=root / "checkpoints" / onnx_out_name, save_bf16_safetensors=True, generation=10)


# ----------------------------------------------------------------------
# PHASE 7: FULL 12-SUITE RETAIN / DROP BENCHMARK MATRIX
# ----------------------------------------------------------------------
def _eval_onnx_suite(
    engine: OnnxCRFEngine,
    examples: list[GoldExample],
    name: str,
    exclude_pii_spans: bool = False,
) -> EvalReport:
    pol = PolicyConfig()
    for ex in examples[:2]:
        engine.scan(ex.text, pol)
    pred_flags: list[bool] = []
    pred_spans = []
    latencies: list[float] = []
    for ex in examples:
        t0 = time.perf_counter()
        dec = engine.scan(ex.text, pol)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if exclude_pii_spans:
            non_pii = [s for s in dec.spans if s.label != "WEB_PII_SENSITIVE"]
            flag = bool(non_pii)
            pred_flags.append(flag)
            pred_spans.append(non_pii)
        else:
            pred_flags.append(dec.action != "allow")
            pred_spans.append(dec.spans)
    return evaluate_predictions(name, examples, pred_flags, pred_spans, latencies)


def run_ab_comparison(root: Path, model_specs: list[str], json_out: Path) -> None:
    """Evaluate multiple ONNX model bundles side-by-side on ALL 12 suites (8 core + 4 blind external)."""
    gold = load_gold_benchmark(root / "eval" / "gold_eval.jsonl")
    stress = load_gold_benchmark(root / "eval" / "stress_eval.jsonl")
    agent_no_pii = [e for e in gold if e.bucket != "pii"] + [e for e in stress if e.bucket != "wild_pii"]

    suites: list[tuple[str, list[GoldExample], bool]] = [
        ("creddata", load_gold_benchmark(root / "eval" / "creddata_unseen_eval.jsonl"), False),
        ("edges", load_gold_benchmark(root / "eval" / "betterleaks_adopted_edges.jsonl"), False),
        ("agentic", agent_no_pii, False),
        ("public", load_gold_benchmark(root / "eval" / "public_real_eval.jsonl"), False),
        ("gold", gold, False),
        ("stress", stress, False),
        ("betterleaks_448", load_gold_benchmark(root / "eval" / "betterleaks_official_rules.jsonl"), False),
        ("gitleaks_215", load_gold_benchmark(root / "eval" / "gitleaks_official_suite.jsonl"), False),
        ("X1_kingfisher", load_gold_benchmark(root / "eval" / "blind_x1_kingfisher.jsonl"), False),
        ("X2_arthur_sec", load_gold_benchmark(root / "eval" / "blind_x2_arthur_ai.jsonl"), True),
        ("X3_yelp", load_gold_benchmark(root / "eval" / "blind_x3_yelp_detect_secrets.jsonl"), False),
        ("X4_um_dlp_pci", load_gold_benchmark(root / "eval" / "blind_x4_um_dlp_pci_pii.jsonl"), False),
    ]

    # Parse specs of form label=dir:onnx_file
    engines: list[tuple[str, OnnxCRFEngine, float]] = []
    for spec in model_specs:
        label, path_part = spec.split("=", 1)
        if ":" in path_part:
            mdir_s, ofile = path_part.rsplit(":", 1)
        else:
            mdir_s, ofile = path_part, "model_int8.onnx"
        mdir = root / mdir_s if not Path(mdir_s).is_absolute() else Path(mdir_s)
        eng = OnnxCRFEngine(model_dir=mdir, onnx_file=ofile)
        size_mb = round(eng.onnx_path.stat().st_size / (1024 * 1024), 2)
        engines.append((label, eng, size_mb))

    report: dict[str, Any] = {"models": {lbl: {"path": str(e.onnx_path), "size_mb": sz} for lbl, e, sz in engines}, "suites": {}}

    for sname, sdata, no_pii in suites:
        print(f"\n=== {sname} (n={len(sdata)}) ===")
        report["suites"][sname] = {}
        for lbl, eng, sz in engines:
            rep = _eval_onnx_suite(eng, sdata, lbl, exclude_pii_spans=no_pii)
            report["suites"][sname][lbl] = asdict(rep)
            print(
                f"  {lbl:24s} ({sz:5.1f}MB) | Rec={rep.prompt_recall*100:5.1f}% Prec={rep.prompt_precision*100:5.1f}% "
                f"F1={rep.prompt_f1*100:5.1f}% | FPR={rep.benign_fpr*100:4.1f}% | SpanF1={rep.span_f1*100:5.1f}% | "
                f"p50={rep.p50_ms:5.2f}ms p95={rep.p95_ms:5.2f}ms",
                flush=True,
            )

    # Print crisp macro summary across all 12 suites + core 4 + blind 4
    print("\n================ MACRO SUMMARY ================")
    core_keys = ["creddata", "edges", "agentic", "public"]
    blind_keys = ["X1_kingfisher", "X2_arthur_sec", "X3_yelp", "X4_um_dlp_pci"]
    all_keys = [s[0] for s in suites]
    for lbl, _, sz in engines:
        c_f1 = sum(report["suites"][k][lbl]["prompt_f1"] for k in core_keys) / len(core_keys) * 100
        b_f1 = sum(report["suites"][k][lbl]["prompt_f1"] for k in blind_keys) / len(blind_keys) * 100
        a_f1 = sum(report["suites"][k][lbl]["prompt_f1"] for k in all_keys) / len(all_keys) * 100
        c_fpr = sum(report["suites"][k][lbl]["benign_fpr"] for k in core_keys) / len(core_keys) * 100
        c_p50 = sum(report["suites"][k][lbl]["p50_ms"] for k in core_keys) / len(core_keys)
        print(
            f"  {lbl:24s} ({sz:5.1f}MB) | Core4 F1={c_f1:5.2f}% (FPR={c_fpr:4.2f}%) | "
            f"Blind4 F1={b_f1:5.2f}% | All12 F1={a_f1:5.2f}% | Core p50={c_p50:5.2f}ms"
        )

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full A/B matrix -> {json_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 10 Multi-Teacher RSI + Char-CNN + QAT Experiment Suite")
    parser.add_argument(
        "--phase",
        required=True,
        choices=["data", "teacher_gemma4", "teacher_mmbert_base", "train_10a", "train_10b_charcnn", "train_qat", "eval_compare"],
    )
    parser.add_argument("--base-ckpt", type=Path, default=None)
    parser.add_argument("--out-name", default="gen_10_qat_crf")
    parser.add_argument("--onnx-out-name", default="gen_10_qat_onnx")
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--json-out", type=Path, default=Path("eval/gen10_ab_matrix.json"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    if args.phase == "data":
        build_gen10_corpus(root)
    elif args.phase == "teacher_gemma4":
        train_teacher_gemma4(root)
    elif args.phase == "teacher_mmbert_base":
        train_teacher_mmbert_base(root)
    elif args.phase == "train_10a":
        train_student_gen10(root, use_char_cnn=False, out_name="gen_10a_clean_crf", onnx_out_name="gen_10a_onnx")
    elif args.phase == "train_10b_charcnn":
        train_student_gen10(root, use_char_cnn=True, out_name="gen_10b_charcnn_crf", onnx_out_name="gen_10b_onnx")
    elif args.phase == "train_qat":
        base = args.base_ckpt or (root / "checkpoints" / "gen_10a_clean_crf")
        train_qat_experiment(root, base_ckpt=base, out_name=args.out_name, onnx_out_name=args.onnx_out_name)
    elif args.phase == "eval_compare":
        run_ab_comparison(root, args.models, root / args.json_out if not args.json_out.is_absolute() else args.json_out)


if __name__ == "__main__":
    main()

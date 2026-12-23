"""Gen 12: Pure-Neural Byte-Boundary + Multi-Source Hardened LwF-QAT Training Pipeline.

Major upgrades over Gen 11:
  1. Architecture: Contextual Sub-Token UTF-8 Byte-Boundary Head (`use_char_boundary=True`, ~29K params)
     attached to `CharCNNFusion`, eliminating BPE delimiter fusion bugs (`!",`, `";`, triple quotes, `</`)
     with 100% pure-neural byte precision so code redaction preserves JSON/YAML/TOML/Python/XML/INI/code syntax.
  2. Multi-Source Public Data Expansion (strictly TRAIN/DEV splits, hard-asserted 0 SHA-256 overlap
     across ALL 15 locked eval suites + ALL 2,425 CredDetX test docs + raw scanner dumps):
       - Full Gen 11 replay (`~34.7K` rows) with LwF KL anchoring from frozen `gen_11_onnx/model_int8.onnx`
       - `CobuildX-AI/CredDetX` (`dev` split only; `test` split strictly locked as X5)
       - `nekomimi-llc/egemma-pii-secrets-synthetic` (`secrets_in_context` train + `llm_lookalikes` non-X7 train)
       - `nvidia/Nemotron-PII` (`train` split only: structured/unstructured financial PII + clean enterprise hard negs)
       - `gretelai/synthetic_pii_finance_multilingual` (`train` split only: 7-language financial PII)
       - Targeted Code-Syntax, Multi-Secret, Delimiter-Boundary & Hard-Negative FP-Killer Contrastives
         (lockfiles sha512/Cargo.lock/go.sum, DNA, ALL-CAPS, SVG/base64, bcrypt/argon2, env templates,
         bare `token = "ghp_..."`, modern vendor keys, multi-secret configs, unbroken long tokens).
  3. Two-Stage Training:
       - Stage A: Fast frozen-encoder warmup of the new 29K-param `CharBoundaryHead` (~35s on MPS)
       - Stage B: 2-Epoch Joint LwF-QAT (FakeInt8Linear on all 88 encoder Linear layers, exact FP32 heads)
         with boundary-weighted per-byte BCE + CRF NLL + rubric BCE + frozen Gen 11 ONNX KL anchoring.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import itertools
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from lacuna.crf_model import (
    PureNeuralMMBertCRF,
    build_token_char_ids,
    disable_qat_fake_int8,
    enable_qat_fake_int8,
)
from lacuna.export_crf_onnx import export_gen9_onnx_bundle
from lacuna.onnx_crf_engine import OnnxCRFEngine
from lacuna.taxonomy import BIO_LABEL2ID, PolicyConfig
from training.run_gen6_pure_neural import _LengthGroupedBatchSampler
from training.run_gen10_experiments import _calibrate_temperature, _load_all_eval_hashes
from training.synthetic_webdev import (
    TrainExample,
    TrainSpan,
    _alnum,
    _build,
    load_train_dataset,
    save_train_dataset,
)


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

_NEMOTRON_KEEP_LABELS: dict[str, str] = {
    "credit_debit_card": "WEB_PII_SENSITIVE",
    "ssn": "WEB_PII_SENSITIVE",
    "password": "GENERIC_PASSWORD_SECRET",
    "api_key": "AI_API_KEY",
}

_GRETEL_KEEP_LABELS: dict[str, str] = {
    "iban": "WEB_PII_SENSITIVE",
    "credit_card_number": "WEB_PII_SENSITIVE",
    "ssn": "WEB_PII_SENSITIVE",
    "password": "GENERIC_PASSWORD_SECRET",
    "api_key": "AI_API_KEY",
}

_GRETEL_LANG_MAP: dict[str, str] = {
    "English": "en",
    "German": "de",
    "France": "fr",
    "French": "fr",
    "Spanish": "es",
    "Italian": "it",
    "Dutch": "nl",
    "Swedish": "sv",
}


def _dh(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def _load_extended_eval_hashes(root: Path) -> set[str]:
    hashes = _load_all_eval_hashes(root)
    cdx_lock = root / "eval" / "creddetx_test_lock_hashes.txt"
    if cdx_lock.exists():
        hashes |= {ln.strip() for ln in cdx_lock.read_text(encoding="utf-8").splitlines() if ln.strip()}
    return hashes


def _crop_long_doc_around_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    max_chars: int = 1800,
) -> tuple[str, list[tuple[int, int, str]]]:
    """Crop multi-KB docs cleanly on line boundaries so all secret spans fit inside 768 training tokens."""
    if len(text) <= max_chars:
        return text, spans
    if not spans:
        cut = text.rfind("\n", max_chars // 2, max_chars)
        end = cut if cut > 0 else max_chars
        return text[:end], []

    first_s = min(s for s, _, _ in spans)
    last_e = max(e for _, e, _ in spans)
    if last_e - first_s <= max_chars - 200:
        pad = (max_chars - (last_e - first_s)) // 2
        w_start = max(0, first_s - pad)
        w_end = min(len(text), w_start + max_chars)
        w_start = max(0, w_end - max_chars)
    else:
        w_start = max(0, first_s - 180)
        w_end = min(len(text), w_start + max_chars)

    if w_start > 0:
        nl = text.find("\n", w_start, min(first_s, w_start + 120))
        if nl != -1 and nl + 1 <= first_s:
            w_start = nl + 1
    if w_end < len(text):
        nl = text.rfind("\n", max(w_start + 200, w_end - 120), w_end)
        if nl != -1 and nl >= min(last_e, w_end):
            w_end = nl

    cropped = text[w_start:w_end]
    shifted = [
        (s - w_start, e - w_start, lbl)
        for s, e, lbl in spans
        if w_start <= s < e <= w_end
    ]
    return cropped, shifted


def _harvest_external_datasets(
    root: Path,
    eval_hashes: set[str],
    seen_hashes: set[str],
    rng: random.Random,
) -> list[TrainExample]:
    from datasets import load_dataset

    harvested: list[TrainExample] = []
    stats = Counter()

    def _add(
        ex_id: str,
        lang: str,
        cat: str,
        text: str,
        raw_spans: list[tuple[int, int, str]],
        source: str,
        is_placeholder: bool = False,
    ) -> None:
        if not text or not text.strip():
            return
        full_h = _dh(text)
        if full_h in eval_hashes:
            stats["blocked_eval_leak"] += 1
            return
        cropped, adj_spans = _crop_long_doc_around_spans(text, raw_spans, max_chars=1800)
        h = _dh(cropped)
        if h in eval_hashes or h in seen_hashes:
            return
        seen_hashes.add(h)
        # Drop overlapping spans cleanly (keep longest)
        dedup: list[TrainSpan] = []
        for s, e, lbl in sorted(set(adj_spans), key=lambda x: (x[0], -(x[1] - x[0]))):
            if 0 <= s < e <= len(cropped) and all(e <= d.start or s >= d.end for d in dedup):
                dedup.append(TrainSpan(start=s, end=e, label=lbl))
        has_sec = int(bool(dedup))
        crit = int(any(sp.label in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI") for sp in dedup))
        rub = (has_sec, int(not has_sec and is_placeholder), 0, crit)
        harvested.append(
            TrainExample(
                id=ex_id,
                language=lang,
                category=cat,
                text=cropped,
                spans=tuple(dedup),
                rubric=rub,
                source=source,
            )
        )
        stats[source] += 1

    # 1. CobuildX-AI/CredDetX (`dev` split ONLY — `test` split is 100% locked as X5!)
    print("  [Gen 12 Data] Loading CobuildX-AI/CredDetX (dev split only)...", flush=True)
    cdx_dev = load_dataset("CobuildX-AI/CredDetX", split="dev")
    for r in cdx_dev:
        spans = [
            (int(sp["start"]), int(sp["end"]), _CDX_LABEL_MAP.get(sp["label"], "GENERIC_PASSWORD_SECRET"))
            for sp in r["spans"]
        ]
        _add(
            f"g12_cdx_{r['id']}",
            "en",
            f"cdx_{r['meta']['context_type']}",
            r["text"],
            spans,
            "gen12_creddetx_dev",
            is_placeholder=(not spans),
        )

    # 2. nekomimi-llc/egemma-pii-secrets-synthetic (`secrets_in_context` train split ONLY!)
    print("  [Gen 12 Data] Loading egemma secrets_in_context (train split only)...", flush=True)
    eg_sec = load_dataset("nekomimi-llc/egemma-pii-secrets-synthetic", "secrets_in_context", split="train")
    for i, r in enumerate(eg_sec):
        spans = [(int(sp["start"]), int(sp["end"]), "GENERIC_PASSWORD_SECRET") for sp in r["spans"]]
        _add(
            f"g12_egsec_{i:05d}",
            "en",
            "egemma_sec",
            r["text"],
            spans,
            "gen12_egemma_sec",
            is_placeholder=(not spans),
        )

    # 3. nekomimi-llc/egemma-pii-secrets-synthetic (`llm_lookalikes` non-X7 train split ONLY!)
    print("  [Gen 12 Data] Loading egemma llm_lookalikes (strictly excluding X7 holdout)...", flush=True)
    eg_look = load_dataset("nekomimi-llc/egemma-pii-secrets-synthetic", "llm_lookalikes", split="train")
    for i, r in enumerate(eg_look):
        spans = [
            (int(sp["start"]), int(sp["end"]), _EGEMMA_TYPE_MAP.get(str(sp.get("type", "")).lower(), "GENERIC_PASSWORD_SECRET"))
            for sp in r["secrets"]
        ]
        _add(
            f"g12_eglook_{i:05d}",
            "en",
            "egemma_lookalike",
            r["text"],
            spans,
            "gen12_egemma_lookalike",
            is_placeholder=(not spans),
        )

    # 4. nvidia/Nemotron-PII (`train` split ONLY: high-precision PCI/cred positives + clean non-secret enterprise negatives!)
    print("  [Gen 12 Data] Streaming nvidia/Nemotron-PII (train split only)...", flush=True)
    ds_nem = load_dataset("nvidia/Nemotron-PII", split="train", streaming=True)
    nem_pos = 0
    nem_neg = 0
    _dummy_pats = ("123456", "000000", "111111", "4242-4242", "999999", "1234-5678")
    for i, r in enumerate(itertools.islice(ds_nem, 22000)):
        if nem_pos >= 500 and nem_neg >= 1300:
            break
        raw_s = ast.literal_eval(r["spans"]) if isinstance(r["spans"], str) else r["spans"]
        kept = [
            (int(sp["start"]), int(sp["end"]), _NEMOTRON_KEEP_LABELS[sp["label"]])
            for sp in raw_s
            if sp["label"] in _NEMOTRON_KEEP_LABELS
            and not any(dp in r["text"][int(sp["start"]):int(sp["end"])] for dp in _dummy_pats)
        ]
        has_any_fin = any(sp["label"] in ("credit_debit_card", "ssn", "bank_routing_number", "account_number", "password", "api_key") for sp in raw_s)
        if kept and nem_pos < 500:
            _add(f"g12_nem_pos_{i:06d}", "en", f"nem_{r['document_format']}", r["text"], kept, "gen12_nemotron_pos")
            nem_pos += 1
        elif (not has_any_fin) and nem_neg < 1300 and (i % 3 == 0):
            _add(
                f"g12_nem_neg_{i:06d}",
                "en",
                f"nem_clean_{r['document_format']}",
                r["text"],
                [],
                "gen12_nemotron_clean_neg",
                is_placeholder=True,
            )
            nem_neg += 1

    # 5. gretelai/synthetic_pii_finance_multilingual (`train` split ONLY!)
    print("  [Gen 12 Data] Streaming gretelai/synthetic_pii_finance_multilingual (train split only)...", flush=True)
    ds_gr = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="train", streaming=True)
    gr_pos = 0
    gr_neg = 0
    for i, r in enumerate(itertools.islice(ds_gr, 12000)):
        if gr_pos >= 500 and gr_neg >= 450:
            break
        raw_s = json.loads(r["pii_spans"]) if isinstance(r["pii_spans"], str) else r["pii_spans"]
        kept = [
            (int(sp["start"]), int(sp["end"]), _GRETEL_KEEP_LABELS[sp["label"]])
            for sp in raw_s
            if sp["label"] in _GRETEL_KEEP_LABELS
            and not any(dp in r["generated_text"][int(sp["start"]):int(sp["end"])] for dp in _dummy_pats)
        ]
        has_any_fin = any(sp["label"] in ("iban", "credit_card_number", "ssn", "bank_routing_number", "password", "api_key") for sp in raw_s)
        lang = _GRETEL_LANG_MAP.get(r.get("language", "English"), "en")
        if kept and gr_pos < 500:
            _add(f"g12_gr_pos_{i:06d}", lang, "gretel_fin", r["generated_text"], kept, "gen12_gretel_fin_pos")
            gr_pos += 1
        elif (not has_any_fin) and gr_neg < 450 and (i % 4 == 0):
            _add(
                f"g12_gr_neg_{i:06d}",
                lang,
                "gretel_clean",
                r["generated_text"],
                [],
                "gen12_gretel_fin_neg",
                is_placeholder=True,
            )
            gr_neg += 1

    print(f"  [Gen 12 External Harvest] {dict(stats)} (total={len(harvested)})", flush=True)
    return harvested


def _build_gen12_syntax_and_hardneg_curriculum(rng: random.Random) -> list[TrainExample]:
    """Build 2,400 targeted code-syntax boundary, multi-secret, vendor-key, and FP-killer contrastives."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g12_syn_{tag}_{idx:05d}"

    words_a = ["crimson", "silver", "emerald", "copper", "indigo", "obsidian", "saffron", "marble", "juniper", "cobalt"]
    words_b = ["summit", "canyon", "harbor", "meadow", "glacier", "falcon", "orchid", "lantern", "compass", "citadel"]

    def _bang_pw() -> str:
        p = rng.choice(["!", "#", "?", "@", "$", "%"])
        return f"{rng.choice(words_a)}-{rng.choice(words_b)}-{rng.randint(100,999)}{p}"

    openssh_hdr = (
        b"openssh-key-v1\x00\x00\x00\x00none\x00\x00\x00\x00none\x00\x00\x00\x00\x00\x00\x00\x01"
        b"\x00\x00\x003\x00\x00\x00\x0bssh-ed25519\x00\x00\x00 "
    )

    # ------------------------------------------------------------------
    # BLOCK A: Syntax-Critical Multi-Secret Code & Delimiter-Fusion Contrastives (1,200 docs)
    # Deliberately hits BPE merged boundary tokens: `!",`, `!"`, `";`, `';`, `')`, `"}`, `</`, `"""`, `="`, `:"`
    # ------------------------------------------------------------------
    for i in range(1200):
        pw1 = _bang_pw()
        pw2 = _bang_pw()
        ghp = f"ghp_{_alnum(rng, 36)}"
        sk = f"sk-proj-{_alnum(rng, 48)}"
        wh = f"whsec_{_alnum(rng, 32)}"
        hx = _alnum(rng, 32, "hex")
        uri = f"postgresql://svc_{rng.randint(1,9)}:{_alnum(rng, 12)}!@pg-prod-{rng.randint(1,4)}.internal:5432/app"
        xoxb = f"xoxb-{rng.randint(10**11, 9*10**11)}-{rng.randint(10**12, 9*10**12)}-{_alnum(rng, 24)}"
        mode = i % 15

        if mode == 0:  # Python dict with trailing `!",` (classic BPE fusion!)
            parts = [
                ('CONFIG = {\n    "db_pass": "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                ('",\n    "token": "', None), (ghp, "DEV_CICD_TOKEN"),
                ('",\n    "webhook": "', None), (wh, "SIGNING_APP_SECRET"),
                ('",\n    "retries": 3,\n}\n', None),
            ]
        elif mode == 1:  # Python function kwargs with `!",` and `")`:
            parts = [
                ('def init_client():\n    return ServiceClient(user="worker", password="', None),
                (pw1, "GENERIC_PASSWORD_SECRET"),
                ('", api_key="', None), (sk, "AI_API_KEY"), ('", timeout=10)\n', None),
            ]
        elif mode == 2:  # Python triple-quoted OpenSSH / RSA PEM (`"""..."""`)
            raw_b64 = base64.b64encode(openssh_hdr + bytes(rng.getrandbits(8) for _ in range(rng.randint(72, 160)))).decode()
            body = "\n".join(raw_b64[k : k + 64] for k in range(0, len(raw_b64), 64))
            ptype = rng.choice(["OPENSSH PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY"])
            pem = f"-----BEGIN {ptype}-----\n{body}\n-----END {ptype}-----"
            q = rng.choice(['"""', "'''"])
            parts = [(f"DEPLOY_KEY = {q}", None), (pem, "PRIVATE_KEY_MATERIAL"), (f"{q}\n", None)]
        elif mode == 3:  # Compact JSON with zero spaces (`":"`, `","`, `"}`)
            parts = [
                ('{"token":"', None), (ghp, "DEV_CICD_TOKEN"),
                ('","password":"', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                ('","secret":"', None), (hx, "SIGNING_APP_SECRET"), ('","ok":true}', None),
            ]
        elif mode == 4:  # YAML compose / flow mapping with inline `# comment`
            if i % 2 == 0:
                parts = [
                    ('services:\n  api:\n    environment:\n      DB_PASS: "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                    ('"  # prod secret\n      REDIS_URL: "', None), (uri, "DB_CONNECTION_URI"), ('"\n', None),
                ]
            else:
                parts = [
                    ('auth: {user: "svc", password: "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                    ('", token: "', None), (ghp, "DEV_CICD_TOKEN"), ('"}\n', None),
                ]
        elif mode == 5:  # Multi-section TOML (2-3 secrets across different tables!)
            parts = [
                ('[database]\nurl = "', None), (uri, "DB_CONNECTION_URI"),
                ('"\n\n[auth]\nsecret = "', None), (hx, "SIGNING_APP_SECRET"),
                ('"\npassword = "', None), (pw1, "GENERIC_PASSWORD_SECRET"), ('"\n', None),
            ]
        elif mode == 6:  # TOML inline table with `!",`
            parts = [
                ('smtp = { host = "mail.internal", password = "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                ('", token = "', None), (wh, "SIGNING_APP_SECRET"), ('", tls = true }\n', None),
            ]
        elif mode == 7:  # XML tags (`<password>...!</password>`) and attributes (`secret="..."`)
            parts = [
                ('<config><db user="svc"><password>', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                ('</password></db><hook secret="', None), (wh, "SIGNING_APP_SECRET"),
                ('"/><dsn>', None), (uri, "DB_CONNECTION_URI"), ("</dsn></config>", None),
            ]
        elif mode == 8:  # JS/TS object & const statements with `!" }`, `";`, and `",`
            if i % 2 == 0:
                parts = [
                    ('const cfg = { apiKey: "', None), (sk, "AI_API_KEY"),
                    ('", dbPass: "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                    ('" };', None),
                ]
            else:
                parts = [
                    ('export const secrets = { dbPass: "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                    ('" };\nconst slack = "', None), (xoxb, "PAYMENT_SAAS_KEY"), ('";', None),
                ]
        elif mode == 9:  # SQL INSERT with single quotes `', '` and `');`
            parts = [
                ("INSERT INTO svc_creds (name, password, token) VALUES ('worker', '", None),
                (pw1, "GENERIC_PASSWORD_SECRET"), ("', '", None), (ghp, "DEV_CICD_TOKEN"), ("');", None),
            ]
        elif mode == 10:  # Terraform HCL / Go / Rust assignments with `!"\n` boundary!
            sub = i % 3
            if sub == 0:
                parts = [
                    ('resource "aws_db_instance" "prod" {\n  password = "', None),
                    (pw1, "GENERIC_PASSWORD_SECRET"), ('"\n  username = "admin"\n}', None),
                ]
            elif sub == 1:
                parts = [
                    ('token := "', None), (ghp, "DEV_CICD_TOKEN"),
                    ('"\npass := "', None), (pw1, "GENERIC_PASSWORD_SECRET"), ('"\n', None),
                ]
            else:
                parts = [
                    ('let secret = "', None), (hx, "SIGNING_APP_SECRET"),
                    ('";\nlet pass = "', None), (pw1, "GENERIC_PASSWORD_SECRET"), ('";', None),
                ]
        elif mode == 11:  # Bare short variable assignments (`token: "ghp_..."`, `token = "ghp_..."`)
            var = rng.choice(["token", "api_key", "secret", "password", "auth_token", "client_secret"])
            val, lbl = rng.choice([
                (ghp, "DEV_CICD_TOKEN"),
                (ghp, "DEV_CICD_TOKEN"),
                (sk, "AI_API_KEY"),
                (wh, "SIGNING_APP_SECRET"),
                (pw1, "GENERIC_PASSWORD_SECRET"),
                (xoxb, "PAYMENT_SAAS_KEY"),
                (f"AGE-SECRET-KEY-1{_alnum(rng, 58, 'upper')}", "PRIVATE_KEY_MATERIAL"),
                (f"AIK_CI_{_alnum(rng, 28)}", "DEV_CICD_TOKEN"),
                (f"LTAI{_alnum(rng, 20)}", "CLOUD_KEY"),
                (f"sk-ant-admin01-{_alnum(rng, 18)}-{_alnum(rng, 24)}-{_alnum(rng, 16)}", "AI_API_KEY"),
            ])
            q = rng.choice(['"', '"', "'", ""])
            sep = rng.choice([": ", " = ", "="])
            parts = [(f"{var}{sep}{q}", None), (val, lbl), (q, None)]
        elif mode == 12:  # Long unbroken single-span high-entropy secrets (fixes 5-fragment splitting!)
            long_tok = _alnum(rng, rng.randint(48, 84))
            var = rng.choice(["CLIENT_SECRET", "MASTER_KEY", "ENCRYPTION_KEY", "SIGNING_KEY", "AUTH_SECRET"])
            parts = [(f'{var}="', None), (long_tok, "SIGNING_APP_SECRET"), ('"', None)]
        elif mode == 13:  # Unicode / CJK / Emoji JSON & Python code (tests exact UTF-8 byte offsets!)
            parts = [
                ('🔐 本番環境 🚀 config = {"password": "', None), (pw1, "GENERIC_PASSWORD_SECRET"),
                ('", "token": "', None), (ghp, "DEV_CICD_TOKEN"),
                ('", "note": "日本語テスト ✅"}', None),
            ]
        else:  # INI / .env multi-secret with URL-encoded proxy & Slack token
            prx = f"http://svc_ci:{_alnum(rng, 5)}%21{_alnum(rng, 5)}%402026@proxy.corp.local:3128"
            parts = [
                ("[database]\npassword = ", None), (pw1, "GENERIC_PASSWORD_SECRET"),
                ("\n[proxy]\nhttps_proxy = ", None), (prx, "DB_CONNECTION_URI"),
                ("\n[slack]\nbot_token = ", None), (xoxb, "PAYMENT_SAAS_KEY"), ("\n", None),
            ]

        out.append(
            _build(
                nid(f"code_{mode}"),
                "en",
                f"g12_syntax_{mode}",
                parts,
                is_critical=(mode in (2, 5, 14)),
                source="gen12_syntax_code",
            )
        )

    # ------------------------------------------------------------------
    # BLOCK B: Hard-Negative Real-World Developer & Banking-Format FP Killers (1,400 docs)
    # ------------------------------------------------------------------
    for i in range(1400):
        mode = i % 12
        if mode == 0:  # npm package-lock.json sha512 integrity
            b64_512 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(64))).decode()
            pkg = rng.choice(["lodash", "express", "react", "typescript", "vite", "zod"])
            txt = f'{{\n  "name": "{pkg}",\n  "version": "4.17.{rng.randint(1,40)}",\n  "integrity": "sha512-{b64_512}"\n}}'
        elif mode == 1:  # Cargo.lock checksum + go.sum h1
            sha256 = _alnum(rng, 64, "hex")
            b64_32 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(32))).decode()
            txt = f'[[package]]\nname = "tokio"\nversion = "1.{rng.randint(10,45)}.0"\nchecksum = "{sha256}"\n# go.sum: golang.org/x/sys v0.28.0 h1:{b64_32}'
        elif mode == 2:  # DNA/protein sequences + ALL-CAPS English phrases + long camelCase identifiers
            dna = "".join(rng.choice("ACGT-") for _ in range(rng.randint(55, 95)))
            phrase = rng.choice([
                "TODAYINASIAASACKOFRICEFELLOVER",
                "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG",
                "MAXIMUMNUMBEROFCONCURRENTCONNECTIONS",
                "INVALIDCONFIGURATIONPARAMETERPROVIDED",
                "UNEXPECTEDENDOFINPUTWHILEPARSINGJSON",
            ])
            txt = f'const GENOME = "{dna}";\nconst MESSAGE = "{phrase}";\nconst partOfAlongUnrelatedBlob = "someUnrelatedCamelCaseValue{_alnum(rng, 10)}";'
        elif mode == 3:  # Docker @sha256 digests, Git commit SHAs, OTel trace IDs, UUIDs
            sha256 = _alnum(rng, 64, "hex")
            gitsha = _alnum(rng, 40, "hex")
            trace = _alnum(rng, 32, "hex")
            txt = f'FROM node:22-alpine@sha256:{sha256}\nCOMMIT_SHA={gitsha} && git show {gitsha}\ntrace_id={trace}'
        elif mode == 4:  # Base64 app state / pagination cursors / SVG data URIs
            cursor = base64.b64encode(f'{{"page":{i+1},"sort":"desc","theme":"dark"}}'.encode()).decode()
            svg = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M12 2L2 22h20z"/></svg>').decode()
            txt = f'NEXT_CURSOR={cursor}\nLOGO="data:image/svg+xml;base64,{svg}"'
        elif mode == 5:  # Password verifier hashes (bcrypt, argon2id, pbkdf2, scrypt, SSHA)
            v = i % 4
            if v == 0:
                txt = f'"password_hash": "$2b$12${_alnum(rng, 22)}{_alnum(rng, 31)}"'
            elif v == 1:
                txt = f'"password": "$argon2id$v=19$m=65536,t=3,p=4${_alnum(rng, 22)}${_alnum(rng, 43)}"'
            elif v == 2:
                txt = f'"password": "pbkdf2_sha256$600000${_alnum(rng, 16)}${base64.b64encode(bytes(rng.getrandbits(8) for _ in range(32))).decode()}"'
            else:
                txt = f'userPassword: "{{SSHA}}{base64.b64encode(bytes(rng.getrandbits(8) for _ in range(24))).decode()}"'
        elif mode == 6:  # Code env-var & Jinja/Terraform templates
            v = i % 4
            if v == 0:
                txt = 'const apiKey = process.env.OPENAI_API_KEY;\nconst dbUrl = process.env["DATABASE_URL"];'
            elif v == 1:
                txt = 'db_pass = os.environ["DB_PASSWORD"]\ntoken = os.getenv("GITHUB_TOKEN")'
            elif v == 2:
                txt = 'DATABASE_URL=postgres://alice:${DB_PASSWORD}@db.internal:5432/app\nHTTPS_PROXY=http://svc:${PROXY_PASS}@proxy.internal:3128'
            else:
                txt = 'password: "{{ vault_db_password }}"\napi_token: "{{ secrets.API_TOKEN }}"'
        elif mode == 7:  # Public keys, X.509 certs, SSH pubkeys, redacted PEM stubs
            pub = base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519" + bytes(rng.getrandbits(8) for _ in range(36))).decode()
            cert = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(96))).decode()
            txt = rng.choice([
                f"ssh-ed25519 {pub} deploy@ci.example.org",
                f"-----BEGIN PUBLIC KEY-----\n{cert[:64]}\n{cert[64:]}\n-----END PUBLIC KEY-----",
                f"-----BEGIN CERTIFICATE-----\n{cert[:64]}\n{cert[64:]}\n-----END CERTIFICATE-----",
                "# Redacted example\n-----BEGIN OPENSSH PRIVATE KEY-----\n<PASTE_KEY_HERE>\n-----END OPENSSH PRIVATE KEY-----",
            ])
        elif mode == 8:  # Publishable keys, SRI hashes, Stripe 4242 test cards, EXAMPLE tokens
            sri = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(48))).decode()
            txt = rng.choice([
                f'const stripe = loadStripe("pk_live_51Nx92kL8mQpR3vT7wY2zA4cB6eF8hJ0kL2mN4pQ{rng.randint(10,99)}");',
                f'<script src="https://cdn.example.com/bundle.js" integrity="sha384-{sri}"></script>',
                "Test card 4242-4242-4242-4242 and spaced 4 2 4 2 - 4 2 4 2 - 4 2 4 2 - 4 2 4 2 are safe.",
                "ABSKQmVkcm9ja0FQSUtleS1EXAMPLE\nAPI_KEY=sk-proj-EXAMPLE_FAKE_KEY_DO_NOT_USE",
            ])
        elif mode == 9:  # RFC 2606 reserved example domains in URIs (`example.com`, `example.net`, `example.org`, `.example`)
            host = rng.choice(["db.example.net", "db.example.org", "cache.example", "proxy.example.com", "api.example.invalid"])
            pw_d = rng.choice(["hunter2", "s3cr3t", "password123", "demo", "changeme"])
            sch = rng.choice(["postgres", "redis", "mysql", "http"])
            txt = f"{sch}://alice:{pw_d}@{host}/app" if sch != "redis" else f"redis://:{pw_d}@{host}/0"
        elif mode == 10:  # Educational banking/PCI format guidelines with illustrative sequential/zero numbers!
            txt = rng.choice([
                f"Member FAQ #{i}: Standard US bank routing numbers are 9 digits (such as 123456789 or 111000025) and checking accounts look like 000123456789.",
                f"Direct Deposit Guide ({i}): Remind staff that sample card formats appear as 1234-5678-9012-3456 or 0000-0000-0000-0000 and must never hold real data.",
                f"Onboarding Checklist {i}: Account numbers typically contain 8 to 12 digits, e.g. 000012345678, paired with a sample routing code like 123456789.",
                f"Payroll Setup Note {i}: Illustrative SSN format is 000-00-0000 or 123-45-6789; illustrative card number is 1234567890123456.",
            ])
        else:  # Clean enterprise PII / support / scheduling / OAuth callback / badge URLs
            names = ["Elena Vance", "Marcus Chen", "Sofia Lindqvist", "Liam Patel", "Clara Novak"]
            txt = rng.choice([
                (
                    f"Support Ticket #{rng.randint(10000,99999)}: Customer {rng.choice(names)} requested an appointment update "
                    f"for 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T{rng.randint(8,17):02d}:00:00Z at "
                    f"{rng.randint(100,999)} Maple Street, Suite {rng.randint(100,800)}. "
                    f"Confirmation #{rng.randint(10000000,99999999)}, IP 198.51.100.{rng.randint(1,250)}, fee ${rng.randint(40,950)}.00."
                ),
                f'[![codecov](https://codecov.io/gh/org/repo/branch/main/graph/badge.svg?token={_alnum(rng, 10)})]',
                f'keyid:{":".join(_alnum(rng, 2, "hex").upper() for _ in range(20))}',
            ])
        out.append(_build(nid(f"neg_{mode}"), "en", f"g12_hardneg_{mode}", [(txt, None)], is_placeholder=True, source="gen12_hardneg"))

    return out


def build_gen12_corpus(root: Path, seed: int = 20261212) -> list[TrainExample]:
    rng = random.Random(seed)
    eval_hashes = _load_extended_eval_hashes(root)
    print(f"[Gen 12 Leakage Shield] Loaded {len(eval_hashes)} locked eval hashes across ALL 15 eval suites + CredDetX test + raw dumps.", flush=True)

    g11_raw = load_train_dataset(root / "data" / "gen11_pure_train.jsonl")
    base_corpus = [ex for ex in g11_raw if _dh(ex.text) not in eval_hashes]
    seen_hashes = {_dh(ex.text) for ex in base_corpus}

    ext_examples = _harvest_external_datasets(root, eval_hashes, seen_hashes, rng)
    syn_raw = _build_gen12_syntax_and_hardneg_curriculum(rng)
    syn_clean = [ex for ex in syn_raw if _dh(ex.text) not in eval_hashes and _dh(ex.text) not in seen_hashes]

    new_candidates = ext_examples + syn_clean
    print(f"[Gen 12 Live RSI Mining] Scoring Gen 11 INT8 ONNX on {len(new_candidates)} external + syntax/hard-neg docs...", flush=True)
    t0 = time.perf_counter()
    guard_g11 = OnnxCRFEngine(model_dir=root / "checkpoints" / "gen_11_onnx", onnx_file="model_int8.onnx")
    pol = PolicyConfig()

    counts = Counter()
    mined_new: list[TrainExample] = []
    for ex in new_candidates:
        dec = guard_g11.scan(ex.text, pol)
        pred_has = dec.action != "allow"
        gold_has = ex.rubric[0] == 1
        # Check exact boundary mismatch too (catches BPE delimiter eating like `!",`!)
        exact_ok = True
        if gold_has:
            gold_set = {(s.start, s.end) for s in ex.spans}
            pred_set = {(s.start, s.end) for s in dec.spans}
            exact_ok = gold_set.issubset(pred_set)
        if gold_has and not pred_has:
            counts["NEW_FN"] += 1
            mined_new.extend([ex] * 2)
        elif (not gold_has) and pred_has:
            counts["NEW_FP"] += 1
            mined_new.extend([ex] * 2)
        elif gold_has and not exact_ok:
            counts["NEW_BOUNDARY_MISS"] += 1
            mined_new.extend([ex] * 2)
        else:
            counts["NEW_OK"] += 1
            mined_new.append(ex)
    del guard_g11
    print(f"  Gen 11 RSI mining done in {time.perf_counter()-t0:.1f}s -> {dict(counts)} (kept {len(mined_new)})", flush=True)

    full = base_corpus + mined_new
    leaks = sum(1 for ex in full if _dh(ex.text) in eval_hashes)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} rows overlapped locked eval suites!"

    out_path = root / "data" / "gen12_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(f"[Gen 12 Corpus] g11_replay={len(base_corpus)} + g12_new={len(mined_new)} => TOTAL={len(full)} | eval_overlap=0", flush=True)
    return full


def _build_token_char_targets(
    text: str,
    offsets: list[tuple[int, int]],
    spans: tuple[TrainSpan, ...],
    max_chars: int = 16,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute exact per-byte ground-truth binary targets & valid-byte masks matching `build_token_char_ids`."""
    n_txt = len(text)
    char_to_byte = [0] * (n_txt + 1)
    b_pos = 0
    for ci, ch in enumerate(text):
        b_pos += len(ch.encode("utf-8", errors="replace"))
        char_to_byte[ci + 1] = b_pos

    span_bytes = [
        (char_to_byte[sp.start], char_to_byte[sp.end])
        for sp in spans
        if 0 <= sp.start < sp.end <= n_txt
    ]

    half = max_chars // 2
    tail_n = max_chars - half
    targets: list[list[float]] = []
    masks: list[list[float]] = []

    for s, e in offsets:
        t_row = [0.0] * max_chars
        m_row = [0.0] * max_chars
        if e > s and 0 <= s < n_txt:
            ee = min(e, n_txt)
            tb_s = char_to_byte[s]
            tb_e = char_to_byte[ee]
            nb = tb_e - tb_s
            if nb <= max_chars:
                for j in range(nb):
                    doc_b = tb_s + j
                    m_row[j] = 1.0
                    if span_bytes and any(sb <= doc_b < se for sb, se in span_bytes):
                        t_row[j] = 1.0
            else:
                for j in range(half):
                    doc_b = tb_s + j
                    m_row[j] = 1.0
                    if span_bytes and any(sb <= doc_b < se for sb, se in span_bytes):
                        t_row[j] = 1.0
                tail_start = tb_e - tail_n
                for j in range(tail_n):
                    doc_b = tail_start + j
                    m_row[half + j] = 1.0
                    if span_bytes and any(sb <= doc_b < se for sb, se in span_bytes):
                        t_row[half + j] = 1.0
        targets.append(t_row)
        masks.append(m_row)
    return targets, masks


class _Gen12CharBoundaryDataset(Dataset):
    def __init__(self, examples: list[TrainExample], tokenizer: Any, max_length: int = 768, max_chars: int = 16) -> None:
        self.items: list[dict[str, Any]] = []
        for ex in examples:
            enc = tokenizer(
                ex.text,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
                add_special_tokens=True,
            )
            offsets = enc["offset_mapping"]
            bio = [-100] * len(offsets)
            for idx_t, (s, e) in enumerate(offsets):
                if s == e:
                    continue
                bio[idx_t] = BIO_LABEL2ID["O"]
                for sp in ex.spans:
                    if e > sp.start and s < sp.end:
                        is_begin = s <= sp.start or (
                            idx_t > 0
                            and bio[idx_t - 1]
                            not in (BIO_LABEL2ID[f"B-{sp.label}"], BIO_LABEL2ID[f"I-{sp.label}"])
                        )
                        bio[idx_t] = BIO_LABEL2ID[f"B-{sp.label}" if is_begin else f"I-{sp.label}"]
                        break
            c_ids = build_token_char_ids(ex.text, offsets, max_chars=max_chars)
            c_tgt, c_msk = _build_token_char_targets(ex.text, offsets, ex.spans, max_chars=max_chars)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "bio_targets": bio,
                    "rubric_targets": list(ex.rubric),
                    "char_ids": c_ids,
                    "char_targets": c_tgt,
                    "char_masks": c_msk,
                    "is_new": ex.source.startswith("gen12_"),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def _make_gen12_collate(pad_id: int, max_chars: int = 16):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        b_size = len(batch)
        ids = torch.full((b_size, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((b_size, max_len), dtype=torch.long)
        bio = torch.full((b_size, max_len), -100, dtype=torch.long)
        rub = torch.zeros((b_size, 4), dtype=torch.float32)
        cids = torch.full((b_size, max_len, max_chars), 256, dtype=torch.long)
        ctgt = torch.zeros((b_size, max_len, max_chars), dtype=torch.float32)
        cmsk = torch.zeros((b_size, max_len, max_chars), dtype=torch.float32)
        is_new = torch.zeros((b_size,), dtype=torch.bool)
        for i, item in enumerate(batch):
            ln = len(item["input_ids"])
            ids[i, :ln] = torch.tensor(item["input_ids"], dtype=torch.long)
            mask[i, :ln] = torch.tensor(item["attention_mask"], dtype=torch.long)
            bio[i, :ln] = torch.tensor(item["bio_targets"], dtype=torch.long)
            rub[i] = torch.tensor(item["rubric_targets"], dtype=torch.float32)
            cids[i, :ln] = torch.tensor(item["char_ids"], dtype=torch.long)
            ctgt[i, :ln] = torch.tensor(item["char_targets"], dtype=torch.float32)
            cmsk[i, :ln] = torch.tensor(item["char_masks"], dtype=torch.float32)
            is_new[i] = bool(item["is_new"])
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "bio_targets": bio,
            "rubric_targets": rub,
            "char_ids": cids,
            "char_targets": ctgt,
            "char_masks": cmsk,
            "is_new": is_new,
        }

    return collate


def _compute_char_boundary_loss(
    char_logits: torch.Tensor,
    char_targets: torch.Tensor,
    char_masks: torch.Tensor,
    bio_targets: torch.Tensor,
) -> torch.Tensor:
    """Boundary-focused per-byte BCE loss: obsesses over fused BPE tokens (`!",`, `";`) and span-adjacent tokens (triple quotes)."""
    bce = F.binary_cross_entropy_with_logits(char_logits.float(), char_targets.float(), reduction="none")  # (B, L, C)

    valid_cnt = char_masks.sum(dim=-1)  # (B, L)
    pos_cnt = (char_targets * char_masks).sum(dim=-1)  # (B, L)
    # Mixed/fused BPE boundary token (some bytes inside secret, some outside): 8x weight!
    is_mixed = (pos_cnt > 0.5) & (pos_cnt < (valid_cnt - 0.5))

    # Secret token (`BIO > 0`) vs adjacent delimiter token (`BIO == 0` right next to `BIO > 0`)
    is_sec = bio_targets > 0
    left_sec = F.pad(is_sec[:, :-1], (1, 0), value=False)
    right_sec = F.pad(is_sec[:, 1:], (0, 1), value=False)
    is_adj_delim = (bio_targets == 0) & (left_sec | right_sec)

    tok_w = torch.full_like(valid_cnt, 0.5)
    tok_w = torch.where(is_sec, torch.full_like(tok_w, 2.0), tok_w)
    tok_w = torch.where(is_adj_delim, torch.full_like(tok_w, 4.0), tok_w)
    tok_w = torch.where(is_mixed, torch.full_like(tok_w, 8.0), tok_w)

    weights = char_masks * tok_w.unsqueeze(-1)
    denom = weights.sum().clamp(min=1.0)
    return (bce * weights).sum() / denom


def train_gen12_lwf_qat(root: Path, epochs: int = 2) -> None:
    examples = load_train_dataset(root / "data" / "gen12_pure_train.jsonl")
    idxs = list(range(len(examples)))
    random.Random(1212).shuffle(idxs)
    val_n = max(800, int(0.05 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    g12_ckpt = root / "checkpoints" / "gen_12_single_tier_crf"
    base_ckpt = g12_ckpt if g12_ckpt.exists() else (root / "checkpoints" / "gen_11_single_tier_crf")
    cfg_file = base_ckpt / "lacuna_config.json"
    meta = json.loads(cfg_file.read_text(encoding="utf-8"))

    # Initialize Gen 12 with `use_char_boundary=True` and warm-start weights!
    model = PureNeuralMMBertCRF(
        model_id=meta["model_id"],
        num_bio_labels=meta["num_bio_labels"],
        num_rubric_labels=meta["num_rubric_labels"],
        from_config_only=True,
        use_char_cnn=True,
        max_token_chars=int(meta.get("max_token_chars", 16)),
        use_char_boundary=True,
    )
    state = torch.load(base_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Gen 12 Init] Loaded {base_ckpt.name} | newly initialized head params={len(missing)} | unexpected={len(unexpected)}", flush=True)
    model.rubric_temperature.fill_(1.0)
    model.to(device)

    # Frozen Gen 11 QAT INT8 ONNX teacher for LwF replay anchoring!
    g11_dir = root / "checkpoints" / "gen_11_onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    teacher_sess = ort.InferenceSession(
        str(g11_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    g11_crf = np.load(g11_dir / "crf_params.npz")
    g11_trans = torch.tensor(g11_crf["transitions"], dtype=torch.float32, device=device)
    g11_start = torch.tensor(g11_crf["start_transitions"], dtype=torch.float32, device=device)
    g11_end = torch.tensor(g11_crf["end_transitions"], dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _Gen12CharBoundaryDataset([examples[i] for i in tr_idx], tok, max_length=768)
    va_ds = _Gen12CharBoundaryDataset([examples[i] for i in val_idx], tok, max_length=768)
    collate = _make_gen12_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1213)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1214)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    # ------------------------------------------------------------------
    # STAGE A: Fast 600-batch warmup ONLY if CharBoundaryHead was newly initialized!
    # ------------------------------------------------------------------
    if missing:
        print(f"[Gen 12 Stage A] Warming up CharBoundaryHead (frozen encoder, 600 batches; prep {time.perf_counter()-t0:.1f}s)...", flush=True)
        for name, p in model.named_parameters():
            p.requires_grad = ("char_ctx_proj" in name or "char_boundary_head" in name)
        opt_head = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.0e-3, weight_decay=0.01)
        model.train()
        w_loss = 0.0
        t_warm = time.perf_counter()
        for step, batch in enumerate(tr_loader, start=1):
            if step > 600:
                break
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            c_ids = batch["char_ids"].to(device)
            c_tgt = batch["char_targets"].to(device)
            c_msk = batch["char_masks"].to(device)
            bio_y = batch["bio_targets"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, _, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
            assert c_logits is not None
            loss_c = _compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)
            opt_head.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_head.step()
            w_loss += float(loss_c.item())
            if step % 200 == 0:
                print(f"    [Stage A] step={step}/600 char_bce={w_loss/step:.4f} elapsed={time.perf_counter()-t_warm:.1f}s", flush=True)
    else:
        print(f"[Gen 12 Stage A] Skipped warmup (CharBoundaryHead already trained; prep {time.perf_counter()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # STAGE B: Joint 2-Epoch LwF-QAT across ALL parameters (FakeInt8Linear on encoder!)
    # ------------------------------------------------------------------
    for p in model.parameters():
        p.requires_grad = True
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True)
    print(
        f"[Gen 12 Stage B LwF-QAT] Unfroze all params | wrapped={n_wrapped} Linear layers | "
        f"train={len(tr_idx)} val={len(val_idx)} batches={len(tr_loader)} epochs={epochs}",
        flush=True,
    )

    head_params = [p for n, p in model.named_parameters() if ("char_ctx_proj" in n or "char_boundary_head" in n)]
    base_params = [p for n, p in model.named_parameters() if not ("char_ctx_proj" in n or "char_boundary_head" in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 2.0e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 3.0e-4, "weight_decay": 0.01},
        ]
    )
    grad_accum = 2
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    def _run_teacher_on_replay(batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        replay_np = (~batch["is_new"]).numpy()
        if not replay_np.any():
            return None
        ids_np = batch["input_ids"].numpy()[replay_np].astype(np.int64)
        mask_np = batch["attention_mask"].numpy()[replay_np].astype(np.int64)
        cids_np = batch["char_ids"].numpy()[replay_np].astype(np.int64)
        outs = teacher_sess.run(
            None,
            {"input_ids": ids_np, "attention_mask": mask_np, "char_ids": cids_np},
        )
        return outs[0].astype(np.float32), outs[1].astype(np.float32)

    kd_temp = 2.0
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        for ep in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            run_base = 0.0
            run_char = 0.0
            run_kl = 0.0

            batch_iter = iter(tr_loader)
            try:
                curr_batch = next(batch_iter)
                curr_fut = pool.submit(_run_teacher_on_replay, curr_batch)
            except StopIteration:
                curr_batch = None
                curr_fut = None

            step = 0
            while curr_batch is not None:
                step += 1
                try:
                    next_batch = next(batch_iter)
                    next_fut = pool.submit(_run_teacher_on_replay, next_batch)
                except StopIteration:
                    next_batch = None
                    next_fut = None

                teacher_out = curr_fut.result() if curr_fut is not None else None

                ids = curr_batch["input_ids"].to(device)
                mask = curr_batch["attention_mask"].to(device)
                bio_y = curr_batch["bio_targets"].to(device)
                rub_y = curr_batch["rubric_targets"].to(device)
                c_ids = curr_batch["char_ids"].to(device)
                c_tgt = curr_batch["char_targets"].to(device)
                c_msk = curr_batch["char_masks"].to(device)
                is_new = curr_batch["is_new"].to(device)
                replay_mask = ~is_new

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    em, r_l, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
                assert c_logits is not None

                base_loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=None)
                char_loss = _compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)

                # LwF Self-Distillation Anchor strictly on replay rows (~is_new)!
                kl_total = em.sum() * 0.0
                if teacher_out is not None and replay_mask.any():
                    t_em_np, t_rl_np = teacher_out
                    t_em = torch.from_numpy(t_em_np).to(device)
                    t_rl = torch.from_numpy(t_rl_np).to(device)

                    r_valid = bio_y[replay_mask] != -100
                    if r_valid.any():
                        s_tok = em[replay_mask].float()[r_valid]
                        t_tok = t_em[r_valid]
                        tok_kd = F.kl_div(
                            F.log_softmax(s_tok / kd_temp, dim=-1),
                            F.softmax(t_tok / kd_temp, dim=-1),
                            reduction="batchmean",
                        ) * (kd_temp ** 2)
                    else:
                        tok_kd = em.sum() * 0.0

                    s_rub = r_l[replay_mask].float()
                    tp = torch.sigmoid(t_rl / kd_temp)
                    rub_kd = -(
                        tp * F.logsigmoid(s_rub / kd_temp)
                        + (1.0 - tp) * F.logsigmoid(-s_rub / kd_temp)
                    ).mean() * (kd_temp ** 2)

                    crf_anchor = (
                        F.mse_loss(model.crf.transitions.float(), g11_trans)
                        + F.mse_loss(model.crf.start_transitions.float(), g11_start)
                        + F.mse_loss(model.crf.end_transitions.float(), g11_end)
                    )
                    kl_total = 0.65 * tok_kd + 0.75 * rub_kd + 0.05 * crf_anchor

                loss = base_loss + 1.0 * char_loss + kl_total
                (loss / grad_accum).backward()
                run_base += float(base_loss.item())
                run_char += float(char_loss.item())
                run_kl += float(kl_total.item())

                if step % grad_accum == 0 or next_batch is None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 500 == 0:
                    print(
                        f"    [Gen 12 LwF-QAT] ep={ep} step={step}/{len(tr_loader)} "
                        f"base={run_base/step:.4f} char={run_char/step:.4f} kl={run_kl/step:.4f} "
                        f"elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

                curr_batch, curr_fut = next_batch, next_fut

            # Validation (including exact mixed-token byte accuracy!)
            model.eval()
            v_loss = 0.0
            v_char = 0.0
            mixed_ok = 0
            mixed_tot = 0
            with torch.inference_mode():
                for batch in va_loader:
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    bio_y = batch["bio_targets"].to(device)
                    rub_y = batch["rubric_targets"].to(device)
                    c_ids = batch["char_ids"].to(device)
                    c_tgt = batch["char_targets"].to(device)
                    c_msk = batch["char_masks"].to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                        em, r_l, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
                    assert c_logits is not None
                    vl, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask)
                    vc = _compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)
                    v_loss += float(vl.item())
                    v_char += float(vc.item())

                    valid_cnt = c_msk.sum(dim=-1)
                    pos_cnt = (c_tgt * c_msk).sum(dim=-1)
                    is_mixed = (pos_cnt > 0.5) & (pos_cnt < (valid_cnt - 0.5))
                    if is_mixed.any():
                        m_preds = (c_logits[is_mixed] >= 0.0).float()
                        m_tgts = c_tgt[is_mixed]
                        m_msks = c_msk[is_mixed] > 0.5
                        mixed_ok += int(((m_preds == m_tgts) & m_msks).sum().item())
                        mixed_tot += int(m_msks.sum().item())

            mix_acc = (mixed_ok / max(1, mixed_tot)) * 100.0
            print(
                f"  [Gen 12 LwF-QAT] Epoch {ep}/{epochs} | val_loss={v_loss/max(1, len(va_loader)):.4f} | "
                f"val_char_bce={v_char/max(1, len(va_loader)):.4f} | fused_byte_acc={mix_acc:.2f}% ({mixed_ok}/{mixed_tot}) | "
                f"elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    # Calibrate rubric temperature UNDER fake-INT8 quantization!
    model.eval()
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl, _ = model.forward_with_char_boundaries(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    char_ids=batch["char_ids"].to(device),
                )
            all_l.append(rl.float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    best_t = _calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    model.rubric_temperature.fill_(best_t)

    disable_qat_fake_int8(model)
    out_dir = root / "checkpoints" / "gen_12_single_tier_crf"
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 12,
            "variant": "gen12_char_boundary_lwf_qat",
            "lwf_teacher": "gen_11_onnx/model_int8.onnx",
            "calibrated_temperature": best_t,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(
        f"  [Gen 12 Calibrated] T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s "
        "-> exporting checkpoints/gen_12_onnx...",
        flush=True,
    )
    export_gen9_onnx_bundle(
        ckpt_dir=out_dir,
        out_dir=root / "checkpoints" / "gen_12_onnx",
        save_bf16_safetensors=True,
        generation=12,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 12 Byte-Boundary + Multi-Source LwF-QAT")
    parser.add_argument("--phase", required=True, choices=["data", "train", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.phase in ("data", "all"):
        build_gen12_corpus(root)
    if args.phase in ("train", "all"):
        train_gen12_lwf_qat(root, epochs=args.epochs)


if __name__ == "__main__":
    main()

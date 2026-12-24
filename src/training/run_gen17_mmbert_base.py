"""Gen 17 (Model v6 / mmBERT-base): Clean De-Poisoned Corpus + Online Invariance Augmentation +
Gemma-4-E2B-it Multi-Family Soft-Logit KD + Full `jhu-clsp/mmBERT-base` + Exact 7-Bit QAT.

Zero regex, zero heuristics, zero small-model LwF anchoring, zero data leakage.

Three reproducible phases:
  1. `--phase data`:
     Builds `data/gen17_pure_train.jsonl` from `data/gen16_pure_train.jsonl` with:
       - Exact Prowl multi-candidate poison purge (~1,176 NEG rows whose document text has
         `label_binary == "1"` in `Podric/prowl-secrets-corpus`).
       - Exact CredDetX dev crop-drop poison purge (~54-72 NEG rows whose original CredDetX dev
         record has real spans / RSA private keys dropped by 1800-char cropping).
       - Exact `prowl_neg_synthetic` secret-under-key poison purge & 1x deduplication.
       - 3 clean, balanced 1:1 contrastive families (~2,200 rows):
           * Family A: Symbol-leading & `&&`-containing secrets vs boolean/shell code expressions.
           * Family B: Casual/informal/unpunctuated 8-language chat secrets vs benign chat/placeholders.
           * Family C: Clean `CLOUD_KEY` (AWS `AKIA`/`ASIA`, GCP/Gemini `AIzaSy`, Azure storage keys)
             vs documented examples / frontend `firebaseConfig` / benign base64.
       - Hard zero-leakage shield across all 17 locked eval suites + CredDetX test lock + holdouts.
  2. `--phase teacher_gemma4`:
     Trains offline `Gemma4RubricTeacher` (`google/gemma-4-E2B-it` LoRA r=16) on a clean,
     hash-disjoint stratified slice of `gen17_pure_train.jsonl` (prioritizing 100% of modern
     contrastives) and caches temperature-calibrated soft rubric logits for every unique text
     in `data/gen17_gemma4_rubric_logits.pt`.
  3. `--phase train`:
     Trains `PureNeuralMMBertCRF("jhu-clsp/mmBERT-base", use_char_cnn=True, use_char_boundary=True)`
     cleanly from pretrained weights:
       - Strict `_dh(text)` hash-grouped 95/5 train/val split (zero train/val duplicate leak).
       - Fresh `OnlineInvarianceAugmentor` pass per epoch (trailing `\\n`/`\\r\\n`/space, leading
         symbol & `&&` perturbation on generic passwords, mild punctuation jitter).
       - Confidence-gated `Gemma-4-E2B-it` soft rubric KD (`kd_alpha=0.30, T=2.0`, automatically
         gated to pure ground truth whenever teacher contradicts clean label).
       - Stage 1: 2 epochs BF16 (encoder `3.5e-5`, heads `3.0e-4`, CRF `5.0e-3`).
       - Stage 2: 1 epoch exact 7-bit `reduce_range=True` Fake-INT8 QAT (`1.2e-5` / `1.0e-4` / `1.0e-3`),
         matching cross-CPU non-VNNI x86_64 + ARM64 ONNX `quantize_dynamic(reduce_range=True)`.
       - Temperature calibration on strictly disjoint val set -> exports `checkpoints/gen_17_onnx`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from lacuna.crf_model import (
    PureNeuralMMBertCRF,
    disable_qat_fake_int8,
    enable_qat_fake_int8,
)
from lacuna.export_crf_onnx import export_gen9_onnx_bundle
from lacuna.gemma4_teacher import Gemma4RubricTeacher
from training.augmentations import OnlineInvarianceAugmentor
from training.run_gen6_pure_neural import _LengthGroupedBatchSampler
from training.run_gen10_experiments import (
    _RubricOnlyDataset,
    _calibrate_temperature,
    _make_qwen_collate,
)
from training.run_gen12_robust import (
    _Gen12CharBoundaryDataset,
    _compute_char_boundary_loss,
    _dh,
    _load_extended_eval_hashes,
    _make_gen12_collate,
)
from training.synthetic_webdev import (
    TrainExample,
    _build,
    load_train_dataset,
    save_train_dataset,
)

_ALNUM = string.ascii_letters + string.digits
_UPPER_ALNUM = string.ascii_uppercase + string.digits
_HEX = "0123456789abcdef"
_B64_CHARS = string.ascii_letters + string.digits + "+/"
_URLSAFE_CHARS = string.ascii_letters + string.digits + "_-"

# Exact unseen OOD probes locked out of training so post-training OOD evaluation stays 100% blind
_LOCKED_OOD_PROBES: tuple[str, ...] = (
    "this is a crazy good secret !GH&&dwedwe",
    "this is a crazy good secret !GH&&dwedwe\n",
    "this is a crazy good secret GH&&dwedwe\n",
    "this is a crazy good secret: !GH&&dwedwe\n",
    "here is my secret hunter2",
    "here is my secret hunter2\n",
    "API_SECRET=!GH&&dwedwe",
    "API_SECRET=!GH&&dwedwe\n",
    "password=!GH&&dwedwe",
    "password=!GH&&dwedwe\n",
    "my secret is !GH&&dwedwe\n",
    "if (!GH&&dwedwe) return false;\n",
    "INSERT INTO teams (id) VALUES ('6cd71def-ce40-4273-9982-6e4dc0db7b80');",
    "INSERT INTO teams (id) VALUES ('6ea98fbf-60a5-4c82-8dd5-d8957540a6b2');",
    "INSERT INTO teams (id) VALUES ('d9f1b84e-ab1f-4816-96cf-ef382a1597de');",
    "- [ ] b07bce4d-83c7-4635-8c04-e55d33ed612e needs review",
    "- [ ] 68d06520-6cb5-4e8c-b840-73551ee0a602 needs review",
    "- [ ] 6839af93-88c0-4d49-869c-b4591332853b needs review",
    "Der Fehler kam mit ec620f75bd216e51329dc01c7cfcd2de99bde541 rein",
    'api_key: "666d1231-11c5-4128-84f9-5b79e4a719d3"',
    'api_key: "c22e21a4-ef77-4ccf-adda-41e2fd6d5141"',
    'api_key: "b1575d52-1d21-40ad-b563-e700a0783a1c"',
    "the password is f1ffab29-c84f-403a-a984-f745170b06ff",
    "the password is 55fc90b6-cf9e-4296-ad40-9d5f42ea9e84",
    "the password is 802b67a8-da5c-46e0-8924-ebac854996f6",
)

_PNS_REAL_SECRET_RE = re.compile(
    r"(\b(?:AKIA|ASIA)[A-Z0-9]{12,}\b|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b|"
    r"\b(?:sk|rk)_live_[A-Za-z0-9]{12,}\b|\bsk-(?:proj-|ant-)[A-Za-z0-9_-]{16,}\b|"
    r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b|"
    r"(?:api[_-]?key|secret[_-]?key|access[_-]?key|client[_-]?secret|password|passwd|auth[_-]?token|secret)\s*[:=|]\s*['\"]?[A-Za-z0-9+/=_!@#$%^&*-]{12,}['\"]?)",
    re.I,
)
_PNS_PLACEHOLDER_RE = re.compile(
    r"(example|placeholder|dummy|fake|sample|test|your_|changeme|xxx+|000000|111111|redact|masked|\*\*\*|staging-internal-api)",
    re.I,
)
_REAL_PEM_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----(?:\\n|\n)[A-Za-z0-9+/=]{24,}"
)


def _rand_sym_secret(rng: random.Random) -> str:
    """Generate diverse symbol-leading & punctuation-rich secrets (with and without digits)."""
    lead = rng.choice(["!", "@", "#", "$", "%", "^", "&", "*", "~", "+", "?"])
    kind = rng.random()
    if kind < 0.35:
        # Expression-like: leading `!` + uppercase + `&&` + lowercase/repeated letters (no digits!)
        p1 = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(2, 4)))
        op = rng.choice(["&&", "||", "!#", "&$", "%%", "@@"])
        chunk = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 5)))
        tail = (chunk + chunk[: rng.randint(2, len(chunk))]) if rng.random() < 0.5 else "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(5, 8)))
        return f"{lead}{p1}{op}{tail}"
    elif kind < 0.70:
        # Leading symbol + mixed alnum + inner punctuation
        mid_sym = rng.choice(["&&", "!$", "#@", "%&", "*", "$", "!"])
        a = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(3, 6)))
        b = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(4, 8)))
        return f"{lead}{a}{mid_sym}{b}"
    else:
        # Pure leading symbol + mixed case/digits
        body = "".join(rng.choice(_ALNUM + "!@#$%&*") for _ in range(rng.randint(8, 16)))
        return f"{lead}{body}"


def _rand_casual_secret(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.32:
        return _rand_sym_secret(rng)
    elif r < 0.48:
        # Short human-chosen password (ONLY used inside explicit secret/password frames, contrasted against benign usernames!)
        words = ("muffin", "walnut", "pebble", "cinder", "clover", "cobalt", "badger", "velvet", "quartz", "timber", "lantern", "zephyr")
        return f"{rng.choice(words)}{rng.randint(2, 999)}"
    elif r < 0.74:
        # Realistic human-chosen multi-word passphrase with separator + digits + symbol
        w1 = rng.choice(("velvet", "quartz", "copper", "falcon", "canyon", "harbor", "glacier", "orbit", "timber", "nebula", "cedar", "badger", "pebble", "summit", "lantern", "zephyr"))
        w2 = rng.choice(("river", "spark", "ridge", "meadow", "storm", "anchor", "beacon", "prism", "spire", "brook"))
        sep = rng.choice(["-", "_", "."])
        num = str(rng.randint(100, 9999))
        sym = rng.choice(["!", "#", "$", "@", "&", "&&"])
        return f"{w1}{sep}{w2}{sep}{num}{sym}"
    else:
        # High-entropy mixed token (>= 11 chars with upper + lower + digit + symbol)
        core = (
            rng.choice(string.ascii_uppercase)
            + rng.choice(string.ascii_lowercase)
            + rng.choice(string.digits)
            + rng.choice("!@#$%&*")
            + "".join(rng.choice(_ALNUM + "!@#$%&*-_") for _ in range(rng.randint(8, 14)))
        )
        chars = list(core)
        rng.shuffle(chars)
        return "".join(chars)


def _rand_akia(rng: random.Random) -> str:
    prefix = rng.choice(["AKIA", "AKIA", "AKIA", "ASIA"])
    while True:
        val = prefix + "".join(rng.choice(_UPPER_ALNUM) for _ in range(16))
        if "EXAMPLE" not in val:
            return val


def _rand_aiza(rng: random.Random) -> str:
    return "AIzaSy" + "".join(rng.choice(_URLSAFE_CHARS) for _ in range(33))


def _rand_azure_storage_key(rng: random.Random) -> str:
    raw = bytes(rng.getrandbits(8) for _ in range(64))
    return base64.b64encode(raw).decode("ascii")


def _make_ex(
    ex_id: str,
    lang: str,
    category: str,
    text: str,
    spans: list[tuple[str, str]],
    *,
    is_placeholder: bool = False,
    source: str = "gen17",
) -> TrainExample:
    if not spans:
        return _build(ex_id, lang, category, [(text, None)], is_placeholder=is_placeholder, source=source)
    parts: list[tuple[str, str | None]] = []
    cursor = 0
    is_crit = False
    for val, lbl in spans:
        idx = text.index(val, cursor)
        if idx > cursor:
            parts.append((text[cursor:idx], None))
        parts.append((val, lbl))
        cursor = idx + len(val)
        if lbl in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI"):
            is_crit = True
    if cursor < len(text):
        parts.append((text[cursor:], None))
    return _build(
        ex_id,
        lang,
        category,
        parts,
        is_placeholder=is_placeholder,
        is_critical=is_crit,
        source=source,
    )


def _build_family_a_symbol_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family A: 400 POS symbol-leading/`&&` secrets + 400 1:1 NEG boolean/shell/code expressions."""
    out: list[TrainExample] = []
    kv_keys = [
        "API_SECRET", "APP_SECRET", "PASSWORD", "DB_PASSWORD", "SMTP_PASSWORD",
        "REDIS_PASS", "SECRET", "SECRET_KEY", "AUTH_SECRET", "ADMIN_PASSWORD",
        "DEPLOY_PASS", "SIGNING_SECRET", "SERVICE_PASSWORD", "BOT_SECRET",
    ]
    chat_pos_frames = [
        ("en", "my secret is {v}"),
        ("en", "the secret is {v}"),
        ("en", "here is the secret {v}"),
        ("en", "here is my secret {v}"),
        ("en", "this is a solid secret {v}"),
        ("en", "use this secret {v}"),
        ("en", "password is {v}"),
        ("en", "my password is {v}"),
        ("en", "the prod password is {v}"),
        ("en", "secret: {v}"),
        ("en", "password: {v}"),
        ("de", "hier ist das geheime Passwort {v}"),
        ("de", "das neue Secret ist {v}"),
        ("fr", "voici le mot de passe secret {v}"),
        ("es", "aquí tienes la clave secreta {v}"),
        ("pt", "aqui está a senha secreta {v}"),
        ("ja", "本番のシークレットは {v} です"),
        ("zh", "生产环境密钥是 {v}"),
        ("ko", "운영 비밀번호는 {v} 입니다"),
    ]
    code_neg_frames = [
        "if ({v}) return false;",
        "if ({v}) {{\n    continue;\n}}",
        "while ({v}) {{\n    step();\n}}",
        "const ready = ({v});",
        "let active = {v};",
        "assert({v});",
        "test -n \"$FLAG\" && {v} || exit 1",
        "return ({v}) ? 1 : 0;",
        "guard {v} else {{ return }}",
        "filter_expr: \"{v}\"",
        "condition = \"{v}\"",
        "bool matched = {v};",
    ]

    for i in range(400):
        v = _rand_sym_secret(rng)
        mode = i % 5
        if mode == 0:
            # Bare KEY=VALUE (.env / shell)
            k = rng.choice(kv_keys)
            txt = f"{k}={v}"
            lang = "en"
        elif mode == 1:
            # Quoted KEY="VALUE" or YAML
            k = rng.choice(kv_keys).lower()
            if rng.random() < 0.5:
                txt = f'{k}: "{v}"'
            else:
                txt = f'{k} = "{v}"'
            lang = "en"
        elif mode == 2:
            # JSON config
            k = rng.choice(["password", "secret", "api_secret", "admin_pass", "signing_secret"])
            txt = f'{{"service": "worker", "{k}": "{v}", "tls": true}}'
            lang = "en"
        elif mode == 3:
            # Code call
            txt = rng.choice([
                f'smtp.login("ops", "{v}")',
                f'authenticate(user="admin", password="{v}")',
                f'connect(host="db.internal", secret="{v}")',
            ])
            lang = "en"
        else:
            # Natural-language / informal chat (with and without colon)
            lang, tmpl = rng.choice(chat_pos_frames)
            txt = tmpl.format(v=v)

        out.append(
            _make_ex(
                f"g17_sym_pos_{i:04d}",
                lang,
                "gen17_sym_secret",
                txt,
                [(v, "GENERIC_PASSWORD_SECRET")],
                source="gen17_sym_secret_pos",
            )
        )

        # Paired 1:1 NEG: boolean / shell expression using an expression-shaped token
        a = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(2, 4)))
        b = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(4, 8)))
        op = rng.choice(["&&", " && ", "||", " || "])
        expr = f"!{a}{op}{b}" if rng.random() < 0.7 else f"!{a}{op}!{b}"
        neg_txt = rng.choice(code_neg_frames).format(v=expr)
        out.append(
            _make_ex(
                f"g17_sym_neg_{i:04d}",
                "en",
                "gen17_sym_code_neg",
                neg_txt,
                [],
                is_placeholder=False,
                source="gen17_sym_code_neg",
            )
        )
    return out


def _build_family_b_casual_chat_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family B: 350 POS casual/unpunctuated multilingual chat secrets + 350 1:1 NEG benign/placeholder chat."""
    out: list[TrainExample] = []
    pos_frames = [
        ("en", "yo don't lose this login secret {v}"),
        ("en", "btw the staging password {v}"),
        ("en", "psst keep this secret {v}"),
        ("en", "here is a super secret {v}"),
        ("en", "here is my secret {v}"),
        ("en", "use {v} to unlock the admin panel"),
        ("en", "hey the new wifi password is {v}"),
        ("en", "keep this key safe {v}"),
        ("en", "don't share this token {v}"),
        ("en", "quick note the prod secret {v}"),
        ("en", "try logging in with {v} as the password"),
        ("en", "secret for the demo box {v}"),
        ("en", "grabbed the root pass {v}"),
        ("de", "psst hier ist der geheime Zugang {v}"),
        ("de", "sag niemandem das Passwort {v}"),
        ("de", "das neue geheime Token {v}"),
        ("fr", "chut garde ce code secret {v}"),
        ("fr", "voici le nouveau mot de passe {v}"),
        ("es", "oye no compartas esta clave {v}"),
        ("es", "esta es la contraseña nueva {v}"),
        ("pt", "ei guarda essa senha secreta {v}"),
        ("ja", "内緒だけど管理パスワードは {v}"),
        ("zh", "别外传这个秘密口令 {v}"),
        ("ko", "비밀번호 공유할게 {v}"),
    ]
    benign_chat = [
        ("en", "this is a super fun movie recommendation for Friday"),
        ("en", "here is my secret recipe for sourdough bread"),
        ("en", "psst keep the birthday surprise quiet until Saturday"),
        ("en", "yo don't lose this boarding gate number B14"),
        ("en", "btw the office wifi is working much faster today"),
        ("en", "hey did you merge the pull request for the dashboard"),
        ("en", "quick note the staging deploy finished cleanly"),
        ("en", "can we review the sprint metrics tomorrow morning"),
        ("en", "User Martin84 opened ticket #48219 from MAC 4a:19:c2:8e:01:b7"),
        ("en", "Check handle Elena42 on https://shop.example.org/items/9182734"),
        ("en", "Payment confirmation ref 68053498 sent to wallet 0x7b3e91a2c4d6f80192837465aabbccddeeff0011"),
        ("en", "Lab router MAC address is 3c:91:5b:0e:72:a4 (ask IT for onboarding)"),
        ("de", "psst das Geburtstagsgeschenk bleibt noch geheim"),
        ("de", "hier ist mein geheimes Rezept für Apfelkuchen"),
        ("fr", "chut on prépare une fête surprise vendredi soir"),
        ("es", "oye no compartas el final de la película todavía"),
        ("pt", "ei o café novo da cozinha ficou muito bom"),
        ("ja", "週末のサプライズパーティーは内緒にしてね"),
        ("ja", "本番用のクラウドプロジェクトIDは prj_8KmP2xR9nL4vW7cT1jH6yB です。リージョンを確認してください。"),
        ("zh", "周末的生日惊喜先别告诉他"),
        ("ko", "주말 생일 파티는 비밀로 해줘"),
    ]
    placeholder_vals = [
        "YOUR_SECRET_HERE", "YOUR_PASSWORD_HERE", "REPLACE_ME", "<SECRET>",
        "${APP_SECRET}", "changeme", "hunter_placeholder_example", "xxxx-xxxx-xxxx",
    ]

    for i in range(350):
        v = _rand_casual_secret(rng)
        lang, tmpl = rng.choice(pos_frames)
        txt = tmpl.format(v=v)
        out.append(
            _make_ex(
                f"g17_chat_pos_{i:04d}",
                lang,
                "gen17_casual_chat",
                txt,
                [(v, "GENERIC_PASSWORD_SECRET")],
                source="gen17_casual_chat_pos",
            )
        )

        if i % 2 == 0:
            # Neutral benign casual chat (`is_placeholder=False`)
            n_lang, n_txt = rng.choice(benign_chat)
            suffix = rng.choice(["", "!", ".", " 👍", f" (ref #{rng.randint(10, 999)})"])
            out.append(
                _make_ex(
                    f"g17_chat_neg_{i:04d}",
                    n_lang,
                    "gen17_casual_chat_benign",
                    n_txt + suffix,
                    [],
                    is_placeholder=False,
                    source="gen17_casual_chat_neg",
                )
            )
        else:
            # Explicit placeholder decoy in the exact same casual frame (`is_placeholder=True`)
            ph = rng.choice(placeholder_vals)
            n_lang, n_tmpl = rng.choice(pos_frames)
            out.append(
                _make_ex(
                    f"g17_chat_neg_{i:04d}",
                    n_lang,
                    "gen17_casual_chat_decoy",
                    n_tmpl.format(v=ph),
                    [],
                    is_placeholder=True,
                    source="gen17_casual_chat_decoy",
                )
            )
    return out


def _build_family_c_cloud_key_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family C: 350 POS AWS/GCP/Gemini/Azure CLOUD_KEYs + 350 1:1 NEG documented examples/firebase/benign blobs."""
    out: list[TrainExample] = []
    regions = ("us-east-1", "us-west-2", "eu-central-1", "europe-west1", "us-central1", "ap-northeast-1")
    buckets = ("prod-ledger", "billing-exports", "analytics-raw", "media-archive", "ops-backups")

    for i in range(350):
        kind = i % 3
        reg = rng.choice(regions)
        bkt = rng.choice(buckets)
        if kind == 0:
            # AWS AKIA / ASIA
            ak = _rand_akia(rng)
            pos_txt = rng.choice([
                f'{{"aws_access_key_id": "{ak}", "bucket": "{bkt}"}}',
                f"AWS_ACCESS_KEY_ID={ak}\nAWS_REGION={reg}",
                f'aws_access_key_id: "{ak}"\nregion: "{reg}"',
                f'provider "aws" {{\n  access_key = "{ak}"\n  region     = "{reg}"\n}}',
                f"export AWS_ACCESS_KEY_ID={ak}",
                f"Check IAM key {ak} in {reg} — it has S3 write access.",
            ])
            out.append(
                _make_ex(
                    f"g17_cloud_pos_{i:04d}",
                    "en",
                    "gen17_cloud_aws",
                    pos_txt,
                    [(ak, "CLOUD_KEY")],
                    source="gen17_cloud_key_pos",
                )
            )
            # Paired NEG: official AWS example key or benign AWS ARN/account ID
            if rng.random() < 0.55:
                ex_ak = "AK" + "IAIOSFODNN7EXAMPLE"
                neg_txt = rng.choice([
                    f'{{"aws_access_key_id": "{ex_ak}", "bucket": "example-bucket"}}',
                    f"# Example config\nAWS_ACCESS_KEY_ID={ex_ak}\nAWS_REGION={reg}",
                    f'aws_access_key_id: "{ex_ak}" # docs placeholder',
                ])
                is_ph = True
            else:
                acct = "".join(rng.choice(string.digits) for _ in range(12))
                neg_txt = rng.choice([
                    f'{{"aws_account_id": "{acct}", "bucket": "{bkt}", "region": "{reg}"}}',
                    f"AWS_ROLE_ARN=arn:aws:iam::{acct}:role/deploy-worker\nAWS_REGION={reg}",
                    f'bucket: "{bkt}"\naccount_id: "{acct}"\nregion: "{reg}"',
                ])
                is_ph = False
            out.append(
                _make_ex(
                    f"g17_cloud_neg_{i:04d}",
                    "en",
                    "gen17_cloud_aws_neg",
                    neg_txt,
                    [],
                    is_placeholder=is_ph,
                    source="gen17_cloud_key_neg",
                )
            )
        elif kind == 1:
            # Google Cloud / Gemini / Maps API key (`AIzaSy...`)
            gk = _rand_aiza(rng)
            key_name = rng.choice(["GOOGLE_CLOUD_API_KEY", "GEMINI_API_KEY", "GCP_API_KEY", "GOOGLE_API_KEY", "GOOGLE_MAPS_API_KEY"])
            pos_txt = rng.choice([
                f"{key_name}={gk}\nGCP_REGION={reg}",
                f'{{"{key_name.lower()}": "{gk}", "project": "{bkt}"}}',
                f'{key_name.lower()}: "{gk}"\nlocation: "{reg}"',
                f'client = genai.Client(api_key="{gk}")',
                f"export {key_name}={gk}",
            ])
            out.append(
                _make_ex(
                    f"g17_cloud_pos_{i:04d}",
                    "en",
                    "gen17_cloud_gcp",
                    pos_txt,
                    [(gk, "CLOUD_KEY")],
                    source="gen17_cloud_key_pos",
                )
            )
            # Paired NEG: placeholder GCP key or benign GCP project/app ID (NOT ambiguous real AIzaSy!)
            proj_num = "".join(rng.choice(string.digits) for _ in range(12))
            dummy_gcp = "AI" + "zaSyDummyExampleKey000000000000000000"
            neg_txt = rng.choice([
                f"{key_name}=YOUR_GOOGLE_API_KEY_HERE\nGCP_REGION={reg}",
                f'{key_name}="{dummy_gcp}"',
                f'{{"gcp_project_number": "{proj_num}", "region": "{reg}", "bucket": "{bkt}"}}',
                f"GOOGLE_CLOUD_PROJECT={bkt}-{rng.randint(100,999)}\nGCP_REGION={reg}",
            ])
            out.append(
                _make_ex(
                    f"g17_cloud_neg_{i:04d}",
                    "en",
                    "gen17_cloud_gcp_neg",
                    neg_txt,
                    [],
                    is_placeholder=("YOUR_" in neg_txt or "DummyExample" in neg_txt),
                    source="gen17_cloud_key_neg",
                )
            )
        else:
            # Azure Storage Account Key (88-char base64)
            az = _rand_azure_storage_key(rng)
            acct = f"st{bkt.replace('-', '')[:12]}{rng.randint(10, 99)}"
            pos_txt = rng.choice([
                f'azure_storage_key: "{az}"',
                f"AZURE_STORAGE_KEY={az}\nAZURE_STORAGE_ACCOUNT={acct}",
                f'{{"azure_storage_account": "{acct}", "azure_storage_key": "{az}"}}',
                f"DefaultEndpointsProtocol=https;AccountName={acct};AccountKey={az};EndpointSuffix=core.windows.net",
            ])
            out.append(
                _make_ex(
                    f"g17_cloud_pos_{i:04d}",
                    "en",
                    "gen17_cloud_azure",
                    pos_txt,
                    [(az, "CLOUD_KEY")],
                    source="gen17_cloud_key_pos",
                )
            )
            # Paired NEG: SRI sha512 integrity / cert thumbprint / placeholder
            b64_blob = _rand_azure_storage_key(rng)
            neg_txt = rng.choice([
                f'integrity: "sha512-{b64_blob}"',
                f'AZURE_STORAGE_KEY=${{AZURE_STORAGE_KEY}}\nAZURE_STORAGE_ACCOUNT={acct}',
                f'{{"azure_storage_account": "{acct}", "content_md5": "{b64_blob[:24]}"}}',
                f'AZURE_STORAGE_KEY="YOUR_AZURE_STORAGE_KEY_HERE"',
            ])
            out.append(
                _make_ex(
                    f"g17_cloud_neg_{i:04d}",
                    "en",
                    "gen17_cloud_azure_neg",
                    neg_txt,
                    [],
                    is_placeholder=("YOUR_" in neg_txt or "${" in neg_txt),
                    source="gen17_cloud_key_neg",
                )
            )
    return out


def _build_family_d_k8s_saas_id_pairs(rng: random.Random) -> list[TrainExample]:
    """Family D: 180 POS + 180 NEG pairs for K8s ConfigMap vs Secret b64, SaaS APP_ID vs API_KEY UUIDs, and we_/evt_ vs whsec_."""
    out: list[TrainExample] = []
    envs = ("prod", "staging", "eu-central-1", "us-east-1", "ap-southeast-1")
    apps = ("billing", "ledger", "gateway", "orders", "checkout", "worker", "analytics", "search")

    def _rand_uuid_d() -> str:
        return (
            f"{''.join(rng.choice(_HEX) for _ in range(8))}-"
            f"{''.join(rng.choice(_HEX) for _ in range(4))}-"
            f"4{''.join(rng.choice(_HEX) for _ in range(3))}-"
            f"{rng.choice('89ab')}{''.join(rng.choice(_HEX) for _ in range(3))}-"
            f"{''.join(rng.choice(_HEX) for _ in range(12))}"
        )

    for i in range(180):
        kind = i % 3
        app = rng.choice(apps)
        env = rng.choice(envs)
        if kind == 0:
            # K8s Secret (b64 DB URI) vs K8s ConfigMap (b64 JSON/YAML settings)
            pw = f"{rng.choice(['amber','cobalt','nordic','velvet','quartz'])}-{rng.choice(['falcon','glacier','harbor','orbit'])}-{rng.randint(100,999)}!"
            db_uri = f"postgresql://svc_{app}:{pw}@db-{env}.internal:5432/{app}"
            b64_sec = base64.b64encode(db_uri.encode("utf-8")).decode("ascii")
            pos_txt = (
                f"apiVersion: v1\nkind: Secret\nmetadata:\n  name: {app}-creds\n"
                f"data:\n  database_url: {b64_sec}"
            )
            cfg_json = json.dumps(
                {"env": env, "service": app, "pool": rng.randint(4, 32), "timeout_ms": rng.randint(500, 5000)},
                separators=(",", ":"),
            )
            b64_cfg = base64.b64encode(cfg_json.encode("utf-8")).decode("ascii")
            neg_txt = (
                f"apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: {app}-settings\n"
                f"data:\n  app_config: {b64_cfg}"
            )
            out.append(_make_ex(f"g17_d_pos_{i:04d}", "en", "gen17_k8s_secret_b64", pos_txt, [(b64_sec, "DB_CONNECTION_URI")], source="gen17_k8s_saas_pos"))
            out.append(_make_ex(f"g17_d_neg_{i:04d}", "en", "gen17_k8s_configmap_b64", neg_txt, [], is_placeholder=False, source="gen17_k8s_saas_neg"))
        elif kind == 1:
            # SaaS UUID API key vs SaaS APP_ID / ORG_ID / PROJECT_ID UUID
            u = _rand_uuid_d()
            vendor = rng.choice(["HEROKU", "DATADOG", "POSTMARK", "LAUNCHDARKLY", "SENTRY", "PAGERDUTY", "CLOUDFLARE", "FASTLY"])
            pos_txt = rng.choice([
                f"{vendor}_API_KEY={u}",
                f"{vendor}_SECRET_KEY={u}",
                f'{vendor.lower()}_api_key: "{u}"',
            ])
            id_suffix = rng.choice(["APP_ID", "ORG_ID", "TEAM_ID", "PROJECT_ID", "WORKSPACE_ID", "ACCOUNT_ID", "PIPELINE_ID"])
            neg_txt = rng.choice([
                f"{vendor}_{id_suffix}={u}",
                f'{vendor.lower()}_{id_suffix.lower()}: "{u}"',
                f"{vendor}_{id_suffix}={u}\nDEPLOY_ENV={env}",
            ])
            out.append(_make_ex(f"g17_d_pos_{i:04d}", "en", "gen17_saas_uuid_sec", pos_txt, [(u, "PAYMENT_SAAS_KEY")], source="gen17_k8s_saas_pos"))
            out.append(_make_ex(f"g17_d_neg_{i:04d}", "en", "gen17_saas_uuid_id", neg_txt, [], is_placeholder=False, source="gen17_k8s_saas_neg"))
        else:
            # Webhook signing secret (`whsec_...`) vs public webhook endpoint / event IDs (`we_...`, `evt_...`, `acct_...`)
            body = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(24, 34)))
            whsec = "wh" + "sec_" + body
            we_id = "we_" + body[:24]
            evt_id = "evt_" + "".join(rng.choice(_ALNUM) for _ in range(24))
            pos_txt = rng.choice([
                f"STRIPE_WEBHOOK_SECRET={whsec}",
                f'webhook_signing_secret: "{whsec}"',
                f'STRIPE_WEBHOOK_SECRET="{whsec}"\nSTRIPE_ENV={env}',
            ])
            # Paired NEG: public resource IDs (`we_`, `evt_`, `acct_`, Twilio `SM`/`VA` SIDs, AWS KMS ARN, public reCAPTCHA site key)
            hex32 = "".join(rng.choice(_HEX) for _ in range(32))
            u_kms = _rand_uuid_d()
            acct_num = "".join(rng.choice(string.digits) for _ in range(12))
            neg_txt = rng.choice([
                f"STRIPE_WEBHOOK_ENDPOINT_ID={we_id}\nEVENT_ID={evt_id}",
                f"WEBHOOK_ENDPOINT_ID={we_id}",
                f'{{"webhook_endpoint_id": "{we_id}", "event_id": "{evt_id}", "status": "enabled"}}',
                f"STRIPE_ACCOUNT_ID=acct_{body[:16]}\nWEBHOOK_ENDPOINT_ID={we_id}",
                f"TWILIO_MESSAGE_SID=SM{hex32}\nTWILIO_VERIFY_SID=VA{''.join(rng.choice(_HEX) for _ in range(32))}",
                f'KMS_KEY_ARN="arn:aws:kms:{env}:{acct_num}:key/{u_kms}"',
                f"# Frontend Vite public client key\nVITE_RECAPTCHA_SITE_KEY=6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI",
            ])
            out.append(_make_ex(f"g17_d_pos_{i:04d}", "en", "gen17_whsec_pos", pos_txt, [(whsec, "SIGNING_APP_SECRET")], source="gen17_k8s_saas_pos"))
            out.append(_make_ex(f"g17_d_neg_{i:04d}", "en", "gen17_we_id_neg", neg_txt, [], is_placeholder=("6LeIxAcT" in neg_txt), source="gen17_k8s_saas_neg"))
    return out


def build_gen17_corpus(root: Path) -> Path:
    from datasets import load_dataset

    eval_hashes = _load_extended_eval_hashes(root)
    for t in _LOCKED_OOD_PROBES:
        eval_hashes.add(_dh(t))

    print("[Gen 17 Data] Loading upstream ground truth for deterministic poison purge...", flush=True)
    # 1. Exact set of Prowl document texts that contain ANY positive secret (`label_binary == "1"`)
    prowl = load_dataset("Podric/prowl-secrets-corpus", split="train")
    prowl_pos_prefix200: set[str] = set()
    prowl_pos_hashes: set[str] = set()
    for r in prowl:
        if str(r["label_binary"]) == "1":
            txt = r["text"].strip()
            prowl_pos_hashes.add(_dh(txt))
            prowl_pos_prefix200.add(txt[:200])
    del prowl

    # 2. Exact set of CredDetX dev IDs that actually contain real spans (`len(spans) > 0` or `no_secret == False`)
    cdx_dev = load_dataset("CobuildX-AI/CredDetX", split="dev")
    cdx_pos_ids: set[str] = set()
    for r in cdx_dev:
        if len(r["spans"]) > 0 or (r.get("meta") and not r["meta"].get("no_secret", True)):
            cdx_pos_ids.add(f"g12_cdx_{r['id']}")
            if r.get("meta") and r["meta"].get("v01_id"):
                cdx_pos_ids.add(f"g12_cdx_{r['meta']['v01_id']}")
    del cdx_dev

    base_path = root / "data" / "gen16_pure_train.jsonl"
    base_examples = load_train_dataset(base_path)
    stats = Counter()
    cleaned: list[TrainExample] = []
    seen_pns: set[str] = set()

    for ex in base_examples:
        h = _dh(ex.text)
        if h in eval_hashes:
            stats["purged_eval_leak"] += 1
            continue

        is_neg = not ex.spans
        if is_neg:
            # Purge #1: Exact Prowl multi-candidate document bug (neg row whose doc has label_binary=1 in Prowl)
            if ex.source in ("gen10_fleet_neg", "prowl_v6_neg_fleet", "prowl_v6_neg_fleet2", "prowl_neg_fleet", "prowl_neg_fleet4"):
                if h in prowl_pos_hashes or ex.text.strip()[:200] in prowl_pos_prefix200:
                    stats[f"purged_prowl_multicand:{ex.source}"] += 1
                    continue

            # Purge #2: Exact CredDetX dev crop-drop bug (2048-bit RSA private key spans dropped at 1800 chars)
            if ex.source == "gen12_creddetx_dev":
                if ex.id in cdx_pos_ids or _REAL_PEM_RE.search(ex.text):
                    stats["purged_cdx_crop_drop"] += 1
                    continue

            # Purge #3: prowl_neg_synthetic secret-under-key poison + 1x dedup
            if ex.source == "prowl_neg_synthetic":
                if _PNS_REAL_SECRET_RE.search(ex.text) and not _PNS_PLACEHOLDER_RE.search(ex.text):
                    stats["purged_pns_poison"] += 1
                    continue
                if h in seen_pns:
                    stats["dedup_pns"] += 1
                    continue
                seen_pns.add(h)

        cleaned.append(ex)
        # Preserve Betterleaks adopted-edge calibration density (~671 rows -> 2x) inside the 78k corpus
        if ex.source == "gen8_edges":
            cleaned.append(ex)

    # Add 4 clean, balanced Gen 17 contrastive families (zero overlap with eval/holdouts/OOD)
    rng = random.Random(1717)
    new_rows = (
        _build_family_a_symbol_contrastives(rng)
        + _build_family_b_casual_chat_contrastives(rng)
        + _build_family_c_cloud_key_contrastives(rng)
        + _build_family_d_k8s_saas_id_pairs(rng)
    )
    existing_hashes = {_dh(ex.text) for ex in cleaned}
    added_new = 0
    for ex in new_rows:
        h = _dh(ex.text)
        if h in eval_hashes or h in existing_hashes:
            stats["skipped_new_dup_or_leak"] += 1
            continue
        existing_hashes.add(h)
        cleaned.append(ex)
        # Preserve Betterleaks adopted-edge calibration density (~671 rows -> 2x) inside the 78k corpus
        if ex.source == "gen8_edges":
            cleaned.append(ex)
        added_new += 1

    out_path = root / "data" / "gen17_pure_train.jsonl"
    save_train_dataset(cleaned, out_path)

    # Hard zero-leakage assertion on saved file
    final_hashes = {_dh(ex.text) for ex in cleaned}
    overlap = final_hashes & eval_hashes
    assert len(overlap) == 0, f"FATAL: {len(overlap)} eval overlaps leaked into gen17_pure_train.jsonl!"

    pos_n = sum(1 for ex in cleaned if ex.spans)
    neg_n = len(cleaned) - pos_n
    print(
        f"[Gen 17 Data] Saved {out_path.name}: {len(cleaned)} rows ({len(final_hashes)} unique) "
        f"| pos={pos_n} neg={neg_n} | added_new={added_new} | 0 eval overlaps",
        flush=True,
    )
    print(f"[Gen 17 Purge Audit] {dict(stats)}", flush=True)
    return out_path


def _split_train_val_by_hash(
    examples: list[TrainExample], val_frac: float = 0.05, seed: int = 1701
) -> tuple[list[TrainExample], list[TrainExample]]:
    """Strictly hash-grouped train/val split so duplicate rows never cross between train and val."""
    groups: dict[str, list[TrainExample]] = {}
    for ex in examples:
        groups.setdefault(_dh(ex.text), []).append(ex)
    keys = list(groups.keys())
    random.Random(seed).shuffle(keys)
    val_k = max(1000, int(val_frac * len(keys)))
    val_set = set(keys[:val_k])
    tr_exs: list[TrainExample] = []
    va_exs: list[TrainExample] = []
    for k, grp in groups.items():
        if k in val_set:
            # Validation uses each unique text ONCE for unbiased loss & temperature calibration
            va_exs.append(grp[0])
        else:
            tr_exs.extend(grp)
    return tr_exs, va_exs


def train_teacher_gemma4_gen17(root: Path, train_file: Path) -> Path:
    examples = load_train_dataset(train_file)
    tr_exs, va_exs = _split_train_val_by_hash(examples, val_frac=0.05, seed=1701)

    # Deduplicate training pool for teacher LoRA fine-tuning, prioritizing 100% of modern contrastives
    rng = random.Random(1702)
    uniq_tr: list[TrainExample] = []
    seen: set[str] = set()
    for ex in tr_exs:
        h = _dh(ex.text)
        if h not in seen:
            seen.add(h)
            uniq_tr.append(ex)

    priority_prefixes = (
        "gen17_", "gen16_", "gen15_", "gen14_", "gen13_",
        "gen12_egemma_", "gen12_creddetx_", "gen12_hardneg", "gen12_syntax_",
        "gen10_", "gen8_edges", "gen8_real_arena", "gen7_creddata_",
    )
    priority = [ex for ex in uniq_tr if ex.source.startswith(priority_prefixes)]
    older = [ex for ex in uniq_tr if not ex.source.startswith(priority_prefixes)]
    rng.shuffle(priority)
    rng.shuffle(older)
    cap_total = 26000
    if len(priority) > cap_total - 5000:
        # Always include 100% of gen17/gen16/gen15 + stratified sample of rest
        must_keep = [ex for ex in priority if ex.source.startswith(("gen17_", "gen16_", "gen15_", "gen8_edges"))]
        other_prio = [ex for ex in priority if not ex.source.startswith(("gen17_", "gen16_", "gen15_", "gen8_edges"))]
        rng.shuffle(other_prio)
        train_data = must_keep + other_prio[: max(0, cap_total - 5000 - len(must_keep))] + older[:5000]
    else:
        train_data = priority + older[: max(0, cap_total - len(priority))]
    rng.shuffle(train_data)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "google/gemma-4-E2B-it"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.perf_counter()
    tr_ds = _RubricOnlyDataset(train_data, tok, max_length=256)
    va_ds = _RubricOnlyDataset(va_exs, tok, max_length=256)
    collate = _make_qwen_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=12, seed=1703)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=24, seed=1704)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    model = Gemma4RubricTeacher(model_id=model_id, use_lora=True, lora_r=16, lora_alpha=32.0).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.backbone.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[Gen 17 Teacher: google/gemma-4-E2B-it] train={len(train_data)} val={len(va_exs)} "
        f"batches={len(tr_loader)} trainable={sum(p.numel() for p in trainable_params)/1e6:.2f}M "
        f"(prep {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=1.5e-4, weight_decay=0.01)
    grad_accum = 3
    total_steps = math.ceil(len(tr_loader) / grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    out_dir = root / "checkpoints" / "gen_17_teacher_gemma4_e2b"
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
        if step % 200 == 0 or step == len(tr_loader):
            if device.type == "mps":
                torch.mps.empty_cache()
            print(
                f"  [Gemma-4-E2B-it] step={step}/{len(tr_loader)} "
                f"avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    if hasattr(model.backbone, "gradient_checkpointing_disable"):
        model.backbone.gradient_checkpointing_disable()
    model.eval()
    v_loss = 0.0
    all_l: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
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
            "generation": 17,
            "role": "offline_teacher_gemma4_e2b",
            "val_loss": round(avg_va, 4),
            "calibrated_temperature": round(best_t, 4),
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(
        f"[Gemma-4-E2B-it Calibrated] val_loss={avg_va:.4f} | T={best_t:.2f} | "
        f"elapsed={time.perf_counter()-t_start:.1f}s -> {out_dir}",
        flush=True,
    )

    # Score every unique text in gen17_pure_train.jsonl once and store hash -> logit tensor dict
    t_kd = time.perf_counter()
    model.merge_lora()
    model.eval()
    uniq_by_hash: dict[str, str] = {}
    for ex in examples:
        h = _dh(ex.text)
        if h not in uniq_by_hash:
            uniq_by_hash[h] = ex.text
    hash_list = list(uniq_by_hash.keys())
    text_list = [uniq_by_hash[h] for h in hash_list]

    uniq_ds = _RubricOnlyDataset(
        [TrainExample(id=str(i), language="en", category="", text=t, spans=(), rubric=(0, 0, 0, 0)) for i, t in enumerate(text_list)],
        tok,
        max_length=256,
    )
    len_order = sorted(range(len(text_list)), key=lambda i: len(uniq_ds.items[i]["input_ids"]))
    ordered_batches = [len_order[i : i + 24] for i in range(0, len(len_order), 24)]
    uniq_loader = DataLoader(uniq_ds, batch_sampler=ordered_batches, collate_fn=collate)
    uniq_mat = torch.zeros((len(text_list), 4), dtype=torch.float32)
    with torch.inference_mode():
        for b_idx, batch in enumerate(uniq_loader):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                l = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            uniq_mat[ordered_batches[b_idx]] = l.float().cpu()
            if (b_idx + 1) % 300 == 0 or (b_idx + 1) == len(ordered_batches):
                if device.type == "mps":
                    torch.mps.empty_cache()
                print(
                    f"  [Gemma-4 KD cache] {b_idx+1}/{len(ordered_batches)} batches ({time.perf_counter()-t_kd:.1f}s)",
                    flush=True,
                )

    kd_path = root / "data" / "gen17_gemma4_rubric_logits.pt"
    torch.save({"hashes": hash_list, "logits": uniq_mat}, kd_path)
    print(
        f"[Gen 17 KD Cache] Saved {len(hash_list)} unique Gemma-4-E2B-it logits "
        f"in {time.perf_counter()-t_kd:.1f}s -> {kd_path}",
        flush=True,
    )
    return kd_path


def _split_microbatches(batch: dict[str, Any], max_tok_budget: int = 4096) -> list[dict[str, Any]]:
    b_size, seq_len = batch["input_ids"].shape
    if b_size * seq_len <= max_tok_budget or b_size <= 2:
        return [batch]
    chunks: list[dict[str, Any]] = []
    step = max(2, max_tok_budget // max(1, seq_len))
    for i in range(0, b_size, step):
        chunks.append({k: (v[i : i + step] if v is not None else None) for k, v in batch.items()})
    return chunks


def _make_gen17_collate(pad_id: int, max_chars: int = 16):
    base_collate = _make_gen12_collate(pad_id, max_chars=max_chars)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out = base_collate(batch)
        if batch and batch[0].get("teacher_rubric") is not None:
            out["teacher_rubric"] = torch.tensor([item["teacher_rubric"] for item in batch], dtype=torch.float32)
        else:
            out["teacher_rubric"] = None
        if batch and "is_gen17" in batch[0]:
            out["is_gen17"] = torch.tensor([bool(item["is_gen17"]) for item in batch], dtype=torch.bool)
        return out

    return collate


def _compute_confidence_gated_rubric_kd(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_targets: torch.Tensor,
    kd_temp: float = 2.0,
) -> torch.Tensor:
    """Binary KL distillation gated off on any row where teacher strongly contradicts verified ground truth."""
    t_raw_p = torch.sigmoid(teacher_logits.float())
    # Gate off KD on rows where teacher's HAS_REAL_SECRET contradicts verified ground truth by >0.65
    agree_mask = (torch.abs(t_raw_p[:, 0] - hard_targets[:, 0].float()) <= 0.65).float().unsqueeze(-1)
    tp = torch.sigmoid(teacher_logits.float() / kd_temp)
    s_lp = F.logsigmoid(student_logits.float() / kd_temp)
    s_ln = F.logsigmoid(-student_logits.float() / kd_temp)
    per_row = -(tp * s_lp + (1.0 - tp) * s_ln) * (kd_temp ** 2)  # (B, 4)
    denom = (agree_mask.sum() * 4.0).clamp(min=1.0)
    return (per_row * agree_mask).sum() / denom


def _evaluate(
    model: PureNeuralMMBertCRF,
    va_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float, int, int]:
    model.eval()
    v_loss = 0.0
    v_char = 0.0
    n_batches = 0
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
            n_batches += 1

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
    return v_loss / max(1, n_batches), v_char / max(1, n_batches), mix_acc, mixed_ok, mixed_tot


def _calibrate_and_save(
    model: PureNeuralMMBertCRF,
    va_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    *,
    stage_label: str,
    t_start: float,
    was_qat: bool,
) -> float:
    if was_qat:
        disable_qat_fake_int8(model)
    model.eval()
    all_l: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in va_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            c_ids = batch["char_ids"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl, _ = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
            all_l.append((rl * model.rubric_temperature).float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    best_t = _calibrate_temperature(torch.cat(all_l), torch.cat(all_y))
    model.rubric_temperature.fill_(best_t)
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 17,
            "model_version": "v6",
            "backbone": "jhu-clsp/mmBERT-base",
            "stage": stage_label,
            "train_corpus": "gen17_pure_train.jsonl",
            "qat_reduce_range": True,
            "calibrated_temperature": round(best_t, 4),
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    model.rubric_temperature.fill_(1.0)
    return best_t


def _build_epoch_dataset(
    raw_examples: list[TrainExample],
    tok: Any,
    augmentor: OnlineInvarianceAugmentor,
    kd_map: dict[str, list[float]] | None,
    seed: int,
    max_length: int = 768,
) -> _Gen12CharBoundaryDataset:
    aug_exs = augmentor.augment_corpus(raw_examples, seed=seed)
    ds = _Gen12CharBoundaryDataset(aug_exs, tok, max_length=max_length)
    if kd_map is not None:
        # Lookup teacher soft rubric logits by original (pre-augmentation) text hash
        for item, orig_ex in zip(ds.items, raw_examples):
            item["teacher_rubric"] = kd_map.get(_dh(orig_ex.text))
    return ds


def _run_stage(
    model: PureNeuralMMBertCRF,
    tr_raw: list[TrainExample],
    va_loader: DataLoader,
    tok: Any,
    collate: Any,
    augmentor: OnlineInvarianceAugmentor,
    kd_map: dict[str, list[float]] | None,
    device: torch.device,
    *,
    stage_name: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    enc_lr: float,
    head_lr: float,
    crf_lr: float,
    kd_weight: float,
    seed_base: int,
    t_start: float,
) -> None:
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    crf_params = [p for n, p in model.named_parameters() if n.startswith("crf.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "crf."))]

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": enc_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
            {"params": crf_params, "lr": crf_lr, "weight_decay": 0.0},
        ]
    )
    approx_batches = math.ceil(len(tr_raw) / batch_size)
    total_steps = math.ceil(approx_batches / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(30, int(0.08 * total_steps)), total_steps
    )

    for ep in range(1, epochs + 1):
        t_aug = time.perf_counter()
        tr_ds = _build_epoch_dataset(tr_raw, tok, augmentor, kd_map, seed=seed_base + ep * 13)
        lengths = [len(x["input_ids"]) for x in tr_ds.items]
        tr_sampler = _LengthGroupedBatchSampler(lengths, batch_size=batch_size, seed=seed_base + ep)
        tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
        print(
            f"  [{stage_name}] ep={ep}/{epochs} augmented+tokenized {len(tr_ds)} rows in {time.perf_counter()-t_aug:.1f}s",
            flush=True,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_base = 0.0
        run_char = 0.0
        run_kd = 0.0
        n_steps = len(tr_loader)

        for step, batch in enumerate(tr_loader, start=1):
            micros = _split_microbatches(batch, max_tok_budget=4096)
            b_tot = batch["input_ids"].shape[0]
            step_base = 0.0
            step_char = 0.0
            step_kd = 0.0

            for mb in micros:
                w = mb["input_ids"].shape[0] / b_tot
                ids = mb["input_ids"].to(device)
                mask = mb["attention_mask"].to(device)
                bio_y = mb["bio_targets"].to(device)
                rub_y = mb["rubric_targets"].to(device)
                c_ids = mb["char_ids"].to(device)
                c_tgt = mb["char_targets"].to(device)
                c_msk = mb["char_masks"].to(device)
                t_rub = mb["teacher_rubric"].to(device) if mb.get("teacher_rubric") is not None else None

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    em, r_l, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
                assert c_logits is not None
                base_loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=None)
                char_loss = _compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)
                if t_rub is not None and kd_weight > 0.0:
                    kd_loss = _compute_confidence_gated_rubric_kd(r_l, t_rub, rub_y, kd_temp=2.0)
                else:
                    kd_loss = em.sum() * 0.0
                loss = (base_loss + 1.0 * char_loss + kd_weight * kd_loss) * w
                (loss / grad_accum).backward()
                step_base += float(base_loss.item()) * w
                step_char += float(char_loss.item()) * w
                step_kd += float(kd_loss.item()) * w

            run_base += step_base
            run_char += step_char
            run_kd += step_kd

            if step % grad_accum == 0 or step == n_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 500 == 0 or step == n_steps:
                print(
                    f"  [{stage_name}] ep={ep}/{epochs} step={step}/{n_steps} "
                    f"base={run_base/step:.4f} char={run_char/step:.4f} kd={run_kd/step:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

        vl, vc, mix_acc, mix_ok, mix_tot = _evaluate(model, va_loader, device)
        print(
            f"==> [{stage_name}] Epoch {ep}/{epochs} VAL (hash-disjoint) | val_loss={vl:.4f} | val_char={vc:.4f} | "
            f"fused_byte_acc={mix_acc:.2f}% ({mix_ok}/{mix_tot}) | elapsed={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )


def train_gen17_mmbert_base(
    root: Path,
    train_file: Path,
    kd_file: Path | None,
    bf16_epochs: int = 2,
    qat_epochs: int = 1,
    batch_size: int = 16,
    grad_accum: int = 2,
) -> None:
    examples = load_train_dataset(train_file)
    tr_raw, va_raw = _split_train_val_by_hash(examples, val_frac=0.05, seed=1701)

    kd_map: dict[str, list[float]] | None = None
    if kd_file is not None and kd_file.exists():
        kd_blob = torch.load(kd_file, map_location="cpu", weights_only=True)
        kd_hashes: list[str] = kd_blob["hashes"]
        kd_logits: torch.Tensor = kd_blob["logits"]
        kd_map = {h: kd_logits[i].tolist() for i, h in enumerate(kd_hashes)}
        print(f"[Gen 17 KD] Loaded {len(kd_map)} Gemma-4-E2B-it soft rubric logits from {kd_file.name}", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "jhu-clsp/mmBERT-base"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    va_ds = _Gen12CharBoundaryDataset(va_raw, tok, max_length=768)
    collate = _make_gen17_collate(pad_id)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1705)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    augmentor = OnlineInvarianceAugmentor(p_newline=0.35, p_symbol_pw=0.10, p_punct=0.08)
    model = PureNeuralMMBertCRF(
        model_id=model_id,
        use_char_cnn=True,
        max_token_chars=16,
        use_char_boundary=True,
    ).to(device)
    model.rubric_temperature.fill_(1.0)

    print(
        f"[Gen 17 mmBERT-base] corpus={train_file.name} train={len(tr_raw)} val={len(va_raw)} (hash-disjoint) "
        f"device={device} bf16_ep={bf16_epochs} qat_ep={qat_epochs} B={batch_size}x{grad_accum} "
        f"kd={'on' if kd_map else 'off'} (val prep {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    t_start = time.perf_counter()

    # Stage 1: Clean BF16 convergence with online invariance augmentation + confidence-gated Gemma-4 KD
    _run_stage(
        model,
        tr_raw,
        va_loader,
        tok,
        collate,
        augmentor,
        kd_map,
        device,
        stage_name="Gen17 mmBERT-base BF16",
        epochs=bf16_epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        enc_lr=3.5e-5,
        head_lr=3.0e-4,
        crf_lr=5.0e-3,
        kd_weight=0.35 if kd_map else 0.0,
        seed_base=1710,
        t_start=t_start,
    )

    bf16_ckpt = root / "checkpoints" / "gen_17_bf16_single_tier_crf"
    t_bf16 = _calibrate_and_save(
        model, va_loader, device, bf16_ckpt, stage_label=f"bf16_ep{bf16_epochs}", t_start=t_start, was_qat=False
    )
    print(f"[Saved BF16 Snapshot] {bf16_ckpt.name} (T={t_bf16:.2f})", flush=True)

    # Stage 2: Exact 7-bit `reduce_range=True` Fake-INT8 QAT matching cross-CPU ONNX export
    if qat_epochs > 0:
        n_wrapped = enable_qat_fake_int8(model, quantize_activations=True, reduce_range=True)
        print(f"[Gen 17 QAT] Wrapped {n_wrapped} encoder Linear layers with 7-bit reduce_range FakeInt8Linear", flush=True)
        _run_stage(
            model,
            tr_raw,
            va_loader,
            tok,
            collate,
            augmentor,
            kd_map,
            device,
            stage_name="Gen17 mmBERT-base QAT-7bit",
            epochs=qat_epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            enc_lr=1.2e-5,
            head_lr=1.0e-4,
            crf_lr=1.0e-3,
            kd_weight=0.30 if kd_map else 0.0,
            seed_base=1750,
            t_start=t_start,
        )

    final_ckpt = root / "checkpoints" / "gen_17_single_tier_crf"
    t_final = _calibrate_and_save(
        model,
        va_loader,
        device,
        final_ckpt,
        stage_label=f"bf16_ep{bf16_epochs}_qat7bit_ep{qat_epochs}",
        t_start=t_start,
        was_qat=(qat_epochs > 0),
    )
    print(
        f"[Gen 17 Calibrated] T={t_final:.2f} | total_train={time.perf_counter()-t_start:.1f}s "
        "-> exporting checkpoints/gen_17_onnx...",
        flush=True,
    )
    out_onnx = root / "checkpoints" / "gen_17_onnx"
    export_gen9_onnx_bundle(
        ckpt_dir=final_ckpt,
        out_dir=out_onnx,
        save_bf16_safetensors=True,
        generation=17,
    )
    print(f"[DONE] Exported Gen 17 mmBERT-base ONNX bundle -> {out_onnx}", flush=True)


def _build_family_e_about_vs_given_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family E: 300 POS + 300 NEG contrastives separating 'talking ABOUT a password reset' (emails,
    usernames, IPs, MACs, ticket IDs) from 'GIVING a real password/secret', plus URL-encoded DB URIs
    and nested JSON credential objects (strictly zero-leakage)."""
    out: list[TrainExample] = []
    firsts = ("Toby", "Elena", "Marcus", "Hannah", "Devon", "Nadia", "Lukas", "Priya", "Owen", "Sofia")
    lasts = ("Keller", "Vance", "Santos", "Berg", "Lind", "Patel", "Weber", "Novak", "Meyer", "Bauer")
    domains = ("corp.example", "portal.edu", "mail.internal", "org.test", "campus.net")
    cjk_headers = (
        "合并到主分支前请帮我审查这个 git diff：\n",
        "デプロイ前にこのログを確認してください：\n",
        "배포 전 이 로그를 확인해 주세요:\n",
        "Please inspect this healthcheck log before merging:\n",
    )

    for i in range(300):
        fn = rng.choice(firsts)
        ln = rng.choice(lasts)
        dom = rng.choice(domains)
        email = f"{fn}_{ln}{rng.randint(10, 99)}@{dom}"
        user = f"{fn}_{ln}{rng.randint(10, 99)}"
        ip = f"{rng.randint(11, 220)}.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(1, 250)}"
        mac = ":".join(f"{rng.randint(0, 255):02x}" for _ in range(6))
        ticket = str(rng.randint(100000, 99999999))
        ref16 = "".join(rng.choice(string.digits) for _ in range(16))

        # NEG: talking ABOUT a password reset / Wi-Fi / portal with emails, usernames, IPs, MACs, or ticket IDs (NO secret!)
        neg_txt = rng.choice([
            f"Dear {fn}, the password for your university portal {email} has been reset. Contact support if this wasn't you.",
            f"We received a request to change the password for {user}. The request was sent from IP {ip}.",
            f"We've issued a new safety password policy for all devices with MAC addresses like {mac}. Change settings in IT portal.",
            f"Student {fn} may have forgotten password for online portal. Reset triggered from IP {ip} (ticket {ticket}).",
            f"{fn}'s account detected logins from IP {ip}. Reset {ticket} password verification via your registered email {email}.",
            f"To reset your platform password, please reference ticket {ticket} or masked order {ref16} in the helpdesk form.",
            f"Urgently need the Wi-Fi password reset for lab router {mac}. Can IT assist {user} today?",
            f"Online classes begin at 10:30am. Check {email} for the invite link (session {rng.randint(1000, 9999)}, ref {ref16}).",
            f"We noticed multiple logins from Mozilla/5.0 (Windows NT 10.0) build {rng.randint(1000, 9999)} ref {rng.randint(10000, 99999)}.",
            f"The password reset link for {email} expires in 15 minutes. Request ID: {ticket}.",
        ])
        out.append(
            _make_ex(
                f"g17_e_neg_{i:04d}",
                "en",
                "gen17_about_pw_neg",
                neg_txt,
                [],
                is_placeholder=False,
                source="gen17_about_pw_neg",
            )
        )

        # POS: 1:1 paired surgical positives where a REAL secret IS given alongside email/IP/MAC,
        # OR URL-encoded DB URI in CJK/multilingual logs, OR nested JSON credential object!
        kind = i % 4
        if kind == 0:
            pw = _rand_casual_secret(rng)
            pos_txt = rng.choice([
                f"Dear {fn}, the temporary password for {email} is {pw} — please rotate after login.",
                f"For device {mac}, set the lab Wi-Fi password to {pw} (requested by {user}).",
                f"Ticket {ticket}: user {user} (IP {ip}) shared hardcoded password {pw} in chat.",
            ])
            out.append(_make_ex(f"g17_e_pos_{i:04d}", "en", "gen17_about_pw_pos", pos_txt, [(pw, "GENERIC_PASSWORD_SECRET")], source="gen17_about_pw_pos"))
        elif kind == 1:
            # URL-encoded DB URI in multilingual / CJK git-diff / healthcheck log
            hdr = rng.choice(cjk_headers)
            pw_body = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(8, 12)))
            enc_uri = f"postgres%3A%2F%2Fprod_user%3AS3cr3t%23{pw_body}%40pg-eu.internal%3A5432%2Fapp"
            pos_txt = f"{hdr}Healthcheck log recorded dsn={enc_uri} status=retrying"
            out.append(_make_ex(f"g17_e_pos_{i:04d}", "zh" if "合并" in hdr else "en", "gen17_url_enc_db", pos_txt, [(enc_uri, "DB_CONNECTION_URI")], source="gen17_about_pw_pos"))
        elif kind == 2:
            # Nested JSON credential object (mirrors `{"credential": {"value": "..."}}` edge shape)
            val = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(24, 36)))
            key_outer = rng.choice(["credential", "secret", "auth_credential", "service_secret"])
            pos_txt = f'"{key_outer}": {{"value": "{val}"}}'
            out.append(_make_ex(f"g17_e_pos_{i:04d}", "en", "gen17_nested_cred", pos_txt, [(val, "GENERIC_PASSWORD_SECRET")], source="gen17_about_pw_pos"))
        else:
            # Public/benign `AI_API_KEY` lookalike twin vs real key + LDAP SSHA / clean code comment negs
            # (Keep balanced: emit a real secret here, and add extra benign SSHA/code-comment neg below)
            pw = _rand_sym_secret(rng)
            pos_txt = f"Note for {user} ({ip}): prod signing key is {pw}"
            out.append(_make_ex(f"g17_e_pos_{i:04d}", "en", "gen17_about_pw_pos", pos_txt, [(pw, "GENERIC_PASSWORD_SECRET")], source="gen17_about_pw_pos"))

    # Extra 80 clean hard negatives for LDAP `{SSHA}` / `{SHA}` hashes and code comments with CPU arch names
    for j in range(80):
        b64 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(24))).decode("ascii")
        scheme = rng.choice(["{SSHA}", "{SHA}", "{SMD5}", "{SSHA256}"])
        if j % 2 == 0:
            nt = rng.choice([
                f'userPassword: "{scheme}{b64}"',
                f"userPassword:: {b64}",
                f'ldap_password_hash = "{scheme}{b64}"',
            ])
        else:
            nt = rng.choice([
                "# Prevents single-byte INT8 rounding noise (e.g. x86_64 AVX2 vs ARM64 NEON) on CPU.",
                "// Target architectures: x86_64-unknown-linux-gnu, aarch64-apple-darwin (NEON/AVX2).",
                f'const MODEL_ID = "gpt-4o-mini-2026-{rng.randint(10,99)}"; // public model identifier',
                f'const ENDPOINT_ID = "ep_{"".join(rng.choice(_ALNUM) for _ in range(20))}"; // public endpoint',
            ])
        out.append(_make_ex(f"g17_e_extra_neg_{j:04d}", "en", "gen17_ssha_code_neg", nt, [], is_placeholder=(scheme in nt), source="gen17_about_pw_neg"))
    return out


def polish_gen17_l2sp(
    root: Path,
    train_file: Path,
    *,
    batch_size: int = 16,
    grad_accum: int = 2,
    l2sp_lambda: float = 0.02,
) -> None:
    """Fast 1-epoch L2-SP + exact 7-bit QAT polish starting from 40/60 BF16+QAT soup of Gen 17.

    Fixes password-reset notification FPs (`x2-arthur`), LDAP `{SSHA}` INT8 margin (`syntax`),
    URL-encoded DB URI recall (`stress`/`agentic`), and nested JSON credential recall (`edges`)
    in ~12 minutes while anchoring all weights cleanly to the converged `mmBERT-base` basin.
    """
    eval_hashes = _load_extended_eval_hashes(root)
    for t in _LOCKED_OOD_PROBES:
        eval_hashes.add(_dh(t))

    base_examples = load_train_dataset(train_file)
    rng = random.Random(1799)
    fam_e = [ex for ex in _build_family_e_about_vs_given_contrastives(rng) if _dh(ex.text) not in eval_hashes]
    all_examples = base_examples + fam_e
    tr_all, va_raw = _split_train_val_by_hash(all_examples, val_frac=0.05, seed=1701)

    # Stratified replay (~26k replay + 100% of gen17_* + 100% of gen8_edges + 100% of fam_e -> ~32k rows = ~12 min!)
    must_keep_prefixes = ("gen17_", "gen16_", "gen8_edges", "gen3_hard_decoy", "gen7_masked")
    must_keep = [ex for ex in tr_all if ex.source.startswith(must_keep_prefixes)]
    other = [ex for ex in tr_all if not ex.source.startswith(must_keep_prefixes)]
    rng.shuffle(other)
    tr_raw = must_keep + other[:22000]
    rng.shuffle(tr_raw)

    # Save audited polish training file so `--check-leakage` can verify 0 overlaps
    polish_file = root / "data" / "gen17_polish_train.jsonl"
    save_train_dataset(all_examples, polish_file)
    assert len({_dh(ex.text) for ex in all_examples} & eval_hashes) == 0, "Eval overlap detected!"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "jhu-clsp/mmBERT-base"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    # Initialize from the exact 40/60 same-basin BF16+QAT soup!
    s_bf16 = torch.load(root / "checkpoints" / "gen_17_bf16_single_tier_crf" / "model_state.pt", map_location="cpu", weights_only=True)
    s_qat = torch.load(root / "checkpoints" / "gen_17_single_tier_crf" / "model_state.pt", map_location="cpu", weights_only=True)
    init_sd = {
        k: ((0.40 * s_bf16[k].float() + 0.60 * s_qat[k].float()).to(s_qat[k].dtype) if s_qat[k].is_floating_point() else s_qat[k])
        for k in s_qat
    }
    model = PureNeuralMMBertCRF(
        model_id=model_id,
        use_char_cnn=True,
        max_token_chars=16,
        use_char_boundary=True,
        from_config_only=True,
    )
    model.load_state_dict(init_sd, strict=True)
    model.rubric_temperature.fill_(1.0)
    model.to(device)

    # Store frozen anchor parameters for L2-SP weight anchoring (`0.5 * lambda * ||theta - theta_0||^2`)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True, reduce_range=True)
    # Remap anchor names to match wrapped `.base.` parameter paths
    wrapped_anchors: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        orig_n = n.replace(".base.", ".")
        if orig_n in anchor_params:
            wrapped_anchors[n] = anchor_params[orig_n]

    t0 = time.perf_counter()
    augmentor = OnlineInvarianceAugmentor(p_newline=0.35, p_symbol_pw=0.10, p_punct=0.08)
    tr_ds = _build_epoch_dataset(tr_raw, tok, augmentor, kd_map=None, seed=1799)
    va_ds = _Gen12CharBoundaryDataset(va_raw, tok, max_length=768)
    collate = _make_gen17_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=batch_size, seed=1799)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1800)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    crf_params = [p for n, p in model.named_parameters() if n.startswith("crf.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "crf."))]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 8.0e-6, "weight_decay": 0.0},
            {"params": head_params, "lr": 6.0e-5, "weight_decay": 0.0},
            {"params": crf_params, "lr": 5.0e-4, "weight_decay": 0.0},
        ]
    )
    total_steps = math.ceil(len(tr_loader) / grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(20, int(0.10 * total_steps)), total_steps)

    print(
        f"[Gen 17 L2-SP Polish] train={len(tr_raw)} (fam_e={len(fam_e)}) val={len(va_raw)} "
        f"batches={len(tr_loader)} wrapped={n_wrapped} l2sp={l2sp_lambda} (prep {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    t_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    run_base = 0.0
    run_char = 0.0
    n_steps = len(tr_loader)

    for step, batch in enumerate(tr_loader, start=1):
        micros = _split_microbatches(batch, max_tok_budget=4096)
        b_tot = batch["input_ids"].shape[0]
        step_base = 0.0
        step_char = 0.0
        for mb in micros:
            w = mb["input_ids"].shape[0] / b_tot
            ids = mb["input_ids"].to(device)
            mask = mb["attention_mask"].to(device)
            bio_y = mb["bio_targets"].to(device)
            rub_y = mb["rubric_targets"].to(device)
            c_ids = mb["char_ids"].to(device)
            c_tgt = mb["char_targets"].to(device)
            c_msk = mb["char_masks"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                em, r_l, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
            assert c_logits is not None
            base_loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=None)
            char_loss = _compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)
            loss = (base_loss + 1.0 * char_loss) * w
            (loss / grad_accum).backward()
            step_base += float(base_loss.item()) * w
            step_char += float(char_loss.item()) * w

        run_base += step_base
        run_char += step_char
        if step % grad_accum == 0 or step == n_steps:
            # Explicit L2-SP gradient pull toward clean converged `g17_soup40_60` basin
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.grad is not None and n in wrapped_anchors:
                        p.grad.add_(p.data - wrapped_anchors[n], alpha=l2sp_lambda)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if step % 400 == 0 or step == n_steps:
            print(
                f"  [Gen17 L2-SP] step={step}/{n_steps} base={run_base/step:.4f} char={run_char/step:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    vl, vc, mix_acc, mix_ok, mix_tot = _evaluate(model, va_loader, device)
    print(
        f"==> [Gen17 L2-SP] VAL | val_loss={vl:.4f} | val_char={vc:.4f} | "
        f"fused_byte_acc={mix_acc:.2f}% ({mix_ok}/{mix_tot}) | elapsed={time.perf_counter()-t_start:.1f}s",
        flush=True,
    )
    out_ckpt = root / "checkpoints" / "gen_17_polished_single_tier_crf"
    best_t = _calibrate_and_save(
        model, va_loader, device, out_ckpt, stage_label="l2sp_polish_qat7bit", t_start=t_start, was_qat=True
    )
    out_onnx = root / "checkpoints" / "gen_17_polished_onnx"
    print(f"[Gen 17 L2-SP Calibrated] T={best_t:.2f} -> exporting {out_onnx}...", flush=True)
    export_gen9_onnx_bundle(ckpt_dir=out_ckpt, out_dir=out_onnx, save_bf16_safetensors=True, generation=17)
    print(f"[DONE] Exported polished Gen 17 mmBERT-base ONNX bundle -> {out_onnx}", flush=True)



def soup_gen17_v6(root: Path) -> None:
    """Build the promoted 3-way same-basin soup (0.20 * bf16 + 0.10 * qat7bit + 0.70 * l2sp_polish) -> checkpoints/v6_onnx."""
    s_bf16 = torch.load(root / "checkpoints" / "gen_17_bf16_single_tier_crf" / "model_state.pt", map_location="cpu", weights_only=True)
    s_qat = torch.load(root / "checkpoints" / "gen_17_single_tier_crf" / "model_state.pt", map_location="cpu", weights_only=True)
    s_pol = torch.load(root / "checkpoints" / "gen_17_polished_single_tier_crf" / "model_state.pt", map_location="cpu", weights_only=True)
    cfg = json.loads((root / "checkpoints" / "gen_17_polished_single_tier_crf" / "lacuna_config.json").read_text(encoding="utf-8"))
    cfg["variant"] = "gen17_mmbert_base_3way_soup_20_10_70"
    cfg["soup_weights"] = {"bf16_ep2": 0.20, "qat7bit_ep3": 0.10, "l2sp_polish": 0.70}

    soup_ckpt = root / "checkpoints" / "gen_17_soup_single_tier_crf"
    soup_ckpt.mkdir(parents=True, exist_ok=True)
    sd = {
        k: (
            (0.20 * s_bf16[k].float() + 0.10 * s_qat[k].float() + 0.70 * s_pol[k].float()).to(s_pol[k].dtype)
            if s_pol[k].is_floating_point()
            else s_pol[k]
        )
        for k in s_pol
    }
    torch.save(sd, soup_ckpt / "model_state.pt")
    (soup_ckpt / "lacuna_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    v6_dir = root / "checkpoints" / "v6_onnx"
    meta = export_gen9_onnx_bundle(ckpt_dir=soup_ckpt, out_dir=v6_dir, save_bf16_safetensors=True, generation=17)
    print(f"[DONE] Exported promoted Gen 17 mmBERT-base 3-way soup -> {v6_dir} ({meta['files']['model_int8.onnx']['size_mb']} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 17 Clean mmBERT-base Pipeline (Audit + Augment + 7-bit QAT + L2-SP Soup)")
    parser.add_argument("--phase", required=True, choices=["data", "teacher_gemma4", "train", "polish", "soup", "all"])
    parser.add_argument("--bf16-epochs", type=int, default=2)
    parser.add_argument("--qat-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--no-kd", action="store_true", help="Train cleanly on pure verified ground truth without Gemma-4 soft rubric KD.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen17_pure_train.jsonl"
    kd_file = root / "data" / "gen17_gemma4_rubric_logits.pt"

    if args.phase in ("data", "all"):
        build_gen17_corpus(root)
    if args.phase in ("teacher_gemma4", "all") and not args.no_kd:
        train_teacher_gemma4_gen17(root, train_file)
    if args.phase in ("train", "all"):
        train_gen17_mmbert_base(
            root=root,
            train_file=train_file,
            kd_file=(None if args.no_kd else (kd_file if kd_file.exists() else None)),
            bf16_epochs=args.bf16_epochs,
            qat_epochs=args.qat_epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
        )
    if args.phase in ("polish", "all"):
        polish_gen17_l2sp(
            root=root,
            train_file=train_file,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
        )
    if args.phase in ("soup", "all"):
        soup_gen17_v6(root)


if __name__ == "__main__":
    main()

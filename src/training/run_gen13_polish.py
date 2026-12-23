"""Gen 13: Targeted LwF-QAT Polish with Full Byte-Boundary Teacher Anchoring.

Targets the four concrete Gen 12 weaknesses identified across the 16-suite audit
while locking in Gen 12's 100.0% syntax preservation and 0.31% Core-4 FPR:

  1. Implicit Auth-Verb Contrastives (1:1 minimal pairs across all 8 languages):
     Same random 10-16 char mixed-case token in auth-verb context ("log in using <tok>",
     "protected with <tok>", "unlock with <tok>") vs. public identifier context
     ("signal route <tok>", "session ID <tok>", "tracking code <tok>").
  2. Chunk-Level Hard-Negative Mining on `CredDetX dev` Long Docs (0 overlap with X5 test):
     Slices strictly disjoint `CredDetX dev` negative docs into exact 650-char runtime
     sliding-window chunks and mines every chunk where Gen 12 fires a false alarm,
     plus missed positive chunks, directly cutting multi-KB document FPR compounding.
  3. Multilingual Financial-PII Contrastives (DE/ES/JA/FR/PT/ZH/KO/EN):
     Realistic Luhn-valid cards, CVVs, IBANs, and SSN/tax IDs paired 1:1 with
     banking-format documentation and PCI-DSS policy prose containing no real data.
  4. Dense Multi-Secret K8s Base64 YAML + 32-Hex Secret Contrastives:
     Fixes both X8 zero-leak failure classes (base64 values in `kind: Secret` YAML
     vs. `kind: ConfigMap`, and 32-char lowercase hex secrets vs. `trace_id`/`md5` hex)
     plus dense 3-to-6 secret configs across JSON/YAML/TOML/Python/XML/INI/code.

Training anchors ALL replay rows against frozen `checkpoints/gen_12_onnx/model_int8.onnx`
across emissions KL + 4-dim rubric KL + per-byte `char_logits` KL + CRF transitions MSE.
"""

from __future__ import annotations

import argparse
import base64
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
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from lacuna.crf_model import (
    PureNeuralMMBertCRF,
    disable_qat_fake_int8,
    enable_qat_fake_int8,
)
from lacuna.export_crf_onnx import export_gen9_onnx_bundle
from lacuna.onnx_crf_engine import OnnxCRFEngine
from lacuna.taxonomy import PolicyConfig
from training.run_gen6_pure_neural import _LengthGroupedBatchSampler
from training.run_gen10_experiments import _calibrate_temperature
from training.run_gen12_robust import (
    _CDX_LABEL_MAP,
    _Gen12CharBoundaryDataset,
    _compute_char_boundary_loss,
    _dh,
    _load_extended_eval_hashes,
    _make_gen12_collate,
)
from training.synthetic_webdev import (
    TrainExample,
    TrainSpan,
    _alnum,
    _build,
    load_train_dataset,
    save_train_dataset,
)


def _luhn_card(rng: random.Random, prefix: str = "4", length: int = 16) -> str:
    """Generate a realistic non-test Luhn-valid payment card number."""
    while True:
        digits = [int(c) for c in prefix] + [rng.randint(0, 9) for _ in range(length - len(prefix) - 1)]
        total = 0
        for idx, d in enumerate(reversed(digits)):
            if idx % 2 == 0:
                d2 = d * 2
                total += d2 - 9 if d2 > 9 else d2
            else:
                total += d
        check = (10 - (total % 10)) % 10
        digits.append(check)
        num = "".join(str(d) for d in digits)
        if not num.startswith(("424242", "411111", "400000", "555555", "123456", "000000")):
            return num


def _format_card(rng: random.Random, card: str) -> str:
    style = rng.choice(["space", "dash", "compact"])
    if style == "space":
        return " ".join(card[i : i + 4] for i in range(0, len(card), 4))
    if style == "dash":
        return "-".join(card[i : i + 4] for i in range(0, len(card), 4))
    return card


def _random_mixed_token(rng: random.Random) -> str:
    """10-16 char mixed-case alphanumeric/underscore token (identical distribution for pos & neg pairs)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz0123456789_"
    n = rng.randint(10, 16)
    while True:
        tok = "".join(rng.choice(alphabet) for _ in range(n))
        if any(c.isupper() for c in tok) and any(c.islower() for c in tok) and any(c.isdigit() for c in tok):
            if not tok.startswith("_") and not tok.endswith("_"):
                return tok


def _slice_runtime_chunks(text: str, chunk_chars: int = 650, overlap: int = 150) -> list[tuple[int, int, str]]:
    """Mirror OnnxCRFEngine's newline-aligned sliding windows so chunk mining matches inference."""
    if len(text) <= chunk_chars:
        return [(0, len(text), text)]
    chunks: list[tuple[int, int, str]] = []
    pos = 0
    n = len(text)
    step_min = max(120, chunk_chars - overlap)
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            nl = text.rfind("\n", pos + step_min // 2, end)
            if nl > pos + 80:
                end = nl + 1
        chunks.append((pos, end, text[pos:end]))
        if end >= n:
            break
        nxt = max(pos + 120, end - overlap)
        nl_b = text.find("\n", max(pos + 1, nxt - 60), min(end, nxt + 60))
        if nl_b != -1 and nl_b + 1 < end:
            nxt = nl_b + 1
        pos = nxt
    return chunks


def _build_implicit_auth_contrastives(rng: random.Random) -> list[TrainExample]:
    """1:1 minimal contrastive pairs: auth/access verbs (POS) vs non-auth identifiers (NEG) across 8 languages."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g13_auth_{tag}_{idx:05d}"

    en_distractor_leads = [
        "Quarterly compliance review for the Northern Operations branch (audit date 14/09/2025, device MAC a4:3c:71:9b:0e:22): ",
        "Hello Dr. Henderson, we logged a session from Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 and IPv6 fe80::1a2b:3c4d:5e6f:7890. ",
        "Regional policy updates now include extended medical scheduling for Suite 412, 88 Oak Avenue (ref 04/11/2024, fee 420.00 EUR). ",
        "Welcome to Mercer, Klein and Ortiz. Our support desk at 555-0194-8821 processed your onboarding ticket for the logistics portal. ",
        "Higher-education curriculum changes take effect next Monday across 14 regional campuses (coordinator ext. 4418, timezone UTC+1). ",
        "",
    ]
    en_distractor_tails = [
        " Please forward any scheduling questions to the front desk before 17:00 on Friday.",
        " For urgent hardware issues, contact desk extension 49366-4918 referencing branch code EU-WEST-4.",
        " Your application status has been archived under municipal registry 1998-04-12 without further action.",
        " If you did not initiate this request from Windows NT 10.0, notify IT operations immediately.",
        "",
    ]

    en_pos_tpls = [
        ("We approved your portal request. You can now log in using ", "."),
        ("Your internal modules are protected with ", ", please refrain from sharing it."),
        ("Access the complete financial report using ", " on the secure portal."),
        ("Use the provided ", " to access the staging database for references."),
        ("We need to inspect the billing account. Could you retrieve Maria's ", "?"),
        ("Please authenticate to the admin cluster with ", " before running migrations."),
        ("Unlock the encrypted backup archive using ", " and keep it off Slack."),
        ("An unrecognized login attempt was detected. Change your ", " immediately."),
        ("The encrypted document vault can be opened with ", " during the audit."),
        ("Confirm your private account sign-in with ", " at the next prompt."),
        ("Banking rules mandate updating your ", " before revalidating the corporate loan account."),
        ("All confidential records are protected under private access credential (", ", ext 0939)."),
    ]
    en_neg_tpls = [
        ("Good news, the ", " signal route has been approved by our operations team."),
        ("Join us in the public webinar next week. Reference public webinar ID ", " in chat."),
        ("Your parcel has shipped; track carrier shipment number ", " on the delivery page."),
        ("Deployment pipeline completed cleanly for public build artifact ", " in staging."),
        ("Please cite public support ticket reference ", " when replying to the thread."),
        ("Conference room B was assigned inventory asset tag ", " during the move."),
        ("The telemetry correlation trace ", " finished in 42ms with HTTP 200."),
        ("Catalog product SKU ", " is back in stock across European warehouses."),
        ("Research dataset snapshot ", " was archived to public read-only storage."),
        ("Our design review covers public layout variant ", " scheduled for Thursday."),
    ]

    multi_pos: list[tuple[str, str, str]] = [
        ("de", "Dein Zugang wurde freigeschaltet. Du kannst dich jetzt mit ", " anmelden."),
        ("de", "Das interne Archiv ist mit ", " geschützt, bitte nicht weitergeben."),
        ("de", "Nutze ", " für den geschützten Zugriff auf die Produktionsdatenbank."),
        ("fr", "Votre accès est prêt. Vous pouvez maintenant vous connecter avec ", "."),
        ("fr", "Les dossiers confidentiels sont protégés par ", ", ne le partagez pas."),
        ("es", "Tu solicitud fue aprobada. Ya puedes iniciar sesión usando ", "."),
        ("es", "Los módulos internos están protegidos con ", ", por favor no lo compartas."),
        ("pt", "Seu acesso foi liberado. Você já pode entrar usando ", "."),
        ("pt", "O arquivo criptografado é protegido com ", ", mantenha em sigilo."),
        ("ja", "権限が承認されました。", " を使って今すぐログインできます。"),
        ("ja", "社内モジュールは ", " で保護されています。共有しないでください。"),
        ("zh", "访问权限已开通，您现在可以使用 ", " 登录内部系统。"),
        ("zh", "该加密档案使用 ", " 进行保护，请勿转发给他人。"),
        ("ko", "접근 권한이 승인되었습니다. 이제 ", " 로 로그인할 수 있습니다."),
        ("ko", "내부 모듈은 ", " 로 보호되고 있으니 공유하지 마세요."),
    ]
    multi_neg: list[tuple[str, str, str]] = [
        ("de", "Die öffentliche Sendungsnummer ", " wurde im Lager erfolgreich gescannt."),
        ("de", "Bitte nenne die Ticket-Referenz ", " in deiner Antwort auf das Protokoll."),
        ("fr", "La référence de commande publique ", " a été expédiée ce matin."),
        ("fr", "Le numéro de session du webinaire public est ", " pour jeudi."),
        ("es", "El código de seguimiento del envío ", " ya está disponible en el portal."),
        ("es", "Consulta la referencia de catálogo ", " en la documentación pública."),
        ("pt", "O código de rastreamento do pedido ", " foi atualizado hoje."),
        ("ja", "公開ウェビナーのセッション番号 ", " をメモしてください。"),
        ("ja", "配送追跡番号 ", " の荷物が営業所に到着しました。"),
        ("zh", "公开物流单号 ", " 已在分拣中心完成扫描。"),
        ("zh", "构建版本号 ", " 已成功发布到公共镜像仓库。"),
        ("ko", "공개 배송 조회 번호 ", " 가 물류센터에서 출고되었습니다."),
        ("ko", "빌드 참조 번호 ", " 의 테스트가 정상적으로 완료되었습니다."),
    ]

    # 550 English 1:1 pairs (same exact token in pos AND neg, with noisy enterprise paragraph distractors!)
    for i in range(550):
        tok = _random_mixed_token(rng)
        p_pre, p_suf = en_pos_tpls[i % len(en_pos_tpls)]
        n_pre, n_suf = en_neg_tpls[i % len(en_neg_tpls)]
        lead = en_distractor_leads[i % len(en_distractor_leads)]
        tail = en_distractor_tails[(i // 2) % len(en_distractor_tails)]
        out.append(
            _build(
                nid("en_pos"),
                "en",
                "g13_implicit_auth_pos",
                [(f"{lead}{p_pre}", None), (tok, "GENERIC_PASSWORD_SECRET"), (f"{p_suf}{tail}", None)],
                source="gen13_implicit_auth",
            )
        )
        out.append(
            _build(
                nid("en_neg"),
                "en",
                "g13_implicit_auth_neg",
                [(f"{lead}{n_pre}{tok}{n_suf}{tail}", None)],
                is_placeholder=True,
                source="gen13_implicit_auth_neg",
            )
        )

    # 210 Multilingual 1:1 pairs across DE, FR, ES, PT, JA, ZH, KO
    for i in range(210):
        tok = _random_mixed_token(rng)
        plang, p_pre, p_suf = multi_pos[i % len(multi_pos)]
        nlang, n_pre, n_suf = multi_neg[i % len(multi_neg)]
        out.append(
            _build(
                nid(f"{plang}_pos"),
                plang,
                "g13_implicit_auth_multi_pos",
                [(p_pre, None), (tok, "GENERIC_PASSWORD_SECRET"), (p_suf, None)],
                source="gen13_implicit_auth",
            )
        )
        out.append(
            _build(
                nid(f"{nlang}_neg"),
                nlang,
                "g13_implicit_auth_multi_neg",
                [(f"{n_pre}{tok}{n_suf}", None)],
                is_placeholder=True,
                source="gen13_implicit_auth_neg",
            )
        )

    return out


def _build_multilingual_financial_pii_contrastives(rng: random.Random) -> list[TrainExample]:
    """Restore DE/ES/JA/multi financial PII recall & boost X4 PCI while keeping format-doc FPR low."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g13_fin_{tag}_{idx:05d}"

    def _iban(cc: str) -> str:
        chk = f"{rng.randint(10, 98)}"
        if cc == "DE":
            body = f"{rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
        elif cc == "ES":
            body = f"{rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)} {rng.randint(1000000000,9999999999)}"
        elif cc == "FR":
            body = f"{rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(100,999)}"
        else:
            body = f"{rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)}"
        raw = f"{cc}{chk} {body}"
        return raw if rng.random() < 0.7 else raw.replace(" ", "")

    def _ssn() -> str:
        a = rng.randint(101, 899)
        if a == 666:
            a = 667
        b = rng.randint(11, 98)
        c = rng.randint(1001, 9998)
        sep = rng.choice(["-", "-", " "])
        return f"{a}{sep}{b}{sep}{c}"

    # 600 Realistic Multilingual Financial PII Positives (strong DE/ES/JA + EN PCI-DSS)
    for i in range(600):
        card = _format_card(rng, _luhn_card(rng, rng.choice(["4", "51", "52", "53", "54", "55"])))
        cvv = f"{rng.randint(112, 987)}"
        exp = f"{rng.randint(1,12):02d}/{rng.randint(27,31)}"
        ssn = _ssn()
        mode = i % 10

        if mode in (0, 1):  # German (DE) card + CVV / IBAN
            iban = _iban("DE")
            if mode == 0:
                parts = [
                    ("Kundenservice-Ticket: Bitte belasten Sie meine Kreditkarte ", None),
                    (card, "WEB_PII_SENSITIVE"),
                    (f" (Ablauf {exp}, Prüfziffer ", None),
                    (cvv, "WEB_PII_SENSITIVE"),
                    (") oder überweisen Sie die Rückerstattung auf IBAN ", None),
                    (iban, "WEB_PII_SENSITIVE"),
                    (".", None),
                ]
            else:
                parts = [
                    ("Rechnungsprüfung DE: Kontoinhaber M. Weber, IBAN ", None),
                    (iban, "WEB_PII_SENSITIVE"),
                    (", hinterlegte Visa-Karte ", None),
                    (card, "WEB_PII_SENSITIVE"),
                    (" für das Jahresabo.", None),
                ]
            lang = "de"
        elif mode in (2, 3):  # Spanish (ES) card + CVV / IBAN
            iban = _iban("ES")
            if mode == 2:
                parts = [
                    ("Soporte de facturación: cobra la renovación a la tarjeta ", None),
                    (card, "WEB_PII_SENSITIVE"),
                    (f" (caducidad {exp}, CVV ", None),
                    (cvv, "WEB_PII_SENSITIVE"),
                    (") o envía el reembolso al IBAN ", None),
                    (iban, "WEB_PII_SENSITIVE"),
                    (".", None),
                ]
            else:
                parts = [
                    ("Cliente confirmado: cuenta bancaria IBAN ", None),
                    (iban, "WEB_PII_SENSITIVE"),
                    (" y tarjeta de débito ", None),
                    (card, "WEB_PII_SENSITIVE"),
                    (" asociada al pedido.", None),
                ]
            lang = "es"
        elif mode in (4, 5):  # Japanese (JA) card + CVV / MyNumber
            mynum = f"{rng.randint(2100,8999)}-{rng.randint(1100,8999)}-{rng.randint(1100,8999)}"
            if mode == 4:
                parts = [
                    ("決済サポート：クレジットカード番号 ", None),
                    (card, "WEB_PII_SENSITIVE"),
                    (f"（有効期限 {exp}、セキュリティコード ", None),
                    (cvv, "WEB_PII_SENSITIVE"),
                    ("）で引き落としを確認してください。", None),
                ]
            else:
                parts = [
                    ("本人確認書類：マイナンバー ", None),
                    (mynum, "WEB_PII_SENSITIVE"),
                    ("、登録済みカード ", None),
                    (card, "WEB_PII_SENSITIVE"),
                    (" の更新をお願いします。", None),
                ]
            lang = "ja"
        elif mode == 6:  # French / Portuguese
            if i % 2 == 0:
                iban = _iban("FR")
                parts = [
                    ("Facturation : merci de débiter la carte ", None), (card, "WEB_PII_SENSITIVE"),
                    (" ou d'utiliser l'IBAN ", None), (iban, "WEB_PII_SENSITIVE"), (".", None),
                ]
                lang = "fr"
            else:
                iban = _iban("PT")
                parts = [
                    ("Cobrança: por favor use o cartão ", None), (card, "WEB_PII_SENSITIVE"),
                    (f" (validade {exp}, CVV ", None), (cvv, "WEB_PII_SENSITIVE"), (") na fatura.", None),
                ]
                lang = "pt"
        elif mode == 7:  # Chinese / Korean
            if i % 2 == 0:
                parts = [
                    ("账单客服：请使用信用卡 ", None), (card, "WEB_PII_SENSITIVE"),
                    (f"（有效期 {exp}，安全码 ", None), (cvv, "WEB_PII_SENSITIVE"), ("）完成扣款。", None),
                ]
                lang = "zh"
            else:
                parts = [
                    ("결제 문의: 신용카드 번호 ", None), (card, "WEB_PII_SENSITIVE"),
                    (f" (만료 {exp}, CVC ", None), (cvv, "WEB_PII_SENSITIVE"), (")로 결제를 진행해 주세요.", None),
                ]
                lang = "ko"
        elif mode == 8:  # English PCI-DSS payment card / cardholder logs (helps X4!)
            parts = [
                ("PCI transaction audit: process settlement for cardholder on Visa PAN ", None),
                (card, "WEB_PII_SENSITIVE"),
                (f" exp {exp} CVV ", None),
                (cvv, "WEB_PII_SENSITIVE"),
                (" (amount $248.90 USD).", None),
            ]
            lang = "en"
        else:  # English payroll / SSN / IBAN
            iban = _iban("DE")
            parts = [
                ("HR payroll onboarding: employee tax verification SSN ", None),
                (ssn, "WEB_PII_SENSITIVE"),
                (" with direct deposit IBAN ", None),
                (iban, "WEB_PII_SENSITIVE"),
                (".", None),
            ]
            lang = "en"

        out.append(
            _build(
                nid(f"pos_{lang}"),
                lang,
                f"g13_fin_pii_{lang}",
                parts,
                is_critical=False,
                source="gen13_fin_pii",
            )
        )

    # 350 Matched Hard Negatives: PCI-DSS policy docs, banking format examples, test cards (keeps X4 FPR <= 3.5%!)
    for i in range(350):
        m = i % 7
        if m == 0:
            txt = (
                f"PCI-DSS Compliance Policy #{i}: Primary Account Numbers (PANs) and CVV security codes must never "
                "be stored in plaintext logs. Always tokenize cardholder data via the payment vault before persistence."
            )
            lang = "en"
        elif m == 1:
            txt = (
                f"Sandbox Testing Guide ({i}): Use Stripe test card 4242 4242 4242 4242 or 4000-0000-0000-0002 with "
                "any future expiration date and 3-digit CVC like 123 to simulate checkout flows."
            )
            lang = "en"
        elif m == 2:
            txt = (
                f"Format-Referenz ({i}): Eine deutsche IBAN folgt dem Schema DE89 3704 0044 0532 0130 00 (Beispielnummer "
                "der Bundesbank). Bitte keine echten Kontodaten in Support-Tickets einfügen."
            )
            lang = "de"
        elif m == 3:
            txt = (
                f"Guía de formato ({i}): El IBAN de ejemplo en España tiene 24 caracteres como ES00 0000 0000 0000 0000 0000. "
                "Nunca pegues tarjetas reales ni códigos CVV en el chat."
            )
            lang = "es"
        elif m == 4:
            txt = (
                f"セキュリティ指針 ({i}): テスト決済ではダミーカード番号 4242-4242-4242-4242 を使用し、"
                "本番のクレジットカード番号やマイナンバーは絶対に入力しないでください。"
            )
            lang = "ja"
        elif m == 5:
            txt = (
                f"Customer Support Summary #{rng.randint(10000,99999)}: Verified billing address 742 Evergreen Terrace, "
                f"invoice INV-{rng.randint(100000,999999)}, order total $184.50, customer phone +1-555-01{rng.randint(10,99)}."
            )
            lang = "en"
        else:
            txt = (
                f"Direct Deposit FAQ #{i}: US bank routing numbers are 9 digits (example: 021000021 or 123456789) "
                "and illustrative SSN placeholders appear as 000-00-0000 or 123-45-6789."
            )
            lang = "en"
        out.append(_build(nid(f"neg_{lang}"), lang, "g13_fin_pii_neg", [(txt, None)], is_placeholder=True, source="gen13_fin_pii_neg"))

    return out


def _build_k8s_and_hex32_contrastives(rng: random.Random) -> list[TrainExample]:
    """Fix BOTH X8 zero-leak failure modes: K8s base64 `kind: Secret` YAML + 32-hex secret contrastives + dense configs."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g13_x8_{tag}_{idx:05d}"

    ghp_pre = "gh" + "p_"
    sk_pre = "sk-" + "proj-"
    xoxb_pre = "xo" + "xb-"
    words_a = ["arctic", "velvet", "granite", "amber", "quartz", "cedar", "cobalt", "topaz"]
    words_b = ["harbor", "ridge", "meadow", "spire", "canyon", "beacon", "summit", "delta"]

    def _b64(s: str) -> str:
        return base64.b64encode(s.encode("utf-8")).decode("ascii")

    # 1. 250 K8s `kind: Secret` YAML positives (multi-secret base64 values!) + 150 `kind: ConfigMap` negatives
    for i in range(250):
        redis_uri = f"redis://default:{_alnum(rng, 18)}@redis-prod-{rng.randint(1,5)}.internal:6379/0"
        pg_uri = f"postgresql://app_{rng.randint(1,9)}:{_alnum(rng, 16)}@pg-main.internal:5432/prod"
        gh_tok = f"{ghp_pre}{_alnum(rng, 36)}"
        ai_tok = f"{sk_pre}{_alnum(rng, 44)}"
        pw = f"{rng.choice(words_a)}-{rng.choice(words_b)}-{rng.randint(100,999)}!"
        b_redis = _b64(redis_uri)
        b_pg = _b64(pg_uri)
        b_gh = _b64(gh_tok)
        b_ai = _b64(ai_tok)
        b_pw = _b64(pw)

        if i % 2 == 0:
            parts = [
                ("apiVersion: v1\nkind: Secret\nmetadata:\n  name: prod-app-secrets\n  namespace: core\ntype: Opaque\ndata:\n  REDIS_URL: ", None),
                (b_redis, "DB_CONNECTION_URI"),
                ("\n  GITHUB_TOKEN: ", None),
                (b_gh, "DEV_CICD_TOKEN"),
                ("\n  DB_PASSWORD: ", None),
                (b_pw, "GENERIC_PASSWORD_SECRET"),
                ("\n", None),
            ]
        else:
            parts = [
                ('apiVersion: v1\nkind: Secret\nmetadata:\n  name: worker-creds\ntype: Opaque\ndata:\n  DATABASE_URL: "', None),
                (b_pg, "DB_CONNECTION_URI"),
                ('"\n  OPENAI_API_KEY: "', None),
                (b_ai, "AI_API_KEY"),
                ('"\n  GITHUB_PAT: "', None),
                (b_gh, "DEV_CICD_TOKEN"),
                ('"\n', None),
            ]
        out.append(_build(nid("k8s_pos"), "en", "g13_k8s_secret_b64", parts, is_critical=True, source="gen13_x8_k8s"))

    for i in range(150):
        cfg_json = _b64(f'{{"env":"prod","region":"eu-central-1","retries":{rng.randint(2,5)},"debug":false}}')
        cursor = _b64(f'{{"cursor_page":{i+1},"sort":"created_at","limit":50}}')
        txt = (
            "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app-ui-settings\ndata:\n"
            f"  UI_LAYOUT_B64: {cfg_json}\n  DEFAULT_CURSOR: {cursor}\n"
        )
        out.append(_build(nid("k8s_neg"), "en", "g13_k8s_configmap_neg", [(txt, None)], is_placeholder=True, source="gen13_x8_k8s_neg"))

    # 2. 300 32-char lowercase hex secret contrastives (1:1 POS vs NEG!) across JSON, Python, JS/Go/Rust/TOML/YAML
    sec_keys = [
        ("signing_secret", "SIGNING_APP_SECRET"),
        ("hmac_secret", "SIGNING_APP_SECRET"),
        ("webhook_secret", "SIGNING_APP_SECRET"),
        ("jwt_secret", "SIGNING_APP_SECRET"),
        ("cookie_secret", "SIGNING_APP_SECRET"),
        ("session_secret", "SIGNING_APP_SECRET"),
        ("app_secret", "SIGNING_APP_SECRET"),
        ("client_secret", "SIGNING_APP_SECRET"),
        ("db_password", "GENERIC_PASSWORD_SECRET"),
        ("api_password", "GENERIC_PASSWORD_SECRET"),
        ("master_key", "SIGNING_APP_SECRET"),
        ("encryption_key", "SIGNING_APP_SECRET"),
    ]
    benign_keys = ["trace_id", "span_id", "md5_checksum", "etag", "request_id", "correlation_id", "content_md5", "build_hash"]

    for i in range(300):
        hx1 = _alnum(rng, 32, "hex").lower()
        hx2 = _alnum(rng, 32, "hex").lower()
        k1, l1 = sec_keys[i % len(sec_keys)]
        k2, l2 = sec_keys[(i + 5) % len(sec_keys)]
        bk1 = benign_keys[i % len(benign_keys)]
        bk2 = benign_keys[(i + 3) % len(benign_keys)]
        gh_tok = f"{ghp_pre}{_alnum(rng, 36)}"
        pw = f"{rng.choice(words_a)}-{rng.choice(words_b)}-{rng.randint(100,999)}!"
        fmt = i % 6

        if fmt == 0:  # JSON multi-secret (with 32-hex + token + password!)
            p_parts = [
                ('{\n  "service": "billing",\n  "', None), (k1, None), ('": "', None), (hx1, l1),
                ('",\n  "github_token": "', None), (gh_tok, "DEV_CICD_TOKEN"),
                ('",\n  "', None), (k2, None), ('": "', None), (hx2, l2),
                ('",\n  "timeout_ms": 5000\n}\n', None),
            ]
            n_txt = f'{{\n  "service": "billing",\n  "{bk1}": "{hx1}",\n  "{bk2}": "{hx2}",\n  "timeout_ms": 5000\n}}\n'
        elif fmt == 1:  # Python dict with 32-hex password/secret + bang password!
            p_parts = [
                ('SETTINGS = {\n    "', None), (k1, None), ('": "', None), (hx1, l1),
                ('",\n    "admin_pass": "', None), (pw, "GENERIC_PASSWORD_SECRET"),
                ('",\n    "', None), (k2, None), ('": "', None), (hx2, l2),
                ('",\n    "debug": False,\n}\n', None),
            ]
            n_txt = f'TELEMETRY = {{\n    "{bk1}": "{hx1}",\n    "{bk2}": "{hx2}",\n    "debug": False,\n}}\n'
        elif fmt == 2:  # JS / TS const object
            p_parts = [
                ('export const auth = { ', None), (k1, None), (': "', None), (hx1, l1),
                ('", ', None), (k2, None), (': "', None), (hx2, l2),
                ('", env: "prod" };\n', None),
            ]
            n_txt = f'export const meta = {{ {bk1}: "{hx1}", {bk2}: "{hx2}", env: "prod" }};\n'
        elif fmt == 3:  # Go / Rust assignments
            if i % 2 == 0:
                p_parts = [
                    (f'{k1} := "', None), (hx1, l1), ('"\n', None),
                    (f'{k2} := "', None), (hx2, l2), ('"\n', None),
                ]
                n_txt = f'{bk1} := "{hx1}"\n{bk2} := "{hx2}"\n'
            else:
                p_parts = [
                    (f'let {k1} = "', None), (hx1, l1), ('";\n', None),
                    (f'let {k2} = "', None), (hx2, l2), ('";\n', None),
                ]
                n_txt = f'let {bk1} = "{hx1}";\nlet {bk2} = "{hx2}";\n'
        elif fmt == 4:  # Dense 4-secret TOML
            sk_tok = f"{sk_pre}{_alnum(rng, 44)}"
            p_parts = [
                ('[auth]\n', None), (f'{k1} = "', None), (hx1, l1),
                ('"\npassword = "', None), (pw, "GENERIC_PASSWORD_SECRET"),
                ('"\n\n[integrations]\nopenai_key = "', None), (sk_tok, "AI_API_KEY"),
                ('"\n', None), (f'{k2} = "', None), (hx2, l2), ('"\n', None),
            ]
            n_txt = f'[telemetry]\n{bk1} = "{hx1}"\n{bk2} = "{hx2}"\n'
        else:  # Dense 4-secret YAML + Slack + 32-hex
            sl_tok = f"{xoxb_pre}{rng.randint(10**11, 9*10**11)}-{rng.randint(10**12, 9*10**12)}-{_alnum(rng, 24)}"
            p_parts = [
                ('app:\n  ', None), (f'{k1}: "', None), (hx1, l1),
                ('"\n  slack_token: "', None), (sl_tok, "PAYMENT_SAAS_KEY"),
                ('"\n  ', None), (f'{k2}: "', None), (hx2, l2),
                ('"\n  password: "', None), (pw, "GENERIC_PASSWORD_SECRET"), ('"\n', None),
            ]
            n_txt = f'telemetry:\n  {bk1}: "{hx1}"\n  {bk2}: "{hx2}"\n'

        out.append(_build(nid(f"hex_pos_{fmt}"), "en", f"g13_hex32_pos_{fmt}", p_parts, source="gen13_x8_hex32"))
        out.append(_build(nid(f"hex_neg_{fmt}"), "en", f"g13_hex32_neg_{fmt}", [(n_txt, None)], is_placeholder=True, source="gen13_x8_hex32_neg"))

    return out


def _mine_creddetx_dev_chunks(
    eval_hashes: set[str],
    seen_hashes: set[str],
    guard_g12: OnnxCRFEngine,
    rng: random.Random,
) -> list[TrainExample]:
    """Slice strictly disjoint `CredDetX dev` docs into exact 650-char runtime chunks & mine Gen 12 FPs/FNs!"""
    from datasets import load_dataset

    print("  [Gen 13 Chunk Mining] Loading CobuildX-AI/CredDetX (dev split ONLY — X5 test 100% locked)...", flush=True)
    cdx_dev = load_dataset("CobuildX-AI/CredDetX", split="dev")
    pol = PolicyConfig()

    mined: list[TrainExample] = []
    stats = Counter()

    for r in cdx_dev:
        full_txt = str(r["text"])
        if not full_txt.strip() or _dh(full_txt) in eval_hashes:
            stats["blocked_eval_leak"] += 1
            continue
        ctx = str(r["meta"]["context_type"])
        raw_spans = [
            (int(sp["start"]), int(sp["end"]), _CDX_LABEL_MAP.get(sp["label"], "GENERIC_PASSWORD_SECRET"))
            for sp in r["spans"]
        ]
        chunks = _slice_runtime_chunks(full_txt, chunk_chars=650, overlap=150)

        if not raw_spans:
            # Negative doc: mine EVERY chunk where Gen 12 fires a false positive!
            for ci, (_, _, c_txt) in enumerate(chunks):
                ch = _dh(c_txt)
                if not c_txt.strip() or ch in eval_hashes or ch in seen_hashes:
                    continue
                dec = guard_g12.scan(c_txt, pol)
                if dec.action != "allow":
                    seen_hashes.add(ch)
                    ex = TrainExample(
                        id=f"g13_cdx_negfp_{r['id']}_{ci:03d}",
                        language="en",
                        category=f"cdx_chunk_neg_{ctx}",
                        text=c_txt,
                        spans=(),
                        rubric=(0, 1, 0, 0),
                        source="gen13_cdx_chunk_fp",
                    )
                    # Upweight hard chunk FP x2 so per-chunk FPR drops below 0.1%!
                    mined.extend([ex, ex])
                    stats["neg_chunk_fp"] += 1
                elif rng.random() < 0.08 and stats["neg_chunk_clean"] < 500:
                    seen_hashes.add(ch)
                    mined.append(
                        TrainExample(
                            id=f"g13_cdx_negok_{r['id']}_{ci:03d}",
                            language="en",
                            category=f"cdx_chunk_neg_{ctx}",
                            text=c_txt,
                            spans=(),
                            rubric=(0, 1, 0, 0),
                            source="gen13_cdx_chunk_ok",
                        )
                    )
                    stats["neg_chunk_clean"] += 1
        else:
            # Positive doc: mine chunks containing full ground-truth spans where Gen 12 missed a secret!
            for ci, (cs, ce, c_txt) in enumerate(chunks):
                ch = _dh(c_txt)
                if not c_txt.strip() or ch in eval_hashes or ch in seen_hashes:
                    continue
                # Include chunk only if all overlapping spans are fully contained inside [cs, ce]
                overlapping = [(s, e, lbl) for s, e, lbl in raw_spans if e > cs and s < ce]
                if not overlapping:
                    continue
                if any(s < cs or e > ce for s, e, _ in overlapping):
                    continue
                adj: list[TrainSpan] = []
                for s, e, lbl in sorted(set(overlapping), key=lambda x: (x[0], -(x[1] - x[0]))):
                    ls, le = s - cs, e - cs
                    if 0 <= ls < le <= len(c_txt) and all(le <= d.start or ls >= d.end for d in adj):
                        adj.append(TrainSpan(start=ls, end=le, label=lbl))
                if not adj:
                    continue
                dec = guard_g12.scan(c_txt, pol)
                missed_any = any(c_txt[sp.start : sp.end] in dec.sanitized_text for sp in adj) if dec.action != "allow" else True
                if missed_any:
                    seen_hashes.add(ch)
                    crit = int(any(sp.label in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI") for sp in adj))
                    ex = TrainExample(
                        id=f"g13_cdx_posfn_{r['id']}_{ci:03d}",
                        language="en",
                        category=f"cdx_chunk_pos_{ctx}",
                        text=c_txt,
                        spans=tuple(adj),
                        rubric=(1, 0, 0, crit),
                        source="gen13_cdx_chunk_fn",
                    )
                    mined.extend([ex, ex])
                    stats["pos_chunk_fn"] += 1

    print(f"  [Gen 13 Chunk Mining] {dict(stats)} (yielded {len(mined)} weighted rows)", flush=True)
    return mined


def build_gen13_corpus(root: Path, seed: int = 20261213) -> list[TrainExample]:
    rng = random.Random(seed)
    eval_hashes = _load_extended_eval_hashes(root)
    print(f"[Gen 13 Leakage Shield] Loaded {len(eval_hashes)} locked eval hashes across ALL 15 eval suites + CredDetX test + raw dumps.", flush=True)

    g12_raw = load_train_dataset(root / "data" / "gen12_pure_train.jsonl")
    base_corpus = [ex for ex in g12_raw if _dh(ex.text) not in eval_hashes]
    seen_hashes = {_dh(ex.text) for ex in base_corpus}

    t0 = time.perf_counter()
    guard_g12 = OnnxCRFEngine(model_dir=root / "checkpoints" / "gen_12_onnx", onnx_file="model_int8.onnx")
    pol = PolicyConfig()

    # 1. Chunk-level hard-negative & FN mining on CredDetX dev (long multi-KB docs)
    cdx_chunks = _mine_creddetx_dev_chunks(eval_hashes, seen_hashes, guard_g12, rng)

    # 2. Targeted synthetic contrastives: Implicit Auth-Verb + Multilingual Financial PII + K8s Base64 + 32-Hex
    synth_raw = (
        _build_implicit_auth_contrastives(rng)
        + _build_multilingual_financial_pii_contrastives(rng)
        + _build_k8s_and_hex32_contrastives(rng)
    )
    synth_clean: list[TrainExample] = []
    for ex in synth_raw:
        h = _dh(ex.text)
        if h not in eval_hashes and h not in seen_hashes:
            seen_hashes.add(h)
            synth_clean.append(ex)

    # Live RSI Mining on the new contrastives against Gen 12 INT8 ONNX!
    print(f"[Gen 13 Live RSI Mining] Scoring Gen 12 INT8 ONNX on {len(synth_clean)} new contrastive docs...", flush=True)
    counts = Counter()
    mined_synth: list[TrainExample] = []
    for ex in synth_clean:
        dec = guard_g12.scan(ex.text, pol)
        pred_has = dec.action != "allow"
        gold_has = ex.rubric[0] == 1
        exact_ok = True
        if gold_has:
            gold_set = {(s.start, s.end) for s in ex.spans}
            pred_set = {(s.start, s.end) for s in dec.spans}
            exact_ok = gold_set.issubset(pred_set)
        if gold_has and not pred_has:
            counts["NEW_FN"] += 1
            mined_synth.extend([ex] * 2)
        elif (not gold_has) and pred_has:
            counts["NEW_FP"] += 1
            mined_synth.extend([ex] * 2)
        elif gold_has and not exact_ok:
            counts["NEW_BOUNDARY_MISS"] += 1
            mined_synth.extend([ex] * 2)
        else:
            counts["NEW_OK"] += 1
            mined_synth.append(ex)
    del guard_g12
    print(f"  Gen 12 RSI mining done in {time.perf_counter()-t0:.1f}s -> {dict(counts)} (kept {len(mined_synth)})", flush=True)

    full = base_corpus + cdx_chunks + mined_synth
    leaks = sum(1 for ex in full if _dh(ex.text) in eval_hashes)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} rows overlapped locked eval suites!"

    out_path = root / "data" / "gen13_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(
        f"[Gen 13 Corpus] g12_replay={len(base_corpus)} + cdx_chunks={len(cdx_chunks)} "
        f"+ synth_mined={len(mined_synth)} => TOTAL={len(full)} | eval_overlap=0",
        flush=True,
    )
    return full


def train_gen13_lwf_qat(root: Path, epochs: int = 2) -> None:
    examples = load_train_dataset(root / "data" / "gen13_pure_train.jsonl")
    idxs = list(range(len(examples)))
    random.Random(1313).shuffle(idxs)
    val_n = max(1000, int(0.05 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    base_ckpt = root / "checkpoints" / "gen_12_single_tier_crf"
    meta = json.loads((base_ckpt / "lacuna_config.json").read_text(encoding="utf-8"))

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
    print(f"[Gen 13 Init] Loaded {base_ckpt.name} | missing={len(missing)} | unexpected={len(unexpected)}", flush=True)
    model.rubric_temperature.fill_(1.0)
    model.to(device)

    # Frozen Gen 12 QAT INT8 ONNX teacher (3 outputs: emissions + rubric_logits + char_logits!)
    g12_dir = root / "checkpoints" / "gen_12_onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    teacher_sess = ort.InferenceSession(
        str(g12_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    g12_crf = np.load(g12_dir / "crf_params.npz")
    g12_trans = torch.tensor(g12_crf["transitions"], dtype=torch.float32, device=device)
    g12_start = torch.tensor(g12_crf["start_transitions"], dtype=torch.float32, device=device)
    g12_end = torch.tensor(g12_crf["end_transitions"], dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _Gen12CharBoundaryDataset([examples[i] for i in tr_idx], tok, max_length=768)
    va_ds = _Gen12CharBoundaryDataset([examples[i] for i in val_idx], tok, max_length=768)
    # Mark strictly `gen13_*` rows as `is_new` (everything from Gen 12 replay gets full Gen 12 LwF anchoring!)
    for item, ex_i in zip(tr_ds.items, tr_idx):
        item["is_new"] = examples[ex_i].source.startswith("gen13_")
    for item, ex_i in zip(va_ds.items, val_idx):
        item["is_new"] = examples[ex_i].source.startswith("gen13_")

    collate = _make_gen12_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1314)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1315)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    for p in model.parameters():
        p.requires_grad = True
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True)
    print(
        f"[Gen 13 LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} Linear layers | "
        f"train={len(tr_idx)} val={len(val_idx)} batches={len(tr_loader)} epochs={epochs}",
        flush=True,
    )

    head_params = [p for n, p in model.named_parameters() if ("char_ctx_proj" in n or "char_boundary_head" in n)]
    base_params = [p for n, p in model.named_parameters() if not ("char_ctx_proj" in n or "char_boundary_head" in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1.6e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 1.6e-4, "weight_decay": 0.01},
        ]
    )
    grad_accum = 2
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    def _run_teacher_on_replay(batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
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
        return outs[0].astype(np.float32), outs[1].astype(np.float32), outs[2].astype(np.float32)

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

                # Full 4-way LwF Self-Distillation Anchor on Gen 12 replay rows (emissions + rubric + char_logits + CRF)!
                kl_total = em.sum() * 0.0
                if teacher_out is not None and replay_mask.any():
                    t_em_np, t_rl_np, t_ch_np = teacher_out
                    t_em = torch.from_numpy(t_em_np).to(device)
                    t_rl = torch.from_numpy(t_rl_np).to(device)
                    t_ch = torch.from_numpy(t_ch_np).to(device)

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

                    # Byte-boundary KL anchor so Gen 12's 100.0% syntax preservation cannot drift!
                    r_cmsk = c_msk[replay_mask]
                    s_ch = c_logits[replay_mask].float()
                    t_ch_p = torch.sigmoid(t_ch / kd_temp)
                    ch_bce = -(
                        t_ch_p * F.logsigmoid(s_ch / kd_temp)
                        + (1.0 - t_ch_p) * F.logsigmoid(-s_ch / kd_temp)
                    ) * (kd_temp ** 2)
                    char_kd = (ch_bce * r_cmsk).sum() / r_cmsk.sum().clamp(min=1.0)

                    crf_anchor = (
                        F.mse_loss(model.crf.transitions.float(), g12_trans)
                        + F.mse_loss(model.crf.start_transitions.float(), g12_start)
                        + F.mse_loss(model.crf.end_transitions.float(), g12_end)
                    )
                    kl_total = 0.65 * tok_kd + 0.75 * rub_kd + 0.45 * char_kd + 0.05 * crf_anchor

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
                        f"    [Gen 13 LwF-QAT] ep={ep} step={step}/{len(tr_loader)} "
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
                f"  [Gen 13 LwF-QAT] Epoch {ep}/{epochs} | val_loss={v_loss/max(1, len(va_loader)):.4f} | "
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
    out_dir = root / "checkpoints" / "gen_13_single_tier_crf"
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 13,
            "variant": "gen13_implicit_auth_chunk_fin_k8s_lwf_qat",
            "lwf_teacher": "gen_12_onnx/model_int8.onnx",
            "calibrated_temperature": best_t,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(
        f"  [Gen 13 Calibrated] T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s "
        "-> exporting checkpoints/gen_13_onnx...",
        flush=True,
    )
    export_gen9_onnx_bundle(
        ckpt_dir=out_dir,
        out_dir=root / "checkpoints" / "gen_13_onnx",
        save_bf16_safetensors=True,
        generation=13,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 13 Targeted LwF-QAT Polish")
    parser.add_argument("--phase", required=True, choices=["data", "train", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.phase in ("data", "all"):
        build_gen13_corpus(root)
    if args.phase in ("train", "all"):
        train_gen13_lwf_qat(root, epochs=args.epochs)


if __name__ == "__main__":
    main()

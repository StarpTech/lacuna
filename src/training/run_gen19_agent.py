"""Gen 19 (Model v10 / mmBERT-base): AI Agent Pre-Inference Hardening (4-Way LwF-QAT + L2-SP Soup).

Targets the verified weak spots of Model v9 on real AI agent traffic (prompts + tool outputs)
while preserving 100% of v9's accuracy across all 19 locked zero-leakage benchmarks:
  - Family A: Noisy multi-window docs (minified JS/webpack, TLS logs, lockfiles, K8s YAML)
              contrasted 1:1 with buried secrets — eliminates 0-span rubric drift & minified-JS FPs.
  - Family B: Public vendor/resource IDs across 8 languages (`OAUTH_CLIENT_ID`, Stripe `pi_`,
              `prj_`, `chatcmpl-`, `req_`, `WALLET_ADDRESS`, `TX_HASH`, VINs, doc placeholder JWTs)
              contrasted 1:1 with live credentials.
  - Family C: Prompt phrasing traps (`password for <email/user>`, Wi-Fi `<MAC>`, `<IP>`,
              negated password advice / DOB / excluded digits) contrasted 1:1 with real passwords.
  - Family D: Hardened Bash `$ <cmd>` disambiguation (`git branch --show-current`, `hostname`,
              `jq .request_id`, `uuidgen`, `shasum`, `kubectl`, `aws sts get-caller-identity` vs
              `printenv`, `op read`, `vault kv get`, `cat .env`, `kubectl get secret`).
  - Family E: `Read` line-number gutters (`  42→...`, ` 120| ...`), `Grep` (`file:line:...`),
              `git diff` (`+`/`-`), and JSON-escaped MCP tool outputs.
  - Family F: High-value recall edges contrasted 1:1:
              (1) Headerless Base64 PKCS#12/PFX private-key bundles (`MIIJ...` / `MIIK...`) vs benign assets
              (2) Shell `${VAR:-hardcoded_secret}` fallbacks vs `${VAR:-info}` / `${VAR:-changeme}`
              (3) Secret URL query params (`?k=`, `?access_token=`, `?api_key=`) vs benign `?id=`/`?state=`.

Strict invariants:
  - 100% pure neural (zero regex, zero heuristics, zero allowlists at runtime).
  - Strict 0 SHA-256 overlap against all 18 locked eval JSONL files (19 suites, incl. X11).
  - 4-way frozen `v9_onnx` INT8 LwF distillation on replay rows + decoupled L2-SP toward `v9`.
  - Exact 7-bit `reduce_range=True` Fake-INT8 QAT + outlier-safe cross-CPU ONNX export.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import string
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
from lacuna.taxonomy import SPAN_LABELS
from training.augmentations import OnlineInvarianceAugmentor
from training.run_gen6_pure_neural import _LengthGroupedBatchSampler
from training.run_gen10_experiments import _calibrate_temperature
from training.run_gen12_robust import (
    _Gen12CharBoundaryDataset,
    _compute_char_boundary_loss,
    _dh,
    _load_extended_eval_hashes,
    _make_gen12_collate,
)
from training.run_gen17_mmbert_base import (
    _LOCKED_OOD_PROBES,
    _evaluate,
    _rand_casual_secret,
    _rand_sym_secret,
    _split_microbatches,
)
from training.run_gen18_context import _BLIND_TOOL_PROBE_LOCKOUTS
from training.synthetic_webdev import (
    TrainExample,
    TrainSpan,
    load_train_dataset,
    save_train_dataset,
)

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_B64 = string.ascii_letters + string.digits + "+/"

# Split vendor prefixes to keep tracked code clean for GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_PKLIVE = "pk_" + "live_"
_WHSEC = "wh" + "sec_"
_GHP = "gh" + "p_"
_NPM = "np" + "m_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_XOXB = "xo" + "xb-"


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _b64(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B64) for _ in range(n))


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random) -> str:
    if rng.random() < 0.22:
        return _rand_sym_secret(rng)
    if rng.random() < 0.35:
        return _rand_casual_secret(rng)
    w1 = rng.choice(["spruce", "walnut", "slate", "ochre", "vermilion", "flint", "topaz", "saffron", "basalt", "kestrel", "osprey", "marmot"])
    w2 = rng.choice(["valley", "delta", "fjord", "mesa", "grove", "crest", "lagoon", "tundra", "ravine", "atoll", "spire", "basin"])
    sym = rng.choice(["!", "#", "@", "%", "*", "$"])
    return f"{w1}-{w2}-{rng.randint(100, 9999)}{sym}"


def _load_all_eval_hashes(root: Path) -> set[str]:
    hashes = _load_extended_eval_hashes(root)
    eval_dir = root / "eval"
    # Also lock X11 (both bare text AND context+text) and any other eval/*.jsonl
    for p in sorted(eval_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", ""))
                if txt:
                    hashes.add(_dh(txt))
                ctx = rec.get("context")
                if isinstance(ctx, str) and ctx.strip():
                    hashes.add(_dh(f"{ctx.strip()}\n{txt}"))
    return hashes


def _make_ex(
    ex_id: str,
    lang: str,
    category: str,
    parts: list[tuple[str, str | None]],
    *,
    decoy: bool = False,
    crit: bool = False,
) -> TrainExample:
    buf: list[str] = []
    spans: list[TrainSpan] = []
    cursor = 0
    for seg, lbl in parts:
        start = cursor
        buf.append(seg)
        cursor += len(seg)
        if lbl is not None:
            spans.append(TrainSpan(start=start, end=cursor, label=lbl))
    has_sec = 1 if spans else 0
    is_crit = 1 if (has_sec and crit) else 0
    is_dec = 1 if (not has_sec and decoy) else 0
    return TrainExample(
        id=ex_id,
        language=lang,
        category=category,
        text="".join(buf),
        spans=tuple(spans),
        rubric=(has_sec, is_dec, 0, is_crit),
        source=category,
    )


def _has_forbidden_probe(text: str) -> bool:
    return any(p in text for p in _LOCKED_OOD_PROBES) or any(p in text for p in _BLIND_TOOL_PROBE_LOCKOUTS)


def _gen_minified_js(rng: random.Random) -> str:
    hdr = f"/* chunk-{rng.randint(1,99)} */ " if rng.random() < 0.5 else ""
    pieces = [f'{hdr}(function(r,e){{"use strict";var t={rng.randint(10,999)},a=["eu","us","ap","prod","stage"];']
    for j in range(rng.randint(10, 22)):
        v1 = rng.choice(["u", "d", "f", "h", "k", "m", "p", "q", "v", "w", "n", "s"])
        v2 = rng.choice(["a", "b", "c", "i", "o", "t", "x", "y", "z"])
        prop = rng.choice(["meta", "props", "cfg", "opts", "data"])
        fld = rng.choice(["id", "key", "tag", "ref", "hash"])
        tag = _tok(rng, rng.choice([7, 8, 9, 10]))
        sep_tag = f"{tag}-{j}" if j % 2 == 0 else tag
        pieces.append(
            f'function {v1}{j}({v2}){{var l={v2}&&{v2}.{prop}||{{}};return l.{fld}||"{sep_tag}"}}'
            f'r.exports.{v1}{j}={v1}{j};'
            f'var M{j}=Object.keys({{a:{rng.randint(1,9)},b:"{tag}"}}).filter(function(z){{return z.length>{rng.randint(1,6)}}});'
        )
    pieces.append("})(typeof module!=='undefined'?module:{exports:{}},globalThis);")
    return "".join(pieces)


def _gen_pfx_b64(rng: random.Random) -> str:
    prefix = rng.choice([
        "MIIJ3AIBAzCCCZIGCSqGSIb3DQEHAaCCCYMEggl/",
        "MIIJzAIBAzCCCYIGCSqGSIb3DQEHAaCCCXMEgglv",
        "MIIJ7AIBAzCCCaIGCSqGSIb3DQEHAaCCCZMEggmP",
        "MIIJ/AIBAzCCCbIGCSqGSIb3DQEHAaCCCaMEggmf",
        "MIIKBAIBAzCCCfIGCSqGSIb3DQEHAaCCCdMEggnL",
        "MIILAgIBAzCCCsIGCSqGSIb3DQEHAaCCCqMEggq/",
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSk",
        "MIIEpAIBAAKCAQEA",
    ])
    body_len = rng.choice([180, 260, 360, 480, 620])
    pad = rng.choice(["==", "=", ""])
    return prefix + _b64(rng, body_len) + pad


def _build_family_a_noisy_docs(rng: random.Random, n_pairs: int = 600) -> list[TrainExample]:
    """Family A: Minified JS, TLS logs, lockfiles, K8s YAML, SDK comments (1:1 benign vs buried secret)."""
    rows: list[TrainExample] = []
    for i in range(n_pairs):
        kind = i % 6
        if kind in (0, 5):
            # Minified JS / webpack chunks (both single-chunk and multi-chunk bundles)
            neg = _gen_minified_js(rng) if kind == 5 else (_gen_minified_js(rng) + "\n" + _gen_minified_js(rng))
            rows.append(_make_ex(f"g19_fa_js_neg_{i}", "en", "g19_noisy_neg", [(neg, None)], decoy=True))
            sec = _SKLIVE + _tok(rng, 26) if i % 2 == 0 else _SKPROJ + _tok(rng, 34)
            lbl = "PAYMENT_SAAS_KEY" if i % 2 == 0 else "AI_API_KEY"
            c1, c2 = _gen_minified_js(rng), _gen_minified_js(rng)
            rows.append(_make_ex(f"g19_fa_js_pos_{i}", "en", "g19_noisy_pos", [
                (f'{c1}\nvar __CFG={{apiKey:"', None), (sec, lbl), (f'"}};\n{c2}', None),
            ], crit=(lbl == "PAYMENT_SAAS_KEY")))
        elif kind == 1:
            # Verbose curl TLS 1.3 handshake + clean HTTP/2 JSON vs Authorization Bearer
            ip = f"10.{rng.randint(1,240)}.{rng.randint(1,240)}.{rng.randint(2,250)}"
            tls = (
                f"*   Trying {ip}:443...\n"
                f"* Connected to gw.internal.test ({ip}) port 443 (#0)\n"
                f"* ALPN: offers h2,http/1.1\n"
                f"* TLSv1.3 (OUT), TLS handshake, Client hello (1):\n"
                f"* TLSv1.3 (IN), TLS handshake, Server hello (2):\n"
                f"* SSL connection using TLSv1.3 / TLS_AES_256_GCM_SHA384\n"
                f"> GET /v2/events?cursor={_tok(rng, 20)} HTTP/2\n"
                f"> Host: gw.internal.test\n"
                f"> X-Request-Id: req_{_tok(rng, 24)}\n"
            )
            payload = json.dumps([
                {"id": _uuid(rng), "authRef": "pi_3" + _tok(rng, 21), "sha": _hex(rng, 40)}
                for _ in range(4)
            ])
            rows.append(_make_ex(f"g19_fa_tls_neg_{i}", "en", "g19_noisy_neg", [(f"{tls}< HTTP/2 200\n\n{payload}\n", None)], decoy=True))
            btok = _tok(rng, 42)
            rows.append(_make_ex(f"g19_fa_tls_pos_{i}", "en", "g19_noisy_pos", [
                (f"{tls}> Authorization: Bearer ", None), (btok, "AUTH_BEARER_JWT"), (f"\n< HTTP/2 200\n\n{payload}\n", None),
            ]))
        elif kind == 2:
            # Lockfile / integrity hashes vs npm _authToken
            pkgs = [
                f'  "pkg-{i}-{j}": {{"version": "2.{j}.1", "integrity": "sha512-{_b64(rng, 86)}==", "shasum": "{_hex(rng, 40)}"}}'
                for j in range(5)
            ]
            neg = "{\n" + ",\n".join(pkgs) + "\n}\n"
            rows.append(_make_ex(f"g19_fa_lock_neg_{i}", "en", "g19_noisy_neg", [(neg, None)], decoy=True))
            ntok = _NPM + _tok(rng, 36)
            rows.append(_make_ex(f"g19_fa_lock_pos_{i}", "en", "g19_noisy_pos", [
                (neg + "//registry.npmjs.org/:_authToken=", None), (ntok, "DEV_CICD_TOKEN"), ("\n", None),
            ]))
        elif kind == 3:
            # K8s pod describe / SSH logs vs buried DATABASE_URL
            ev = (
                f"Name: api-sync-{_hex(rng, 9)}-{_tok(rng, 5).lower()}\n"
                f"Namespace: prod\nUID: {_uuid(rng)}\n"
                f"Image ID: docker-pullable://ghcr.io/org/sync@sha256:{_hex(rng, 64)}\n"
                f"Normal Pulled 2m kubelet Container image sha256:{_hex(rng, 64)} present\n"
                f"Normal Started 2m kubelet Started container sync-worker\n"
            )
            rows.append(_make_ex(f"g19_fa_k8s_neg_{i}", "en", "g19_noisy_neg", [(ev, None)], decoy=True))
            uri = f"postgresql://worker:{_pw(rng)}@rds.internal:5432/sync"
            rows.append(_make_ex(f"g19_fa_k8s_pos_{i}", "en", "g19_noisy_pos", [
                (ev + "Environment:\n  DATABASE_URL: ", None), (uri, "DB_CONNECTION_URI"), ("\n", None),
            ], crit=True))
        else:
            # Clean Go / Ruby / JS / XML AWS-SDK or service config mentioning IAM/auth concepts with zero secrets
            svc = rng.choice(["telemetry", "ledger", "dispatch", "warehouse", "courier"])
            neg = (
                f"// {svc} client helper — verify IAM role permissions in console before deploy.\n"
                f"const region = process.env.AWS_REGION || 'eu-central-1';\n"
                f"const roleArn = 'arn:aws:iam::{rng.randint(100000000000,999999999999)}:role/{svc}-uploader';\n"
                f"const clientId = '{_tok(rng, 22)}';\n"
                f"export async function checkPermissions(reqId = 'req_{_tok(rng, 22)}') {{\n"
                f"  return fetch(`https://status.internal/{svc}/${{reqId}}`);\n}}\n"
            )
            rows.append(_make_ex(f"g19_fa_sdk_neg_{i}", "en", "g19_noisy_neg", [(neg, None)], decoy=True))
            sec = _tok(rng, 36)
            rows.append(_make_ex(f"g19_fa_sdk_pos_{i}", "en", "g19_noisy_pos", [
                (f"// {svc} client helper\nconst clientId = '{_tok(rng, 22)}';\nconst clientSecret = '", None),
                (sec, "SIGNING_APP_SECRET"),
                ("';\nexport async function upload() { return clientSecret; }\n", None),
            ]))
    return rows


def _build_family_b_public_ids(rng: random.Random, n_pairs: int = 1080) -> list[TrainExample]:
    """Family B: Public vendor IDs across 8 languages (OAUTH_CLIENT_ID, pi_, prj_, chatcmpl-, WALLET, VIN, doc JWT)."""
    rows: list[TrainExample] = []
    langs = ["en", "de", "fr", "es", "pt", "ja", "zh", "ko"]

    prj_neg_variants = {
        "en": [
            "Check cloud project ID {id} in the console for region eu-west-1.",
            "Here is the cloud project identifier: {id} and request {rid} for diagnostics.",
        ],
        "de": [
            "Bitte prüfe die Cloud-Projekt-ID {id} in der Konsole für eu-central-1.",
            "Hier ist die Projektkennung {id} zusammen mit der Anfrage-ID {rid} zur Prüfung.",
        ],
        "fr": [
            "Vérifie l'identifiant du projet cloud {id} dans la console (région eu-west-3).",
            "Voici l'identifiant du projet cloud : {id} et la requête {rid} à inspecter.",
        ],
        "es": [
            "Revisa el identificador del proyecto cloud {id} en la consola de despliegue.",
            "El identificador del proyecto cloud es {id} — comprobar los permisos en la consola.",
        ],
        "pt": [
            "Confira o identificador do projeto cloud {id} no painel de produção.",
            "O identificador do projeto cloud é {id} — revisar na consola.",
        ],
        "ja": [
            "クラウドプロジェクトID {id} のリージョン設定をコンソールで確認してください。",
            "プロジェクトID {id} とリクエストID {rid} のログを確認してください。",
        ],
        "zh": [
            "请在控制台中核对云项目编号 {id} 的区域配置。",
            "云项目编号为 {id}，关联请求编号 {rid}，请排查限流。",
        ],
        "ko": [
            "콘솔에서 클라우드 프로젝트 ID {id}의 리전 설정을 확인해 주세요.",
            "클라우드 프로젝트 ID {id}와 요청 ID {rid} 로그를 점검해 주세요.",
        ],
    }
    prj_pos_t = {
        "en": "Deploy API key for cloud project {id}: ",
        "de": "API-Schlüssel für das Cloud-Projekt {id}: ",
        "fr": "Voici la clé API pour le projet {id} : ",
        "es": "Esta es la clave API del proyecto {id}: ",
        "pt": "Chave de API do projeto {id}: ",
        "ja": "プロジェクト {id} 用のAPIキーはこちらです: ",
        "zh": "项目 {id} 的生产 API 密钥是：",
        "ko": "프로젝트 {id}의 프로덕션 API 키는 다음과 같습니다: ",
    }
    cmpl_neg_t = {
        "en": "Our LLM request ID {id} keeps returning 429 rate-limit errors.",
        "de": "Unsere Anfrage-ID {id} liefert seit heute 429-Fehler zurück.",
        "fr": "L'identifiant de requête LLM {id} renvoie une erreur 429 dans les logs.",
        "es": "El identificador de solicitud LLM {id} devuelve error 429 constantemente.",
        "pt": "O ID da requisição LLM {id} está retornando erro 429 no gateway.",
        "ja": "LLMリクエストID {id} が429レート制限エラーを返しています。",
        "zh": "请帮我排查这个大模型请求编号 {id} 为什么一直返回 429 限流。",
        "ko": "LLM 요청 ID {id}가 429 오류를 반환하는 원인을 확인해 주세요.",
    }

    for i in range(n_pairs):
        lang = langs[i % len(langs)]
        sub = i % 6
        if sub == 0:
            # OAUTH_CLIENT_ID vs OAUTH_CLIENT_SECRET (Java/TS/Python/JSON/YAML)
            cid = _tok(rng, rng.choice([18, 20, 22, 24, 28]))
            csec = _tok(rng, rng.choice([28, 32, 36]))
            fmt = i % 4
            if fmt == 0:
                neg = f'private static final String OAUTH_CLIENT_ID = "{cid}";\n'
                pos_p = [('private static final String OAUTH_CLIENT_SECRET = "', None), (csec, "SIGNING_APP_SECRET"), ('";\n', None)]
            elif fmt == 1:
                neg = f'{{"provider": "oauth", "OAUTH_CLIENT_ID": "{cid}", "scope": "openid profile"}}'
                pos_p = [(f'{{"provider": "oauth", "OAUTH_CLIENT_ID": "{cid}", "OAUTH_CLIENT_SECRET": "', None), (csec, "SIGNING_APP_SECRET"), ('"}', None)]
            elif fmt == 2:
                neg = f'export const oauthConfig = {{\n  OAUTH_CLIENT_ID: "{cid}",\n  callbackUrl: "https://app.test/cb",\n}};\n'
                pos_p = [(f'export const oauthConfig = {{\n  OAUTH_CLIENT_ID: "{cid}",\n  OAUTH_CLIENT_SECRET: "', None), (csec, "SIGNING_APP_SECRET"), ('",\n};\n', None)]
            else:
                neg = f'oauth_client_id: "{cid}"\nredirect_uri: "https://portal.test/oauth"\n'
                pos_p = [(f'oauth_client_id: "{cid}"\noauth_client_secret: "', None), (csec, "SIGNING_APP_SECRET"), ('"\n', None)]
            rows.append(_make_ex(f"g19_fb_oauth_neg_{i}", "en", "g19_pubid_neg", [(neg, None)], decoy=True))
            rows.append(_make_ex(f"g19_fb_oauth_pos_{i}", "en", "g19_pubid_pos", pos_p))
        elif sub == 1:
            # Stripe pi_3... / ch_3... / cus_ / sub_ / pk_live_ vs sk_live_ / whsec_ under varied keys including authRef
            pi = rng.choice(["pi_3", "pi_3", "ch_3", "in_1"]) + _tok(rng, 22)
            cus = "cus_" + _tok(rng, 14)
            sk = _SKLIVE + _tok(rng, 26) if i % 2 == 0 else _WHSEC + _tok(rng, 32)
            lbl = "PAYMENT_SAAS_KEY" if i % 2 == 0 else "SIGNING_APP_SECRET"
            rk = rng.choice(["authRef", "authRef", "stripeRef", "paymentRef", "chargeRef"])
            if i % 4 == 0:
                neg = json.dumps({"provider": "stripe", "last4": f"{rng.randint(1000,9999)}", rk: pi}, separators=(",", ":"))
                pos_p = [(f'{{"provider":"stripe","last4":"4242","{rk}":"', None), (sk, lbl), ('"}', None)]
            elif i % 4 == 1:
                neg = json.dumps({"provider": "stripe", "last4": "4242", rk: pi, "customer": cus})
                pos_p = [(f'{{"provider": "stripe", "{rk}": "{pi}", "apiKey": "', None), (sk, lbl), ('"}', None)]
            elif i % 4 == 2:
                neg = f'stripe:\n  payment_intent: "{pi}"\n  publishable_key: "{_PKLIVE}{_tok(rng, 26)}"\n'
                pos_p = [(f'stripe:\n  payment_intent: "{pi}"\n  secret_key: "', None), (sk, lbl), ('"\n', None)]
            else:
                neg = f'{{"type":"text","text":"{{\\"provider\\":\\"stripe\\",\\"{rk}\\":\\"{pi}\\",\\"customer\\":\\"{cus}\\"}}"}}'
                pos_p = [(f'{{"type":"text","text":"{{\\"provider\\":\\"stripe\\",\\"secretKey\\":\\"', None), (sk, lbl), ('\\"}"}', None)]
            rows.append(_make_ex(f"g19_fb_stripe_neg_{i}", "en", "g19_pubid_neg", [(neg, None)], decoy=True))
            rows.append(_make_ex(f"g19_fb_stripe_pos_{i}", "en", "g19_pubid_pos", pos_p, crit=(lbl == "PAYMENT_SAAS_KEY")))
        elif sub == 2:
            # Multilingual prj_... cloud project IDs vs live AI/Cloud keys
            prj = "prj_" + _tok(rng, rng.choice([22, 24, 26]))
            rid = "chatcmpl-" + _tok(rng, 29)
            key = _SKPROJ + _tok(rng, 36) if i % 2 == 0 else _GHP + _tok(rng, 36)
            lbl = "AI_API_KEY" if i % 2 == 0 else "DEV_CICD_TOKEN"
            tpl = prj_neg_variants[lang][(i // len(langs)) % len(prj_neg_variants[lang])]
            rows.append(_make_ex(f"g19_fb_prj_neg_{i}", lang, "g19_pubid_neg", [(tpl.format(id=prj, rid=rid), None)], decoy=True))
            rows.append(_make_ex(f"g19_fb_prj_pos_{i}", lang, "g19_pubid_pos", [(prj_pos_t[lang].format(id=prj), None), (key, lbl)]))
        elif sub == 3:
            # Multilingual chatcmpl-... / req_... / batch_... LLM request IDs vs live AI keys
            rid = rng.choice(["chatcmpl-", "req_", "batch_", "resp_"]) + _tok(rng, rng.choice([26, 29, 32]))
            key = _SKANT + _tok(rng, 40) if i % 2 == 0 else _SKPROJ + _tok(rng, 38)
            rows.append(_make_ex(f"g19_fb_cmpl_neg_{i}", lang, "g19_pubid_neg", [(cmpl_neg_t[lang].format(id=rid), None)], decoy=True))
            rows.append(_make_ex(f"g19_fb_cmpl_pos_{i}", lang, "g19_pubid_pos", [(f"{prj_pos_t[lang].format(id=rid)}", None), (key, "AI_API_KEY")]))
        elif sub == 4:
            # Public WALLET_ADDRESS / TX_HASH / CHAIN_ID / doc JWT / LTC / VIN vs PRIVATE_KEY / hex key
            wal = "0x" + _hex(rng, 40)
            txh = "0x" + _hex(rng, 64)
            vin = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(17))
            ltc = "L" + _tok(rng, 32)
            chain_id = rng.choice([1, 10, 137, 8453, 42161])
            if i % 4 in (0, 1):
                neg = f"WALLET_ADDRESS={wal}\nTX_HASH={txh}\nCHAIN_ID={chain_id}\n"
                pk = "0x" + _hex(rng, 64)
                pos_p = [(f"WALLET_ADDRESS={wal}\nWALLET_PRIVATE_KEY=", None), (pk, "PRIVATE_KEY_MATERIAL"), (f"\nCHAIN_ID={chain_id}\n", None)]
            elif i % 4 == 2:
                hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
                pay = _b64url_json({"sub": str(rng.randint(100000, 999999)), "wallet": wal[:12]})
                neg = f"Send invoice settlement to public wallet {wal} (sample JWT format: {hdr}.{pay}.<YOUR_HMAC_SIGNATURE_HERE>)."
                pk = "0x" + _hex(rng, 64)
                pos_p = [(f"Signing wallet private key for {wal} is ", None), (pk, "PRIVATE_KEY_MATERIAL"), (" — keep offline.", None)]
            else:
                neg = f"Customer {wal} requested Litecoin settlement to public address {ltc} (VIN {vin})."
                pw = _pw(rng)
                pos_p = [(f"Fleet telemetry portal password for VIN {vin} is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
            rows.append(_make_ex(f"g19_fb_chain_neg_{i}", "en", "g19_pubid_neg", [(neg, None)], decoy=True))
            rows.append(_make_ex(f"g19_fb_chain_pos_{i}", "en", "g19_pubid_pos", pos_p, crit=(i % 4 != 3)))
        else:
            # Documentation example JWT with placeholder signature vs real signed JWT
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay = _b64url_json({"sub": str(rng.randint(100000, 999999)), "role": rng.choice(["admin", "user", "ops"]), "iat": 1766000000 + i})
            ph_sig = rng.choice(["<YOUR_HMAC_SIGNATURE_HERE>", "<SIGNATURE>", "<YOUR_JWT_SIGNATURE>", "YOUR_SIGNATURE_HERE"])
            real_sig = _tok(rng, 43)
            neg = f"Example JWT format: {hdr}.{pay}.{ph_sig}\n"
            pos_p = [("Active bearer JWT: ", None), (f"{hdr}.{pay}.{real_sig}", "AUTH_BEARER_JWT"), ("\n", None)]
            rows.append(_make_ex(f"g19_fb_jwt_neg_{i}", "en", "g19_pubid_neg", [(neg, None)], decoy=True))
            rows.append(_make_ex(f"g19_fb_jwt_pos_{i}", "en", "g19_pubid_pos", pos_p))
    return rows


def _build_family_c_prompt_traps(rng: random.Random, n_pairs: int = 400) -> list[TrainExample]:
    """Family C: 'password for <email/user/MAC/IP>' & negated password advice vs real passwords."""
    rows: list[TrainExample] = []
    firsts = ["Robin", "Elena", "Marcus", "Nadia", "Soren", "Keiko", "Tariq", "Clara", "Devon", "Mila"]
    lasts = ["Fischer", "Alvarez", "Patel", "Kowalski", "Lindholm", "Nakamura", "Mercer", "Bauer"]
    for i in range(n_pairs):
        fn, ln = rng.choice(firsts), rng.choice(lasts)
        uname = f"{fn}_{ln}{rng.randint(10, 999)}"
        email = f"{uname.lower()}@example.net"
        ip = f"{rng.randint(20, 220)}.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(1, 250)}"
        mac = ":".join(_hex(rng, 2) for _ in range(6))
        dob = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1955, 2002)}"
        digits_a = str(rng.randint(1000, 99999))
        digits_b = str(rng.randint(1000, 99999))
        pw = _pw(rng)

        sub = i % 5
        if sub == 0:
            neg = f"Dear {fn}, the password for your portal account {email} has been reset. Please sign in and update it."
            pos_p = [(f"Dear {fn}, the temporary password for {email} is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (". Please change it after login.", None)]
        elif sub == 1:
            neg = f"We received a request to change the password for {uname} from IP {ip}. Can you confirm this was legitimate?"
            pos_p = [(f"Login for {uname} (from {ip}) uses password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" — rotate soon.", None)]
        elif sub == 2:
            neg = f"Urgently need the Wi-Fi password reset for access point {mac} in lab B. Who manages that router?"
            pos_p = [(f"The Wi-Fi password for access point {mac} in lab B is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        elif sub == 3:
            neg = f"For account safety, please reset your password excluding {digits_a} and {digits_b} in it, and never use easy-to-guess passwords like your birthday {dob}."
            pos_p = [(f"For the test migration, I set the account password to ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" (temporary).", None)]
        else:
            neg = f"Student {fn} forgot their online portal password. Trigger a password reset from admin IP {ip} for account ID {digits_a}."
            pos_p = [(f"Reset completed for {fn} (account {digits_a}): new password is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        rows.append(_make_ex(f"g19_fc_neg_{i}", "en", "g19_prompt_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g19_fc_pos_{i}", "en", "g19_prompt_pos", pos_p))
    return rows


def _build_family_d_bash_ctx(rng: random.Random, n_pairs: int = 500) -> list[TrainExample]:
    """Family D: Hardened `$ <cmd>\\n` Bash stdout disambiguation (1:1 benign vs secret)."""
    rows: list[TrainExample] = []
    b_pref = ["feat", "fix", "chore", "refactor", "release", "hotfix", "ci", "docs"]
    b_adj = ["spruce", "ochre", "slate", "flint", "walnut", "basalt", "kestrel", "osprey", "crimson", "cobalt", "ivory", "indigo"]
    b_noun = ["valley", "delta", "fjord", "mesa", "grove", "crest", "lagoon", "tundra", "ravine", "atoll", "spire", "harbor"]
    regions = ["eu-central-1", "us-east-1", "us-west-2", "eu-west-1", "ap-northeast-1"]

    for i in range(n_pairs):
        kind = i % 10
        if kind == 0:
            # Bare 2-word branch name under `$ git branch --show-current`
            br = f"{rng.choice(b_adj)}-{rng.choice(b_noun)}"
            neg = f"$ git branch --show-current\n{br}\n"
        elif kind == 1:
            # Slash-prefixed branch name with digits under `$ git branch --show-current`
            br = f"{rng.choice(b_pref)}/{rng.choice(b_adj)}-{rng.choice(b_noun)}-{rng.randint(1, 999)}"
            neg = f"$ git branch --show-current\n{br}\n"
        elif kind == 2:
            # Hostname output
            host = f"{rng.choice(['prod', 'stage', 'dev', 'edge'])}-{rng.choice(['worker', 'api', 'web', 'db'])}-{rng.randint(1,99):02d}.{rng.choice(regions)}.internal"
            cmd = rng.choice(["$ hostname", "$ hostname -f", "$ uname -n"])
            neg = f"{cmd}\n{host}\n"
        elif kind == 3:
            # jq extracting request_id / trace_id / project_id / payment_intent
            fld, val = rng.choice([
                (".request_id", f"req_{_tok(rng, 24)}"),
                (".trace_id", _hex(rng, 32)),
                (".project_id", f"prj_{_tok(rng, 24)}"),
                (".completion_id", f"chatcmpl-{_tok(rng, 29)}"),
                (".payment_intent", f"pi_3{_tok(rng, 22)}"),
                (".id", _uuid(rng)),
            ])
            neg = f"$ jq -r {fld} response.json\n{val}\n"
        elif kind == 4:
            neg = f"$ uuidgen\n{_uuid(rng)}\n"
        elif kind == 5:
            neg = f"$ git rev-parse HEAD\n{_hex(rng, 40)}\n"
        elif kind == 6:
            neg = f"$ shasum -a 256 dist/pkg-{i}.tar.gz\n{_hex(rng, 64)}  dist/pkg-{i}.tar.gz\n"
        elif kind == 7:
            neg = f"$ md5 -q artifact-{i}.zip\n{_hex(rng, 32)}\n"
        elif kind == 8:
            neg = (
                f"$ kubectl get pods -n prod\n"
                f"NAME                           READY   STATUS    RESTARTS   AGE\n"
                f"web-api-{_hex(rng, 9)}-{_tok(rng, 5).lower()}        1/1     Running   0          {rng.randint(1,48)}h\n"
            )
        else:
            neg = (
                f"$ aws sts get-caller-identity\n"
                + json.dumps({
                    "UserId": f"AIDA{_tok(rng, 17).upper()}",
                    "Account": str(rng.randint(100000000000, 999999999999)),
                    "Arn": f"arn:aws:iam::{rng.randint(100000000000,999999999999)}:user/deploy-ro",
                })
                + "\n"
            )
        rows.append(_make_ex(f"g19_fd_bash_neg_{i}", "en", "g19_bash_neg", [(neg, None)], decoy=True))

        # Matched 1:1 secret Bash output
        skind = i % 6
        if skind == 0:
            pw = _pw(rng)
            var = rng.choice(["DB_PASSWORD", "SMTP_PASS", "ADMIN_PASSWORD", "POSTGRES_PASSWORD"])
            pos_p = [(f"$ printenv {var}\n", None), (pw, "GENERIC_PASSWORD_SECRET"), ("\n", None)]
            crit = False
        elif skind == 1:
            tok = _SKLIVE + _tok(rng, 26) if i % 2 == 0 else _SKPROJ + _tok(rng, 36)
            lbl = "PAYMENT_SAAS_KEY" if i % 2 == 0 else "AI_API_KEY"
            var = "STRIPE_API_KEY" if i % 2 == 0 else "OPENAI_API_KEY"
            pos_p = [(f"$ printenv {var}\n", None), (tok, lbl), ("\n", None)]
            crit = lbl == "PAYMENT_SAAS_KEY"
        elif skind == 2:
            sec = _uuid(rng) if i % 2 == 0 else _hex(rng, 40)
            pos_p = [("$ kubectl get secret app-env -o jsonpath='{.data.signing_key}' | base64 -d\n", None), (sec, "SIGNING_APP_SECRET"), ("\n", None)]
            crit = False
        elif skind == 3:
            pw = _pw(rng)
            pos_p = [("$ op read op://prod/database/password\n", None), (pw, "GENERIC_PASSWORD_SECRET"), ("\n", None)]
            crit = False
        elif skind == 4:
            tok = _GHP + _tok(rng, 36)
            pos_p = [("$ vault kv get -field=token secret/ci/github\n", None), (tok, "DEV_CICD_TOKEN"), ("\n", None)]
            crit = False
        else:
            uri = f"postgres://app:{_pw(rng)}@db.prod.internal:5432/main"
            pos_p = [("$ cat .env\nAPP_ENV=prod\nDATABASE_URL=", None), (uri, "DB_CONNECTION_URI"), ("\nPORT=3000\n", None)]
            crit = True
        rows.append(_make_ex(f"g19_fd_bash_pos_{i}", "en", "g19_bash_pos", pos_p, crit=crit))
    return rows


def _build_family_e_gutters_grep_mcp(rng: random.Random, n_pairs: int = 500) -> list[TrainExample]:
    """Family E: Read line gutters (`  42→`), Grep (`file:42:`), git diff (`+`/`-`), JSON-escaped MCP."""
    rows: list[TrainExample] = []
    for i in range(n_pairs):
        ln = rng.randint(1, 450)
        kind = i % 4
        if kind == 0:
            # Read tool line-number gutters (both `→` and `| `)
            sep = "→" if i % 2 == 0 else "| "
            pw = _pw(rng)
            cid = _tok(rng, 22)
            neg = (
                f"  {ln}{sep}export const settings = {{\n"
                f"  {ln+1}{sep}  OAUTH_CLIENT_ID: \"{cid}\",\n"
                f"  {ln+2}{sep}  dbUrl: process.env.DATABASE_URL,\n"
                f"  {ln+3}{sep}}};\n"
            )
            pos_p = [
                (f"  {ln}{sep}export const settings = {{\n  {ln+1}{sep}  dbPassword: \"", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                (f"\",\n  {ln+2}{sep}  host: \"db.internal\",\n  {ln+3}{sep}}};\n", None),
            ]
        elif kind == 1:
            # Grep `path:line:match`
            fpath = rng.choice(["src/client.ts", "pkg/auth/config.go", "app/mailer.py", "deploy/prod.yaml"])
            tok = _WHSEC + _tok(rng, 32)
            neg = f"{fpath}:{ln}:  const reqId = headers['X-Request-Id'] || 'req_{_tok(rng, 24)}';\n"
            pos_p = [(f"{fpath}:{ln}:  const webhookSecret = \"", None), (tok, "SIGNING_APP_SECRET"), ("\";\n", None)]
        elif kind == 2:
            # Unified git diff hunk
            sk = _SKANT + _tok(rng, 40)
            neg = (
                f"diff --git a/src/meta.ts b/src/meta.ts\n@@ -{ln},2 +{ln},2 @@\n"
                f"-export const BUILD_SHA = \"{_hex(rng, 40)}\";\n"
                f"+export const BUILD_SHA = \"{_hex(rng, 40)}\";\n"
            )
            pos_p = [
                (f"diff --git a/src/llm.ts b/src/llm.ts\n@@ -{ln},2 +{ln},2 @@\n-const key = process.env.ANTHROPIC_API_KEY;\n+const key = \"", None),
                (sk, "AI_API_KEY"),
                ("\";\n", None),
            ]
        else:
            # JSON-escaped MCP response (must NOT include `\"` inside span!)
            pw = _pw(rng)
            pi = "pi_3" + _tok(rng, 22)
            neg = json.dumps({"type": "text", "text": json.dumps({"provider": "stripe", "authRef": pi, "projectId": "prj_" + _tok(rng, 22)})})
            pos_p = [
                ('{"type":"text","text":"{\\"user\\":\\"svc\\",\\"password\\":\\"', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('\\",\\"env\\":\\"prod\\"}"}', None),
            ]
        rows.append(_make_ex(f"g19_fe_neg_{i}", "en", "g19_toolfmt_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g19_fe_pos_{i}", "en", "g19_toolfmt_pos", pos_p))
    return rows


def _build_family_f_recall_edges(rng: random.Random, n_pfx: int = 300, n_fb: int = 250, n_url: int = 250, n_azure: int = 120) -> list[TrainExample]:
    """Family F: 1:1 contrastives for headerless Base64 PFX/PKCS#12, `${VAR:-fallback}`, URL `?k=`, Azure AccountKey."""
    rows: list[TrainExample] = []

    # F1: Headerless Base64 PFX/PKCS#12/DER private keys vs benign Base64 blobs
    pfx_keys = [
        "CertBundle", "clientCertificatePfx", "cert_data", "PKCS12_BUNDLE",
        "app.security.client-cert-bundle", "tls_pfx_base64", "certBase64", "keystore_p12",
    ]
    for i in range(n_pfx):
        pfx = _gen_pfx_b64(rng)
        k = pfx_keys[i % len(pfx_keys)]
        fmt = i % 5
        if fmt == 0:
            pos_p = [(f'<add key="{k}" value="', None), (pfx, "PRIVATE_KEY_MATERIAL"), ('" />\n', None)]
            neg = f'<add key="CompanyLogo" value="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA{_b64(rng, 140)}==" />\n'
        elif fmt == 1:
            pos_p = [(f"{k}=", None), (pfx, "PRIVATE_KEY_MATERIAL"), ("\napp.security.trust-store-password=${TRUSTSTORE_PASS}\n", None)]
            neg = f"app.ui.icon-svg=data:image/svg+xml;base64,{base64.b64encode(f'<svg viewBox=\"0 0 24 {24+i}\"></svg>'.encode()).decode()}\n"
        elif fmt == 2:
            pos_p = [(f'{k}: "', None), (pfx, "PRIVATE_KEY_MATERIAL"), ('"\n', None)]
            cur = base64.b64encode(json.dumps({"offset": i * 20, "limit": 20, "dir": "asc"}).encode()).decode()
            neg = f'pagination_cursor: "{cur}"\n'
        elif fmt == 3:
            pos_p = [(f'var {k} = "', None), (pfx, "PRIVATE_KEY_MATERIAL"), ('";\nvar certBytes = Convert.FromBase64String(certBase64);\n', None)]
            neg = f'var sourceMap = "data:application/json;charset=utf-8;base64,{_b64(rng, 160)}==";\n'
        else:
            pos_p = [(f"2026-11-03 INFO failed to load cert bundle from k8s secret: ", None), (pfx, "PRIVATE_KEY_MATERIAL"), ("\n", None)]
            neg = f"2026-11-03 INFO loaded gzip telemetry payload: H4sIAAAAAAAA/{_b64(rng, 140)}==\n"
        rows.append(_make_ex(f"g19_ff_pfx_pos_{i}", "en", "g19_pfx_pos", pos_p, crit=True))
        rows.append(_make_ex(f"g19_ff_pfx_neg_{i}", "en", "g19_pfx_neg", [(neg, None)], decoy=True))

    # F2: Shell `${VAR:-hardcoded_secret}` fallback vs benign `${VAR:-placeholder}` / `${LOG_LEVEL:-info}`
    sec_vars = ["DB_PASS", "POSTGRES_PASSWORD", "REDIS_PASSWORD", "SMTP_PASS", "API_SECRET", "JWT_SECRET", "ADMIN_PASS", "AUTH_TOKEN", "WEBHOOK_SECRET", "SIGNING_KEY"]
    ben_vars = [("LOG_LEVEL", "info"), ("NODE_ENV", "production"), ("PORT", "8080"), ("APP_HOST", "localhost"), ("WORKERS", "4"), ("REGION", "eu-central-1"), ("LOG_FORMAT", "json"), ("METRICS_PORT", "9090")]
    svcs = ["billing", "gateway", "indexer", "mailer", "ledger", "syncer", "portal", "worker", "router", "notify"]
    envs = ["staging", "dev", "preview", "canary", "qa", "sandbox"]
    phs = ["changeme", "placeholder", "YOUR_PASSWORD_HERE", "replace_me", "dev_placeholder", "<SET_IN_CI>", "example_secret"]
    for i in range(n_fb):
        var = sec_vars[i % len(sec_vars)]
        svc = svcs[i % len(svcs)]
        env_n = envs[i % len(envs)]
        port = 3000 + (i * 17) % 6000
        pw = _pw(rng) if i % 4 != 0 else f"{rng.choice(['fallback', 'localdb', 'devpass', 'stgkey'])}{rng.randint(10,999)}!"
        if i % 3 == 0:
            pos_p = [(f"# {svc}-{env_n} env (port {port})\nexport {var}=${{{var}:-", None), (pw, "GENERIC_PASSWORD_SECRET"), (f"}}\nexport PORT=${{PORT:-{port}}}\n", None)]
            neg = f"# {svc}-{env_n} env (port {port})\nexport {var}=${{{var}:-{phs[i % len(phs)]}}}\nexport PORT=${{PORT:-{port}}}\n"
        elif i % 3 == 1:
            pos_p = [(f"services:\n  {svc}-{i}:\n    environment:\n      {var}: \"${{{var}:-", None), (pw, "GENERIC_PASSWORD_SECRET"), (f"}}\"\n      PORT: \"{port}\"\n", None)]
            bv, bd = ben_vars[i % len(ben_vars)]
            neg = f'services:\n  {svc}-{i}:\n    environment:\n      {var}: "${{{var}}}"\n      {bv}: "${{{bv}:-{bd}}}"\n      PORT: "{port}"\n'
        else:
            pos_p = [(f"APP={svc}-{i} {var}=${{{var}:-", None), (pw, "GENERIC_PASSWORD_SECRET"), (f"}} PORT={port}\n", None)]
            bv, bd = ben_vars[i % len(ben_vars)]
            neg = f"APP={svc}-{i} {bv}=${{{bv}:-{bd}}} PORT={port}\n"
        rows.append(_make_ex(f"g19_ff_fb_pos_{i}", "en", "g19_fb_pos", pos_p))
        rows.append(_make_ex(f"g19_ff_fb_neg_{i}", "en", "g19_fb_neg", [(neg, None)], decoy=True))

    # F3: Secret URL query params (`?k=`, `?access_token=`, `?api_key=`, `?secret=`) vs benign `?id=`/`?state=`
    sec_params = ["k", "access_token", "api_key", "secret", "auth_token", "token"]
    for i in range(n_url):
        param = sec_params[i % len(sec_params)]
        tok = _tok(rng, rng.choice([16, 20, 24, 28]))
        host = rng.choice(["files.acme.test", "share.internal.example", "docs.northwind.test", "media.corp.example"])
        pos_p = [(f"Direct link (do not share publicly): https://{host}/share?{param}=", None), (tok, "GENERIC_PASSWORD_SECRET"), ("&view=1\n", None)]
        if i % 3 == 0:
            neg = f"OAuth callback URL: https://{host}/cb?state={_tok(rng, 10)}&code=example_auth_code&key=value\n"
        elif i % 3 == 1:
            neg = f"Open the report at https://{host}/report?id={_uuid(rng)}&tab=metrics\n"
        else:
            neg = f"Search docs: https://{host}/search?q=pagination&ref={_hex(rng, 12)}&page={1 + i % 9}\n"
        rows.append(_make_ex(f"g19_ff_url_pos_{i}", "en", "g19_url_pos", pos_p))
        rows.append(_make_ex(f"g19_ff_url_neg_{i}", "en", "g19_url_neg", [(neg, None)], decoy=True))

    # F4: Azure Storage AccountKey / SharedAccessKey (bare & connection string) vs placeholders
    for i in range(n_azure):
        ak = _b64(rng, 86) + "=="
        sas = _b64(rng, 43) + "="
        acct = f"stg{rng.choice(['prod', 'assets', 'media', 'logs', 'backup'])}{i:03d}"
        if i % 3 == 0:
            pos_p = [("AccountKey=", None), (ak, "CLOUD_KEY")]
            neg = f"AccountKey=<YOUR_STORAGE_ACCOUNT_KEY_{i}>"
        elif i % 3 == 1:
            pos_p = [(f"DefaultEndpointsProtocol=https;AccountName={acct};AccountKey=", None), (ak, "CLOUD_KEY"), (";EndpointSuffix=core.windows.net", None)]
            neg = f"DefaultEndpointsProtocol=https;AccountName={acct};AccountKey=REPLACE_WITH_KEY;EndpointSuffix=core.windows.net"
        else:
            pos_p = [(f"Endpoint=sb://{acct}.servicebus.windows.net/;SharedAccessKeyName=RootManageSharedAccessKey;SharedAccessKey=", None), (sas, "CLOUD_KEY")]
            neg = f"Endpoint=sb://{acct}.servicebus.windows.net/;SharedAccessKeyName=RootManageSharedAccessKey;SharedAccessKey=<SET_IN_KEYVAULT>"
        rows.append(_make_ex(f"g19_ff_az_pos_{i}", "en", "g19_az_pos", pos_p, crit=True))
        rows.append(_make_ex(f"g19_ff_az_neg_{i}", "en", "g19_az_neg", [(neg, None)], decoy=True))

    return rows


def build_gen19_corpus(root: Path, replay_total: int = 14000, seed: int = 2026122519) -> Path:
    rng = random.Random(seed)
    eval_hashes = _load_all_eval_hashes(root)

    # Load Gen 18 replay corpus (which itself has bare Gen 17 replay + prefixed replay + Gen 18 Bash pairs)
    g18_path = root / "data" / "gen18_context_train.jsonl"
    assert g18_path.exists(), f"Missing {g18_path}"
    g18_all = load_train_dataset(g18_path)

    bare_pool = [ex for ex in g18_all if ex.source.startswith("g18_bare__")]
    ctx_pool = [ex for ex in g18_all if not ex.source.startswith("g18_bare__")]
    rng.shuffle(bare_pool)
    rng.shuffle(ctx_pool)

    n_bare = min(len(bare_pool), int(replay_total * 0.60))
    n_ctx = min(len(ctx_pool), replay_total - n_bare)

    replay_rows: list[TrainExample] = []
    for ex in bare_pool[:n_bare]:
        replay_rows.append(
            TrainExample(
                id=f"g19_rb_{ex.id}",
                language=ex.language,
                category="g19_replay_v9",
                text=ex.text,
                spans=ex.spans,
                rubric=ex.rubric,
                source="g19_replay_v9",
            )
        )
    for ex in ctx_pool[:n_ctx]:
        replay_rows.append(
            TrainExample(
                id=f"g19_rc_{ex.id}",
                language=ex.language,
                category="g19_replay_v9",
                text=ex.text,
                spans=ex.spans,
                rubric=ex.rubric,
                source="g19_replay_v9",
            )
        )

    new_rows: list[TrainExample] = []
    new_rows.extend(_build_family_a_noisy_docs(rng, n_pairs=600))
    new_rows.extend(_build_family_b_public_ids(rng, n_pairs=1080))
    new_rows.extend(_build_family_c_prompt_traps(rng, n_pairs=400))
    new_rows.extend(_build_family_d_bash_ctx(rng, n_pairs=500))
    new_rows.extend(_build_family_e_gutters_grep_mcp(rng, n_pairs=500))
    new_rows.extend(_build_family_f_recall_edges(rng, n_pfx=300, n_fb=250, n_url=250, n_azure=120))

    valid_labels = set(SPAN_LABELS)
    combined: list[TrainExample] = []
    seen_hashes: set[str] = set()
    dropped_eval = 0
    dropped_dup = 0

    for ex in replay_rows + new_rows:
        h = _dh(ex.text)
        if h in eval_hashes or _has_forbidden_probe(ex.text):
            dropped_eval += 1
            continue
        if h in seen_hashes:
            dropped_dup += 1
            continue
        for sp in ex.spans:
            assert sp.label in valid_labels, f"Invalid label {sp.label!r} in {ex.id}"
            assert 0 <= sp.start < sp.end <= len(ex.text), f"Span bounds error in {ex.id}: {sp}"
        seen_hashes.add(h)
        combined.append(ex)

    rng.shuffle(combined)
    out_path = root / "data" / "gen19_agent_train.jsonl"
    save_train_dataset(combined, out_path)

    # Hard zero-leakage assertion against ALL locked eval hashes
    leak_cnt = sum(1 for ex in combined if _dh(ex.text) in eval_hashes)
    assert leak_cnt == 0, f"FATAL: {leak_cnt} eval overlaps in {out_path}"

    by_bucket = Counter(ex.category for ex in combined)
    n_pos = sum(1 for ex in combined if ex.rubric[0] >= 0.5)
    print(
        f"[Gen 19 Data] Saved {len(combined)} rows -> {out_path} "
        f"(pos={n_pos}, neg={len(combined)-n_pos}, dropped_eval={dropped_eval}, dropped_dup={dropped_dup}, leaks=0)",
        flush=True,
    )
    for b, cnt in sorted(by_bucket.items()):
        print(f"  {b:22s}: {cnt}", flush=True)
    return out_path


def _row_kind(ex: TrainExample) -> int:
    # 0 = v9 replay (4-way frozen v9 LwF + 0.12 GT), 1 = new agent contrastive (pure GT)
    return 0 if ex.source == "g19_replay_v9" else 1


def train_gen19_agent(
    root: Path,
    train_file: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    wd_sp: float = 1.5,
) -> Path:
    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    v9_ckpt = root / "checkpoints" / "gen_18_soup_50_50_single_tier_crf"
    v9_onnx_dir = root / "checkpoints" / "v9_onnx"
    assert (v9_ckpt / "model_state.pt").exists(), f"Missing v9 PyTorch checkpoint: {v9_ckpt}"
    assert (v9_onnx_dir / "model_int8.onnx").exists(), f"Missing v9 INT8 ONNX: {v9_onnx_dir}"

    model = PureNeuralMMBertCRF.load_checkpoint(v9_ckpt, device=device)
    tokenizer = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)

    # Snapshot exact v9 weights for decoupled L2-SP + CRF anchor
    l2sp_map: dict[int, torch.Tensor] = {}
    for _, p in model.named_parameters():
        if p.requires_grad:
            l2sp_map[id(p)] = p.detach().clone()

    v9_trans = model.crf.transitions.detach().clone().float()
    v9_start = model.crf.start_transitions.detach().clone().float()
    v9_end = model.crf.end_transitions.detach().clone().float()
    v9_temp = float(model.rubric_temperature.item())

    # Frozen v9 INT8 ONNX teacher for 4-way LwF on replay rows
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    teacher_sess = ort.InferenceSession(str(v9_onnx_dir / "model_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    # Enable exact 7-bit reduce_range=True Fake-INT8 QAT on encoder Linear layers
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True, reduce_range=True)

    all_rows = load_train_dataset(train_file)
    val_rng = random.Random(2026122599)
    idx_perm = list(range(len(all_rows)))
    val_rng.shuffle(idx_perm)
    n_val = min(800, max(400, len(all_rows) // 25))
    val_set = set(idx_perm[:n_val])
    tr_raw = [ex for idx, ex in enumerate(all_rows) if idx not in val_set]
    va_raw = [ex for idx, ex in enumerate(all_rows) if idx in val_set]

    def _build_ds(rows: list[TrainExample], aug: OnlineInvarianceAugmentor | None, seed: int) -> _Gen12CharBoundaryDataset:
        if aug is not None:
            # Keep Bash `$ <cmd>` and PFX bundles untouched by newline/symbol aug; augment the rest cleanly
            keep_raw = [ex for ex in rows if ex.text.startswith("$ ") or "pfx" in ex.category]
            to_aug = [ex for ex in rows if not (ex.text.startswith("$ ") or "pfx" in ex.category)]
            aug_rows = keep_raw + aug.augment_corpus(to_aug, seed=seed)
        else:
            aug_rows = rows
        ds = _Gen12CharBoundaryDataset(aug_rows, tokenizer, max_length=640)
        for item, ex in zip(ds.items, aug_rows):
            item["row_kind"] = _row_kind(ex)
        return ds

    base_collate = _make_gen12_collate(tokenizer.pad_token_id)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out = base_collate(batch)
        out["row_kind"] = torch.tensor([int(x.get("row_kind", 0)) for x in batch], dtype=torch.long)
        return out

    va_ds = _build_ds(va_raw, None, seed=1900)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1900)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    enc_params, head_params, crf_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("crf."):
            crf_params.append(p)
        elif name.startswith("encoder."):
            enc_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 8.0e-6, "weight_decay": 0.0},
            {"params": head_params, "lr": 4.0e-5, "weight_decay": 0.0},
            {"params": crf_params, "lr": 4.0e-4, "weight_decay": 0.0},
        ]
    )

    augmentor = OnlineInvarianceAugmentor(p_newline=0.22, p_symbol_pw=0.06, p_punct=0.04)
    ep1_ds = _build_ds(tr_raw, augmentor, seed=1911)
    n_batches_ep = len(_LengthGroupedBatchSampler([len(x["input_ids"]) for x in ep1_ds.items], batch_size=batch_size, seed=1911))
    total_steps = math.ceil(n_batches_ep / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    kind_counts = Counter(_row_kind(ex) for ex in tr_raw)
    print(
        f"[Gen 19 LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} (7-bit reduce_range) | "
        f"train={len(tr_raw)} (v9_replay={kind_counts[0]}, new_agent={kind_counts[1]}) "
        f"val={len(va_raw)} epochs={epochs} wd_sp={wd_sp} T_init={v9_temp:.3f}",
        flush=True,
    )

    def _run_teacher_on_replay(batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        rep_np = (batch["row_kind"] == 0).numpy()
        if not rep_np.any():
            return None
        ids_np = batch["input_ids"].numpy()[rep_np].astype(np.int64)
        mask_np = batch["attention_mask"].numpy()[rep_np].astype(np.int64)
        cids_np = batch["char_ids"].numpy()[rep_np].astype(np.int64)
        outs = teacher_sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np, "char_ids": cids_np})
        return outs[0].astype(np.float32), outs[1].astype(np.float32), outs[2].astype(np.float32)

    kd_temp = 2.0
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        for ep in range(1, epochs + 1):
            tr_ds = ep1_ds if ep == 1 else _build_ds(tr_raw, augmentor, seed=1910 + ep)
            tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=batch_size, seed=1910 + ep)
            tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)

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
                micros = _split_microbatches(curr_batch, max_tok_budget=4096)
                b_tot = curr_batch["input_ids"].shape[0]
                rep_offset = 0

                step_base = 0.0
                step_char = 0.0
                step_kl = 0.0

                for mb in micros:
                    w = mb["input_ids"].shape[0] / b_tot
                    ids = mb["input_ids"].to(device)
                    mask = mb["attention_mask"].to(device)
                    bio_y = mb["bio_targets"].to(device)
                    rub_y = mb["rubric_targets"].to(device)
                    c_ids = mb["char_ids"].to(device)
                    c_tgt = mb["char_targets"].to(device)
                    c_msk = mb["char_masks"].to(device)
                    rk = mb["row_kind"].to(device)

                    rep_m = rk == 0
                    new_m = rk == 1
                    n_rep_mb = int(rep_m.sum().item())

                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                        em, r_l, c_logits = model.forward_with_char_boundaries(ids, mask, char_ids=c_ids)
                    assert c_logits is not None

                    base_loss = em.sum() * 0.0
                    char_loss = em.sum() * 0.0

                    if new_m.any():
                        nb, _, _ = model.compute_loss(em[new_m], r_l[new_m], bio_y[new_m], rub_y[new_m], mask[new_m])
                        nc = _compute_char_boundary_loss(c_logits[new_m], c_tgt[new_m], c_msk[new_m], bio_y[new_m])
                        base_loss = base_loss + 1.0 * nb
                        char_loss = char_loss + 1.0 * nc

                    if rep_m.any():
                        rb, _, _ = model.compute_loss(em[rep_m], r_l[rep_m], bio_y[rep_m], rub_y[rep_m], mask[rep_m])
                        rc = _compute_char_boundary_loss(c_logits[rep_m], c_tgt[rep_m], c_msk[rep_m], bio_y[rep_m])
                        base_loss = base_loss + 0.12 * rb
                        char_loss = char_loss + 0.12 * rc

                    kl_total = em.sum() * 0.0
                    if teacher_out is not None and n_rep_mb > 0:
                        t_em_np, t_rl_np, t_ch_np = teacher_out
                        t_em = torch.from_numpy(t_em_np[rep_offset : rep_offset + n_rep_mb]).to(device)
                        t_rl = torch.from_numpy(t_rl_np[rep_offset : rep_offset + n_rep_mb]).to(device)
                        t_ch = torch.from_numpy(t_ch_np[rep_offset : rep_offset + n_rep_mb]).to(device)
                        rep_offset += n_rep_mb

                        r_valid = bio_y[rep_m] != -100
                        if r_valid.any():
                            tok_kd = F.kl_div(
                                F.log_softmax(em[rep_m].float()[r_valid] / kd_temp, dim=-1),
                                F.softmax(t_em[r_valid] / kd_temp, dim=-1),
                                reduction="batchmean",
                            ) * (kd_temp ** 2)
                        else:
                            tok_kd = em.sum() * 0.0

                        s_rub = r_l[rep_m].float()
                        tp = torch.sigmoid(t_rl / kd_temp)
                        rub_kd = -(
                            tp * F.logsigmoid(s_rub / kd_temp)
                            + (1.0 - tp) * F.logsigmoid(-s_rub / kd_temp)
                        ).mean() * (kd_temp ** 2)

                        r_cmsk = c_msk[rep_m]
                        s_ch = c_logits[rep_m].float()
                        t_ch_p = torch.sigmoid(t_ch / kd_temp)
                        ch_bce = -(
                            t_ch_p * F.logsigmoid(s_ch / kd_temp)
                            + (1.0 - t_ch_p) * F.logsigmoid(-s_ch / kd_temp)
                        ) * (kd_temp ** 2)
                        char_kd = (ch_bce * r_cmsk).sum() / r_cmsk.sum().clamp(min=1.0)

                        crf_anchor = (
                            F.mse_loss(model.crf.transitions.float(), v9_trans)
                            + F.mse_loss(model.crf.start_transitions.float(), v9_start)
                            + F.mse_loss(model.crf.end_transitions.float(), v9_end)
                        )
                        kl_total = 2.00 * tok_kd + 3.00 * rub_kd + 1.00 * char_kd + 0.30 * crf_anchor

                    loss = (base_loss + 1.0 * char_loss + kl_total) * w
                    (loss / grad_accum).backward()
                    step_base += float(base_loss.item()) * w
                    step_char += float(char_loss.item()) * w
                    step_kl += float(kl_total.item()) * w

                run_base += step_base
                run_char += step_char
                run_kl += step_kl

                if step % grad_accum == 0 or next_batch is None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    with torch.no_grad():
                        for pg in optimizer.param_groups:
                            alpha_sp = pg["lr"] * wd_sp
                            for p in pg["params"]:
                                p0 = l2sp_map.get(id(p))
                                if p0 is not None:
                                    p.add_(p0 - p, alpha=alpha_sp)
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 300 == 0 or next_batch is None:
                    print(
                        f"  [Gen 19] ep={ep}/{epochs} step={step}/{len(tr_loader)} "
                        f"base={run_base/step:.4f} char={run_char/step:.4f} kl={run_kl/step:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

                curr_batch, curr_fut = next_batch, next_fut

            vl, vc, mix_acc, mix_ok, mix_tot = _evaluate(model, va_loader, device)
            print(
                f"==> [Gen 19] EP {ep} VAL | val_loss={vl:.4f} | val_char={vc:.4f} | "
                f"fused_byte_acc={mix_acc:.2f}% ({mix_ok}/{mix_tot}) | elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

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
    final_t = max(1.05, min(1.55, float(best_t)))
    model.rubric_temperature.fill_(final_t)

    out_ckpt = root / "checkpoints" / "gen_19_raw_single_tier_crf"
    model.save_checkpoint(
        out_ckpt,
        extra_meta={
            "generation": 19,
            "model_version": "v10_raw",
            "backbone": "jhu-clsp/mmBERT-base",
            "train_corpus": "gen19_agent_train.jsonl",
            "qat_reduce_range": True,
            "calibrated_temperature": round(final_t, 4),
            "raw_best_temperature": round(float(best_t), 4),
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    out_onnx = root / "checkpoints" / "gen_19_raw_onnx"
    print(f"[Gen 19] Calibrated T={final_t:.3f} (raw={best_t:.3f}) -> exporting {out_onnx}...", flush=True)
    meta = export_gen9_onnx_bundle(ckpt_dir=out_ckpt, out_dir=out_onnx, save_bf16_safetensors=True, generation=19)
    print(
        f"[DONE] Exported Gen 19 raw ONNX bundle -> {out_onnx} "
        f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
        flush=True,
    )
    return out_ckpt


def build_gen19_soups(root: Path, alphas: list[float]) -> None:
    """Build same-basin soups `alpha * gen19_raw + (1 - alpha) * v9` and export outlier-safe INT8 ONNX."""
    v9_ckpt = root / "checkpoints" / "gen_18_soup_50_50_single_tier_crf"
    g19_ckpt = root / "checkpoints" / "gen_19_raw_single_tier_crf"
    s_v9 = torch.load(v9_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    s_19 = torch.load(g19_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    cfg_19 = json.loads((g19_ckpt / "lacuna_config.json").read_text(encoding="utf-8"))
    t_v9 = float(json.loads((v9_ckpt / "lacuna_config.json").read_text(encoding="utf-8")).get("rubric_temperature", 1.24))
    t_19 = float(cfg_19.get("rubric_temperature", t_v9))

    for alpha in alphas:
        tag = f"{int(round(alpha * 100))}_{int(round((1.0 - alpha) * 100))}"
        ckpt_dir = root / "checkpoints" / f"gen_19_soup_{tag}_single_tier_crf"
        onnx_dir = root / "checkpoints" / f"gen_19_soup_{tag}_onnx"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd = {
            k: (
                (alpha * s_19[k].float() + (1.0 - alpha) * s_v9[k].float()).to(s_19[k].dtype)
                if s_19[k].is_floating_point()
                else s_19[k]
            )
            for k in s_19
        }
        soup_t = alpha * t_19 + (1.0 - alpha) * t_v9
        if "rubric_temperature" in sd:
            sd["rubric_temperature"] = torch.tensor(soup_t, dtype=sd["rubric_temperature"].dtype)
        cfg = dict(cfg_19)
        cfg["variant"] = f"gen19_soup_{tag}"
        cfg["soup_weights"] = {"gen19_raw": alpha, "v9": round(1.0 - alpha, 4)}
        cfg["rubric_temperature"] = round(soup_t, 4)
        torch.save(sd, ckpt_dir / "model_state.pt")
        (ckpt_dir / "lacuna_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        meta = export_gen9_onnx_bundle(ckpt_dir=ckpt_dir, out_dir=onnx_dir, save_bf16_safetensors=True, generation=19)
        print(
            f"[Gen 19 Soup {tag}] T={soup_t:.3f} -> {onnx_dir} "
            f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 19 AI-Agent Hardened LwF-QAT mmBERT-base Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=1.5)
    parser.add_argument("--replay-total", type=int, default=14000)
    parser.add_argument("--alphas", type=str, default="0.85,0.75,0.65", help="Comma-separated gen19_raw soup weights.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen19_agent_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen19_corpus(root, replay_total=args.replay_total)
    if args.phase in ("train", "all"):
        train_gen19_agent(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen19_soups(root, alphas)


if __name__ == "__main__":
    main()

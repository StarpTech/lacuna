"""Gen 14: Targeted 4-Way LwF-QAT Polish for Random 20-36 Char Entity IDs, Full-Span IBANs,
Realistic-Signature JWTs, and Single-Label Bearer/DB-URI Consistency.

Addresses every real-world weakness discovered in internal Leverage testing of v1.0.1 (`model-v2`)
while strictly anchoring all Gen 13 capabilities (100.0% syntax preservation, 0.31% Core-4 FPR,
88.64% All-16 Macro F1) via 4-way LwF-QAT against frozen `checkpoints/v2_onnx/model_int8.onnx`:

  1. Random 20-36 Character Entity IDs vs. Secrets (1:1 Exact-Token Minimal Pairs + Mixed Dual-Span):
     - Benign entity IDs across `userId`, `ownerId`, `orgId`, `workspaceId`, `channelId`, `threadId`,
       short chat mentions (`@Name <@id> wdyt`, `<@id> can you look?`, `@id`), bare JSON key-value lines
       (`"ownerId": "<id>"`), prose (`created by user <id> yesterday`), short share/entity URLs
       (`https://domain/s/<id>`, `/u/<id>`, `/users/<id>/profile`, `?userId=<id>`), YAML/TS/Python/SQL/logs
       across EN + DE/FR/ES/PT/JA/ZH/KO.
     - Paired 1:1 with the EXACT SAME random token in true secret contexts (`apiKey`, `clientSecret`,
       `accessToken`, `webhookSecret`, `password`, `Authorization: Bearer`, `?api_key=`, `?token=`),
       plus mixed examples containing BOTH benign 32-char IDs and a real secret in the same message.
  2. Exact Full-Span IBAN Boundaries (`DE89`..`DE99`, `FR`, `ES`, `GB`, `NL`, `AT`, `CH`, `IT`, `BE`):
     - Removes the 100 poisoned `DE89 3704 0044 0532 0130 00` format-reference negatives from Gen 13 replay
       (replacing them with abstract format schemas like `DEkk BBBB BBBB CCCC CCCC CC`) so country+check
       prefixes (`DE89`, `NL91 ABNA`) and trailing digits (`00`) are never dropped or split across labels.
     - Covers implicit transfer prose WITHOUT the literal word "IBAN" ("Überweisung an DE89 ... bis Freitag",
       "Transfer to ... by Friday") plus JSON, YAML, key=value, bare IBAN, and CSV.
  3. Unique-Signature JWTs with Simple/Numeric Payloads (`AUTH_BEARER_JWT`):
     - Restores detection on real-signature JWTs whose claims happen to use short/numeric `sub`/`name`
       fields (`{"sub":"1234567890","name":"John"}` + unique random signature), while preserving decoy
       rejection on documentation tutorials using the canonical jwt.io sample signature.
  4. Single-Label Contiguous Span Consistency for Opaque Bearer Tokens & Buried Log DB URIs:
     - Prevents mid-span label splitting on `curl -H 'Authorization: Bearer <opaque>'` (`AUTH_BEARER_JWT`)
       and multi-line server logs containing `dsn=postgres://user:pass@host:5432/db` (`DB_CONNECTION_URI`)
       surrounded by benign `req=<16-hex>` INFO lines.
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
from lacuna.onnx_crf_engine import OnnxCRFEngine
from lacuna.taxonomy import PolicyConfig
from training.run_gen6_pure_neural import _LengthGroupedBatchSampler
from training.run_gen10_experiments import _calibrate_temperature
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

_ALNUM_MIXED = string.ascii_letters + string.digits
_ALNUM_LOWER = string.ascii_lowercase + string.digits
_HEX_LOWER = "0123456789abcdef"
_NANOID_ALPHA = string.ascii_letters + string.digits + "_-"
_B64URL_ALPHA = string.ascii_letters + string.digits + "_-"
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _rand_entity_id(rng: random.Random) -> str:
    """Sample realistic modern app/SaaS random IDs (32-char alnum, lower-alnum, nanoid, ULID, hex)."""
    r = rng.random()
    if r < 0.50:
        # 32-char mixed-case alphanumeric (Better Auth / modern SaaS IDs)
        while True:
            tok = "".join(rng.choice(_ALNUM_MIXED) for _ in range(32))
            if any(c.isupper() for c in tok) and any(c.islower() for c in tok) and any(c.isdigit() for c in tok):
                return tok
    elif r < 0.72:
        # 32-char lowercase alphanumeric
        while True:
            tok = "".join(rng.choice(_ALNUM_LOWER) for _ in range(32))
            if any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
                return tok
    elif r < 0.84:
        # 21-36 char mixed/nanoid-style ID
        length = rng.choice([21, 24, 26, 28, 32, 36])
        alpha = _ALNUM_MIXED if rng.random() < 0.65 else _NANOID_ALPHA
        while True:
            tok = "".join(rng.choice(alpha) for _ in range(length))
            if tok[0].isalnum() and tok[-1].isalnum() and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
                return tok
    elif r < 0.92:
        # 26-char ULID (uppercase Crockford base32)
        return "01" + "".join(rng.choice(_CROCKFORD) for _ in range(24))
    else:
        # 32-char lowercase hex
        return "".join(rng.choice(_HEX_LOWER) for _ in range(32))


def _build_random_entity_id_contrastives(rng: random.Random) -> list[TrainExample]:
    """1:1 exact-token contrastive pairs + mixed dual-span examples for random 20-36 char IDs."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g14_eid_{tag}_{idx:05d}"

    id_fields = [
        "userId", "user_id", "ownerId", "owner_id", "orgId", "org_id",
        "workspaceId", "workspace_id", "teamId", "team_id", "channelId", "channel_id",
        "threadId", "thread_id", "messageId", "message_id", "projectId", "project_id",
        "taskId", "task_id", "memberId", "member_id", "accountId", "account_id",
        "authorId", "senderId", "recipientId", "createdBy", "updatedBy", "assigneeId",
        "actorId", "documentId", "fileId", "runId", "agentId", "chatId", "roomId",
        "customerId", "recordId", "entityId", "nodeId", "objectId", "parentId",
        "replyTo", "requestId", "correlationId", "traceId", "spanId", "eventId", "jobId",
    ]
    domains = [
        "app.example.com", "workspace.acme.dev", "chat.internal.io",
        "portal.northwind.co", "team.contoso.dev", "notes.linear.example",
        "share.acme.computer", "docs.internal.dev",
    ]
    short_paths = ["s", "u", "c", "t", "m", "p", "d", "w", "r", "i"]
    path_nouns = [
        "users", "user", "members", "orgs", "org", "workspaces", "workspace",
        "teams", "channels", "channel", "threads", "thread", "messages", "message",
        "projects", "tasks", "docs", "files", "agents", "runs", "chats", "chat",
        "rooms", "items", "records", "issues", "spaces", "share",
    ]
    names = ["Alice", "Ben", "Clara", "Devon", "Elena", "Felix", "Hana", "Jules", "Lukas", "Maya", "Noah", "Sofia", "Tariq", "Mina"]
    channels = ["general", "engineering", "product", "ops", "design", "incidents", "launches"]
    short_pings = [
        "wdyt", "fyi", "ptal", "lgtm", "thoughts?", "can you check?",
        "can you look?", "mind taking a look?", "ping", "ready for review",
        "looks good", "any update?", "see above", "can you review this?",
    ]
    prose_verbs = [
        "created by user", "updated by user", "authored by user", "edited by user",
        "assigned to user", "approved by user", "opened by user", "resolved by user",
        "owned by member", "shared by author", "reviewed by actor", "invited by member",
    ]
    time_tails = ["yesterday", "today", "2 hours ago", "this morning", "on Monday", "last week", "just now", "in #general"]

    secret_fields = [
        ("apiKey", "AI_API_KEY"),
        ("api_key", "AI_API_KEY"),
        ("apiSecret", "SIGNING_APP_SECRET"),
        ("api_secret", "SIGNING_APP_SECRET"),
        ("clientSecret", "SIGNING_APP_SECRET"),
        ("client_secret", "SIGNING_APP_SECRET"),
        ("signingSecret", "SIGNING_APP_SECRET"),
        ("webhookSecret", "SIGNING_APP_SECRET"),
        ("webhook_secret", "SIGNING_APP_SECRET"),
        ("sessionSecret", "SIGNING_APP_SECRET"),
        ("accessToken", "DEV_CICD_TOKEN"),
        ("access_token", "DEV_CICD_TOKEN"),
        ("authToken", "DEV_CICD_TOKEN"),
        ("auth_token", "DEV_CICD_TOKEN"),
        ("refreshToken", "DEV_CICD_TOKEN"),
        ("privateToken", "DEV_CICD_TOKEN"),
        ("password", "GENERIC_PASSWORD_SECRET"),
        ("dbPassword", "GENERIC_PASSWORD_SECRET"),
        ("adminPassword", "GENERIC_PASSWORD_SECRET"),
        ("masterKey", "SIGNING_APP_SECRET"),
    ]
    pw_words_a = ["cobalt", "amber", "nordic", "velvet", "cedar", "quartz", "granite", "harbor"]
    pw_words_b = ["falcon", "ridge", "beacon", "meadow", "canyon", "summit", "delta", "spruce"]

    # 1. 1,800 exact-token 1:1 contrastive pairs (1,800 NEG + 1,800 POS = 3,600 rows)
    for i in range(1800):
        tok = _rand_entity_id(rng)
        tok2 = _rand_entity_id(rng)
        tok3 = _rand_entity_id(rng)
        fld = id_fields[i % len(id_fields)]
        fld2 = id_fields[(i * 7 + 3) % len(id_fields)]
        fld3 = id_fields[(i * 11 + 5) % len(id_fields)]
        dom = domains[i % len(domains)]
        sp = short_paths[i % len(short_paths)]
        noun1 = path_nouns[i % len(path_nouns)]
        noun2 = path_nouns[(i + 5) % len(path_nouns)]
        noun3 = path_nouns[(i + 9) % len(path_nouns)]
        person = names[i % len(names)]
        ch = channels[i % len(channels)]
        ping = short_pings[i % len(short_pings)]
        verb = prose_verbs[i % len(prose_verbs)]
        tail = time_tails[i % len(time_tails)]

        # --- Build NEG (benign entity ID) across 18 real-world shapes ---
        nmode = i % 18
        lang = "en"
        if nmode == 0:  # plain key: value (`userId: ...`, `ownerId: ...`)
            neg_txt = f"{fld}: {tok}"
        elif nmode == 1:  # bare JSON key-value line (no braces! `"ownerId": "..."`)
            neg_txt = f'"{fld}": "{tok}"'
        elif nmode == 2:  # ultra-short mention with @Name (`@Alice <@ID> wdyt`)
            neg_txt = f"@{person} <@{tok}> {ping}"
        elif nmode == 3:  # bare leading mention (`<@ID> can you look?`)
            neg_txt = f"<@{tok}> {ping}"
        elif nmode == 4:  # short single-letter share/entity URL (`https://domain/s/<ID>`)
            neg_txt = f"https://{dom}/{sp}/{tok}"
        elif nmode == 5:  # prose `created by user <ID> yesterday`
            neg_txt = f"{verb} {tok} {tail}"
        elif nmode == 6:  # multi-line plain key: value metadata
            neg_txt = f"{fld}: {tok}\n{fld2}: {tok2}\nchannel: #{ch}\nstatus: active"
        elif nmode == 7:  # chat mention @id + secondary <@id2>
            neg_txt = f"Assigned to @{tok} (cc <@{tok2}>) in #{ch} — {ping}"
        elif nmode == 8:  # longer URL paths with 1-3 random 32-char IDs
            if i % 2 == 0:
                neg_txt = f"https://{dom}/{noun1}/{tok}/profile"
            else:
                neg_txt = f"https://{dom}/{noun1}/{tok}/{noun2}/{tok2}/{noun3}/{tok3}"
        elif nmode == 9:  # URL query params with random 32-char IDs
            neg_txt = f"https://{dom}/{noun1}?{fld}={tok}&{fld2}={tok2}&tab=activity"
        elif nmode == 10:  # JSON object with userId / ownerId / orgId / id
            if i % 2 == 0:
                neg_txt = f'{{"{fld}": "{tok}", "{fld2}": "{tok2}", "name": "{person}", "role": "member"}}'
            else:
                neg_txt = f'{{\n  "id": "{tok}",\n  "type": "user",\n  "{fld2}": "{tok2}",\n  "displayName": "{person}"\n}}'
        elif nmode == 11:  # Markdown link + mention in chat message
            neg_txt = f"[@{person}](https://{dom}/{sp}/{tok}) replied in [#{ch}](https://{dom}/channels/{tok2}): {ping}"
        elif nmode == 12:  # TypeScript / JS / Python code referencing entity IDs
            if i % 2 == 0:
                neg_txt = f'const {fld} = "{tok}";\nconst {fld2} = "{tok2}";\nawait notifyUser({fld}, {fld2});'
            else:
                neg_txt = f'{fld} = "{tok}"\n{fld2} = "{tok2}"\nfetch_thread({fld}, {fld2})'
        elif nmode == 13:  # Structured log / HTTP access log
            if i % 2 == 0:
                neg_txt = f'[2026-12-23T14:22:10Z] INFO chat.event {fld}={tok} {fld2}={tok2} {fld3}={tok3} ok=true'
            else:
                neg_txt = f'GET /api/v1/{noun1}/{tok}/{noun2}/{tok2} HTTP/1.1 200 OK 14ms'
        elif nmode == 14:  # YAML / SQL with entity IDs
            if i % 2 == 0:
                neg_txt = f"actor:\n  {fld}: {tok}\n  {fld2}: {tok2}\n  name: {person}\n"
            else:
                neg_txt = f"SELECT id, name FROM {noun1} WHERE id = '{tok}' AND {fld2} = '{tok2}';"
        elif nmode == 15:  # Natural prose with backticks/parens
            if i % 2 == 0:
                neg_txt = f"Could you check why notifications paused for {fld} `{tok}` in thread `{tok2}`? {person} reported it in #{ch}."
            else:
                neg_txt = f"Please look up {fld} ({tok}) and {fld2} ({tok2}) — {person} asked in #{ch}."
        elif nmode == 16:  # Multilingual chat / mentions / userId (DE, ES, FR, JA, ZH, KO, PT)
            ml = i % 7
            if ml == 0:
                lang = "de"
                neg_txt = f"Hey <@{tok}>, kannst du dir https://{dom}/{sp}/{tok2} anschauen? (userId: {tok})"
            elif ml == 1:
                lang = "es"
                neg_txt = f"Hola <@{tok}>, revisa el mensaje en https://{dom}/{sp}/{tok2} cuando puedas."
            elif ml == 2:
                lang = "fr"
                neg_txt = f"Bonjour <@{tok}>, l'identifiant utilisateur {fld}: {tok2} a bien été ajouté au canal #{ch}."
            elif ml == 3:
                lang = "ja"
                neg_txt = f"<@{tok}> さん、ユーザーID {tok2} のスレッドを確認してもらえますか？"
            elif ml == 4:
                lang = "zh"
                neg_txt = f"请 <@{tok}> 查看用户 {fld}: {tok2} 在频道 #{ch} 的留言。"
            elif ml == 5:
                lang = "ko"
                neg_txt = f"<@{tok}> 님, 사용자 ID {tok2} 관련 스레드 확인 부탁드립니다."
            else:
                lang = "pt"
                neg_txt = f"Oi <@{tok}>, o {fld}: {tok2} já foi adicionado ao canal #{ch}."
        else:  # Table / list of benign entity IDs
            neg_txt = f"Active {noun1} in workspace {tok3}:\n- {fld}: {tok} ({person})\n- {fld}: {tok2} (guest)"

        out.append(
            _build(
                nid(f"neg_{nmode}"),
                lang,
                f"g14_entity_id_neg_{nmode}",
                [(neg_txt, None)],
                is_placeholder=True,
                source="gen14_entity_id_neg",
            )
        )

        # --- Build 1:1 matched POS using the EXACT SAME random token `tok` ---
        skey, slbl = secret_fields[i % len(secret_fields)]
        pmode = i % 9
        if pmode == 0:
            p_parts = [(f"{skey}: ", None), (tok, slbl)]
        elif pmode == 1:
            p_parts = [(f'"{skey}": "', None), (tok, slbl), ('"', None)]
        elif pmode == 2:
            p_parts = [(f'{{"{skey}": "', None), (tok, slbl), ('", "env": "production"}', None)]
        elif pmode == 3:
            p_parts = [("Authorization: Bearer ", None), (tok, "AUTH_BEARER_JWT")]
        elif pmode == 4:
            p_parts = [(f"https://{dom}/api/v1/export?api_key=", None), (tok, "AI_API_KEY")]
        elif pmode == 5:
            p_parts = [(f"https://{dom}/hooks/notify?token=", None), (tok, "DEV_CICD_TOKEN")]
        elif pmode == 6:
            p_parts = [(f'const {skey} = "', None), (tok, slbl), ('";', None)]
        elif pmode == 7:
            p_parts = [(f"export {skey.upper()}=", None), (tok, slbl)]
        else:
            p_parts = [(f"Use ", None), (tok, "GENERIC_PASSWORD_SECRET"), (f" as the {skey} to authenticate to {dom}.", None)]

        out.append(
            _build(
                nid(f"pos_{pmode}"),
                "en",
                f"g14_entity_id_pos_{pmode}",
                p_parts,
                source="gen14_entity_id_pos",
            )
        )

    # 2. 450 Mixed Dual-Span examples: benign 32-char IDs AND a real secret in the SAME text!
    for i in range(450):
        uid = _rand_entity_id(rng)
        cid = _rand_entity_id(rng)
        sec = _rand_entity_id(rng)
        pw = f"{rng.choice(pw_words_a)}-{rng.choice(pw_words_b)}-{rng.randint(100, 999)}!"
        dom = domains[i % len(domains)]
        sp = short_paths[i % len(short_paths)]
        skey, slbl = secret_fields[i % len(secret_fields)]
        m = i % 6
        if m == 0:
            parts = [
                (f'{{"userId": "{uid}", "ownerId": "{cid}", "{skey}": "', None),
                (sec, slbl),
                ('", "active": true}', None),
            ]
        elif m == 1:
            parts = [
                ("curl -H 'Authorization: Bearer ", None),
                (sec, "AUTH_BEARER_JWT"),
                (f"' https://{dom}/users/{uid}/channels/{cid}/messages", None),
            ]
        elif m == 2:
            parts = [
                (f"@{names[i % len(names)]} <@{uid}> here is the staging password ", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                (f" for https://{dom}/{sp}/{cid} — rotate after testing.", None),
            ]
        elif m == 3:
            parts = [
                (f"userId: {uid}\nownerId: {cid}\n{skey}: ", None),
                (sec, slbl),
                ("\nregion: eu-central-1", None),
            ]
        elif m == 4:
            parts = [
                (f"https://{dom}/{sp}/{uid}?channelId={cid}&api_key=", None),
                (sec, "AI_API_KEY"),
            ]
        else:
            parts = [
                (f"created by user {uid} yesterday — rotate {skey} ", None),
                (sec, slbl),
                (" before release", None),
            ]
        out.append(
            _build(
                nid(f"mixed_{m}"),
                "en",
                f"g14_entity_id_mixed_{m}",
                parts,
                source="gen14_entity_id_mixed",
            )
        )

    return out


def _make_iban(rng: random.Random, cc: str, force_de89: bool = False) -> tuple[str, str]:
    """Return (spaced_iban, compact_iban) with realistic country-specific IBAN structures."""
    chk = "89" if (cc == "DE" and force_de89) else f"{rng.randint(10, 98)}"
    if cc == "DE":
        groups = [
            f"{cc}{chk}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(0, 99):02d}",
        ]
    elif cc == "FR":
        groups = [
            f"{cc}{chk}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(100, 999)}",
        ]
    elif cc == "ES":
        groups = [
            f"{cc}{chk}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
        ]
    elif cc == "GB":
        bank = rng.choice(["NWBK", "BARC", "LOYD", "HBUK", "BUKB"])
        groups = [
            f"{cc}{chk}",
            bank,
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(10, 99)}",
        ]
    elif cc == "NL":
        bank = rng.choice(["ABNA", "INGB", "RABO", "BUNQ", "TRIO"])
        groups = [
            f"{cc}{chk}",
            bank,
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(0, 99):02d}",
        ]
    elif cc == "AT":
        groups = [
            f"{cc}{chk}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
        ]
    elif cc == "CH":
        groups = [
            f"{cc}{chk}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(0, 9)}",
        ]
    elif cc == "IT":
        cin = rng.choice(string.ascii_uppercase)
        groups = [
            f"{cc}{chk}",
            f"{cin}{rng.randint(100, 999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(100, 999)}",
        ]
    else:  # BE / SE / PL
        groups = [
            f"{cc}{chk}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
            f"{rng.randint(1000, 9999)}",
        ]
    spaced = " ".join(groups)
    compact = "".join(groups)
    return spaced, compact


def _build_iban_boundary_contrastives(rng: random.Random) -> list[TrainExample]:
    """Exact full-span IBAN positives (spaced & compact, implicit & explicit, DE89 + EU) + abstract format negs."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g14_iban_{tag}_{idx:05d}"

    countries = ["DE", "DE", "DE", "DE", "FR", "ES", "GB", "NL", "AT", "CH", "IT", "BE"]
    bics = ["COBADEFFXXX", "DEUTDEFFXXX", "BNPAFRPPXXX", "CAIXESBBXXX", "NWBKGB2LXXX", "ABNANL2AXXX"]
    holders = ["Anna Weber", "Lukas Meyer", "Sophie Laurent", "Carlos Ruiz", "Hannah Brooks", "Bram de Vries"]
    de_days = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Ende der Woche"]

    # 900 Full-Span IBAN Positives (single WEB_PII_SENSITIVE span covering full country code -> final digit!)
    for i in range(900):
        cc = countries[i % len(countries)]
        force_de89 = (cc == "DE") and (i % 4 == 0)
        spaced, compact = _make_iban(rng, cc, force_de89=force_de89)
        iban = compact if (i % 2 == 0) else spaced
        bic = bics[i % len(bics)]
        holder = holders[i % len(holders)]
        amt = rng.randint(45, 4800)
        day = de_days[i % len(de_days)]

        mode = i % 12
        lang = "en"
        if mode == 0:  # Bare IBAN alone
            parts = [(iban, "WEB_PII_SENSITIVE")]
        elif mode == 1:  # Implicit German wire transfer WITHOUT word "IBAN"
            lang = "de"
            parts = [(f"Überweisung an ", None), (iban, "WEB_PII_SENSITIVE"), (f" bis {day}", None)]
        elif mode == 2:  # Implicit English / DE / ES / FR payment without word "IBAN"
            sub = i % 4
            if sub == 0:
                lang = "de"
                parts = [(f"Bitte {amt} EUR an ", None), (iban, "WEB_PII_SENSITIVE"), (" überweisen.", None)]
            elif sub == 1:
                lang = "en"
                parts = [(f"Wire {amt} EUR to ", None), (iban, "WEB_PII_SENSITIVE"), (" by Friday.", None)]
            elif sub == 2:
                lang = "es"
                parts = [(f"Transferencia a ", None), (iban, "WEB_PII_SENSITIVE"), (" antes del viernes", None)]
            else:
                lang = "fr"
                parts = [(f"Virement vers ", None), (iban, "WEB_PII_SENSITIVE"), (" avant lundi", None)]
        elif mode == 3:  # JSON object (compact & spaced)
            parts = [
                (f'{{"account_holder": "{holder}", "iban": "', None),
                (iban, "WEB_PII_SENSITIVE"),
                (f'", "bic": "{bic}"}}', None),
            ]
        elif mode == 4:  # Minimal JSON
            parts = [('{"iban": "', None), (iban, "WEB_PII_SENSITIVE"), ('"}', None)]
        elif mode == 5:  # Key=value / env / YAML
            if i % 2 == 0:
                parts = [("IBAN=", None), (iban, "WEB_PII_SENSITIVE")]
            else:
                parts = [('bank:\n  iban: "', None), (iban, "WEB_PII_SENSITIVE"), (f'"\n  bic: "{bic}"\n', None)]
        elif mode == 6:  # English transfer prose with trailing period
            parts = [(f"Send payment of {amt} EUR to ", None), (iban, "WEB_PII_SENSITIVE"), (".", None)]
        elif mode == 7:  # English SEPA / payout prose
            parts = [(f"Please wire the refund for {holder} to IBAN ", None), (iban, "WEB_PII_SENSITIVE"), (f" (BIC {bic}).", None)]
        elif mode == 8:  # German chat / invoice with IBAN
            lang = "de"
            if i % 2 == 0:
                parts = [(f"Bitte überweise {amt} EUR auf meine IBAN ", None), (iban, "WEB_PII_SENSITIVE"), (".", None)]
            else:
                parts = [(f"Bankverbindung ({holder}): ", None), (iban, "WEB_PII_SENSITIVE"), (f", BIC {bic}", None)]
        elif mode == 9:  # Spanish chat / invoice
            lang = "es"
            parts = [(f"Por favor transfiere {amt} EUR a la cuenta IBAN ", None), (iban, "WEB_PII_SENSITIVE"), (".", None)]
        elif mode == 10:  # French chat / invoice
            lang = "fr"
            parts = [(f"Merci d'effectuer le virement de {amt} EUR vers l'IBAN ", None), (iban, "WEB_PII_SENSITIVE"), (".", None)]
        else:  # CSV / log row with trailing comma
            parts = [(f"payout,{holder},", None), (iban, "WEB_PII_SENSITIVE"), (f",{amt}.00,EUR", None)]

        out.append(
            _build(
                nid(f"pos_{cc.lower()}_{mode}"),
                lang,
                f"g14_iban_pos_{mode}",
                parts,
                is_critical=False,
                source="gen14_iban_pos",
            )
        )

    # 200 Clean Banking-Format Documentation Hard Negatives (abstract schemas only, never real-looking DE89!)
    for i in range(200):
        m = i % 5
        if m == 0:
            lang = "de"
            txt = (
                f"Format-Referenz ({i}): Eine deutsche IBAN besteht aus 22 Zeichen nach dem Schema "
                "DEkk BBBB BBBB CCCC CCCC CC (Ländercode, Prüfziffer, Bankleitzahl, Kontonummer). "
                "Bitte keine echten Kontodaten in Support-Tickets einfügen."
            )
        elif m == 1:
            lang = "en"
            txt = (
                f"SEPA Validation Spec #{i}: Validate IBAN length by country code (DE=22, FR=27, ES=24, NL=18, GB=22) "
                "using pattern CCkk BBBB CCCC XXXX before submitting a transfer. Placeholder: DE00 0000 0000 0000 0000 00."
            )
        elif m == 2:
            lang = "es"
            txt = (
                f"Guía de formato IBAN ({i}): En España el formato estándar es ESkk BBBB OOOO DD CCCCCCCCCC "
                "(24 caracteres). Nunca compartas datos bancarios reales en el chat."
            )
        elif m == 3:
            lang = "fr"
            txt = (
                f"Référence IBAN ({i}) : En France, le format comporte 27 caractères (FRkk BBBB BGGG GGCC CCCC CCCC CKK). "
                "Utilisez un exemple fictif FR00 0000 0000 0000 0000 0000 000 pour la documentation."
            )
        else:
            lang = "en"
            txt = (
                f'Invoice summary #{rng.randint(10000, 99999)}: vendor="Nordic Cloud GmbH", '
                f'bic="{bics[i % len(bics)]}", currency="EUR", status="paid", ref="SEPA-2026-{rng.randint(1000,9999)}".'
            )
        out.append(
            _build(
                nid(f"neg_{lang}_{m}"),
                lang,
                f"g14_iban_neg_{m}",
                [(txt, None)],
                is_placeholder=True,
                source="gen14_iban_neg",
            )
        )

    return out


def _build_jwt_and_single_span_consistency_contrastives(rng: random.Random) -> list[TrainExample]:
    """Fix unique-signature simple-payload JWTs + single-label opaque Bearer tokens + buried log DB URIs."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g14_cons_{tag}_{idx:05d}"

    # 1. 360 Real-Signature JWTs with Simple/Numeric Payloads (`sub: "1234567890"`, short names, etc.)
    #    Always paired with unique random 43-char base64url signatures!
    first_names = ["John", "Alice", "Bob", "Elena", "Max", "Clara", "Sam", "Nina", "Leo", "Tessa"]
    subs = ["1234567890", "0987654321", "1122334455", "4200192837", "9988776655", "user_4821", "usr_10492"]
    algs = ["HS256", "HS384", "HS512", "RS256", "ES256"]

    for i in range(360):
        hdr = _b64url_json({"alg": algs[i % len(algs)], "typ": "JWT"})
        sub = "1234567890" if (i % 2 == 0) else rng.choice(subs)
        nm = first_names[i % len(first_names)]
        if i % 3 == 0:
            payload_obj: dict[str, Any] = {"sub": sub, "name": nm}
        elif i % 3 == 1:
            payload_obj = {"sub": sub, "name": nm, "iat": rng.randint(1700000000, 1790000000)}
        else:
            payload_obj = {"sub": sub, "name": f"{nm} {rng.choice(['K.', 'Weber', 'Ruiz', 'Chen'])}", "role": rng.choice(["admin", "member", "service"])}
        pay = _b64url_json(payload_obj)
        sig = "".join(rng.choice(_B64URL_ALPHA) for _ in range(43))
        jwt = f"{hdr}.{pay}.{sig}"

        fmt = i % 6
        if fmt == 0:
            parts = [("token: ", None), (jwt, "AUTH_BEARER_JWT")]
        elif fmt == 1:
            parts = [("Authorization: Bearer ", None), (jwt, "AUTH_BEARER_JWT")]
        elif fmt == 2:
            parts = [('{"token": "', None), (jwt, "AUTH_BEARER_JWT"), ('"}', None)]
        elif fmt == 3:
            parts = [(f"curl -H 'Authorization: Bearer ", None), (jwt, "AUTH_BEARER_JWT"), ("' https://api.example.com/v1/me", None)]
        elif fmt == 4:
            parts = [(f"export AUTH_TOKEN=", None), (jwt, "AUTH_BEARER_JWT")]
        else:
            parts = [(f"Use this JWT to call staging: ", None), (jwt, "AUTH_BEARER_JWT")]
        out.append(_build(nid(f"jwt_pos_{fmt}"), "en", "g14_jwt_simple_pos", parts, source="gen14_jwt_pos"))

    # 80 Explicit JWT Documentation Tutorial Decoys (canonical public jwt.io signature in doc prose)
    jwt_io_public = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    for i in range(80):
        m = i % 4
        if m == 0:
            txt = f"# Documentation example #{i} from jwt.io debugger (public sample token, not a secret):\n# {jwt_io_public}"
        elif m == 1:
            txt = f"Unit test fixture #{i} (jwt.io RFC 7519 sample): const SAMPLE_JWT = \"{jwt_io_public}\"; // public example"
        elif m == 2:
            txt = f"JWT format tutorial ({i}): header.payload.signature — e.g. eyJhbGciOiJIUzI1NiJ9.<base64-payload>.<hmac-signature>"
        else:
            txt = f"Example placeholder JWT ({i}): Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.EXAMPLE_PAYLOAD.EXAMPLE_SIGNATURE"
        out.append(_build(nid(f"jwt_neg_{m}"), "en", "g14_jwt_doc_neg", [(txt, None)], is_placeholder=True, source="gen14_jwt_neg"))

    # 2. 300 Single-Label Opaque Bearer Tokens (`curl -H 'Authorization: Bearer <opaque>'` -> single AUTH_BEARER_JWT!)
    endpoints = ["/v1/me", "/v1/projects", "/v2/account", "/api/users", "/graphql", "/v1/events"]
    for i in range(300):
        length = rng.choice([32, 36, 40, 43, 48, 56])
        alpha = _ALNUM_MIXED if i % 2 == 0 else _B64URL_ALPHA
        while True:
            btok = "".join(rng.choice(alpha) for _ in range(length))
            if btok[0].isalnum() and btok[-1].isalnum() and any(c.isupper() for c in btok) and any(c.islower() for c in btok) and any(c.isdigit() for c in btok):
                break
        ep = endpoints[i % len(endpoints)]
        m = i % 5
        if m == 0:
            parts = [("curl -H 'Authorization: Bearer ", None), (btok, "AUTH_BEARER_JWT"), (f"' https://api.example.com{ep}", None)]
        elif m == 1:
            parts = [('curl -s -H "Authorization: Bearer ', None), (btok, "AUTH_BEARER_JWT"), (f'" https://api.internal.dev{ep}', None)]
        elif m == 2:
            parts = [("Authorization: Bearer ", None), (btok, "AUTH_BEARER_JWT")]
        elif m == 3:
            parts = [('headers = {"Authorization": "Bearer ', None), (btok, "AUTH_BEARER_JWT"), ('"}', None)]
        else:
            parts = [("Bearer ", None), (btok, "AUTH_BEARER_JWT"), (f" failed with 403 on {ep}", None)]
        out.append(_build(nid(f"bearer_{m}"), "en", "g14_single_bearer", parts, source="gen14_single_bearer"))

    # 3. 300 Multi-Line Logs with Buried Single-Label `DB_CONNECTION_URI` + Benign `req=<16-hex>` Lines
    schemes = ["postgres", "postgresql", "mysql", "redis", "mongodb"]
    hosts = ["db.internal:5432/app", "pg-prod.internal:5432/core", "mysql.svc.local:3306/orders", "cache.internal:6379/0", "mongo.internal:27017/events"]
    users = ["svc", "app_rw", "billing", "worker", "admin"]
    w1 = ["plinth", "falcon", "cedar", "quartz", "harbor", "amber", "granite", "nordic"]
    w2 = ["Oak", "Pine", "Wolf", "Peak", "Vale", "Moor", "Cove", "Crest"]
    syms = ["!", "@", "#", "_", "-", "$"]

    for i in range(300):
        scheme = schemes[i % len(schemes)]
        host = hosts[i % len(hosts)]
        user = users[i % len(users)]
        pw = f"{rng.choice(string.ascii_uppercase)}{rng.choice(string.ascii_lowercase)}{rng.randint(1,9)}{rng.choice(syms)}{rng.choice(w1)}-{rng.choice(w2)}"
        if scheme == "redis" and i % 2 == 0:
            uri = f"redis://:{pw}@{host}"
        else:
            uri = f"{scheme}://{user}:{pw}@{host}"

        # Build compact 6-14 line log chunk (fits cleanly in single window & mirrors runtime chunk!)
        n_before = rng.randint(2, 6)
        n_after = rng.randint(2, 6)
        base_item = rng.randint(100, 900)
        pre_lines = []
        for k in range(n_before):
            req = "".join(rng.choice(_HEX_LOWER) for _ in range(16))
            pre_lines.append(
                f"2026-12-23T14:{10+k:02d}:{10+k:02d}Z INFO req={req} path=/v1/items/{base_item+k} status=200 dur={rng.randint(2,95)}ms\n"
            )
        post_lines = []
        for k in range(n_after):
            req = "".join(rng.choice(_HEX_LOWER) for _ in range(16))
            post_lines.append(
                f"2026-12-23T14:{20+k:02d}:{20+k:02d}Z INFO req={req} path=/v1/items/{base_item+n_before+1+k} status=200 dur={rng.randint(2,95)}ms\n"
            )
        err_key = rng.choice(["dsn=", "DATABASE_URL=", "uri=", "conn="])
        parts = [
            ("".join(pre_lines) + f"2026-12-23T14:19:31Z ERROR db connect failed {err_key}", None),
            (uri, "DB_CONNECTION_URI"),
            ("\n" + "".join(post_lines).rstrip("\n"), None),
        ]
        out.append(_build(nid(f"loguri_{i % 5}"), "en", "g14_log_db_uri", parts, is_critical=True, source="gen14_log_db_uri"))

        # Paired clean log with ONLY benign `req=<16-hex>` lines (1/3 ratio -> 100 clean logs)
        if i % 3 == 0:
            clean_txt = "".join(pre_lines + post_lines).rstrip("\n")
            out.append(_build(nid("logclean"), "en", "g14_log_clean", [(clean_txt, None)], is_placeholder=True, source="gen14_log_clean"))

    return out


def build_gen14_corpus(root: Path, seed: int = 20261223) -> list[TrainExample]:
    rng = random.Random(seed)
    eval_hashes = _load_extended_eval_hashes(root)
    print(f"[Gen 14 Leakage Shield] Loaded {len(eval_hashes)} locked eval hashes across ALL eval suites + raw dumps.", flush=True)

    g13_raw = load_train_dataset(root / "data" / "gen13_pure_train.jsonl")
    dropped_de89 = 0
    base_corpus: list[TrainExample] = []
    for ex in g13_raw:
        if _dh(ex.text) in eval_hashes:
            continue
        # Remove the 100 poisoned Bundesbank `DE89 3704 0044 0532 0130 00` format-doc negatives
        if ex.source == "gen13_fin_pii_neg" and "DE89 3704 0044 0532 0130 00" in ex.text:
            dropped_de89 += 1
            continue
        base_corpus.append(ex)

    seen_hashes = {_dh(ex.text) for ex in base_corpus}
    print(f"  [Gen 14 Replay] kept={len(base_corpus)} | removed_poisoned_de89_neg={dropped_de89}", flush=True)

    synth_raw = (
        _build_random_entity_id_contrastives(rng)
        + _build_iban_boundary_contrastives(rng)
        + _build_jwt_and_single_span_consistency_contrastives(rng)
    )
    synth_clean: list[TrainExample] = []
    for ex in synth_raw:
        h = _dh(ex.text)
        if h not in eval_hashes and h not in seen_hashes:
            seen_hashes.add(h)
            synth_clean.append(ex)

    # Live RSI Mining against frozen v2_onnx (model-v2 INT8 ONNX)!
    t0 = time.perf_counter()
    guard_v2 = OnnxCRFEngine(model_dir=root / "checkpoints" / "v2_onnx", onnx_file="model_int8.onnx")
    pol = PolicyConfig()

    print(f"[Gen 14 Live RSI Mining] Scoring v2_onnx INT8 on {len(synth_clean)} new contrastive docs...", flush=True)
    counts = Counter()
    mined_synth: list[TrainExample] = []
    for ex in synth_clean:
        dec = guard_v2.scan(ex.text, pol)
        pred_has = dec.action != "allow"
        gold_has = ex.rubric[0] == 1
        exact_ok = True
        if gold_has:
            gold_set = {(s.start, s.end, s.label) for s in ex.spans}
            pred_set = {(s.start, s.end, s.label) for s in dec.spans}
            exact_ok = (gold_set == pred_set)
        if gold_has and not pred_has:
            counts["NEW_FN"] += 1
            mined_synth.extend([ex] * 2)
        elif (not gold_has) and pred_has:
            counts["NEW_FP"] += 1
            mined_synth.extend([ex] * 2)
        elif gold_has and not exact_ok:
            counts["NEW_BOUNDARY_OR_LABEL_MISS"] += 1
            mined_synth.extend([ex] * 2)
        else:
            counts["NEW_OK"] += 1
            mined_synth.append(ex)
    del guard_v2
    print(f"  v2_onnx RSI mining done in {time.perf_counter()-t0:.1f}s -> {dict(counts)} (kept {len(mined_synth)})", flush=True)

    full = base_corpus + mined_synth
    leaks = sum(1 for ex in full if _dh(ex.text) in eval_hashes)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} rows overlapped locked eval suites!"

    out_path = root / "data" / "gen14_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(
        f"[Gen 14 Corpus] g13_replay={len(base_corpus)} + synth_mined={len(mined_synth)} "
        f"=> TOTAL={len(full)} | eval_overlap=0",
        flush=True,
    )
    return full


def train_gen14_lwf_qat(root: Path, epochs: int = 2) -> None:
    examples = load_train_dataset(root / "data" / "gen14_pure_train.jsonl")
    idxs = list(range(len(examples)))
    random.Random(1414).shuffle(idxs)
    val_n = max(1000, int(0.05 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    base_ckpt = root / "checkpoints" / "gen_13_single_tier_crf"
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
    print(f"[Gen 14 Init] Loaded {base_ckpt.name} | missing={len(missing)} | unexpected={len(unexpected)}", flush=True)
    model.rubric_temperature.fill_(1.0)
    model.to(device)

    # Frozen v2_onnx QAT INT8 ONNX teacher (3 outputs: emissions + rubric_logits + char_logits!)
    v2_dir = root / "checkpoints" / "v2_onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    teacher_sess = ort.InferenceSession(
        str(v2_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    v2_crf = np.load(v2_dir / "crf_params.npz")
    v2_trans = torch.tensor(v2_crf["transitions"], dtype=torch.float32, device=device)
    v2_start = torch.tensor(v2_crf["start_transitions"], dtype=torch.float32, device=device)
    v2_end = torch.tensor(v2_crf["end_transitions"], dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _Gen12CharBoundaryDataset([examples[i] for i in tr_idx], tok, max_length=768)
    va_ds = _Gen12CharBoundaryDataset([examples[i] for i in val_idx], tok, max_length=768)
    for item, ex_i in zip(tr_ds.items, tr_idx):
        item["is_new"] = examples[ex_i].source.startswith("gen14_")
    for item, ex_i in zip(va_ds.items, val_idx):
        item["is_new"] = examples[ex_i].source.startswith("gen14_")

    collate = _make_gen12_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1415)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1416)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    for p in model.parameters():
        p.requires_grad = True
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True)
    print(
        f"[Gen 14 LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} Linear layers | "
        f"train={len(tr_idx)} val={len(val_idx)} batches={len(tr_loader)} epochs={epochs}",
        flush=True,
    )

    head_params = [p for n, p in model.named_parameters() if ("char_ctx_proj" in n or "char_boundary_head" in n)]
    base_params = [p for n, p in model.named_parameters() if not ("char_ctx_proj" in n or "char_boundary_head" in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1.4e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 1.4e-4, "weight_decay": 0.01},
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

                # 4-way LwF Self-Distillation Anchor on v2_onnx replay rows (emissions + rubric + char_logits + CRF)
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

                    r_cmsk = c_msk[replay_mask]
                    s_ch = c_logits[replay_mask].float()
                    t_ch_p = torch.sigmoid(t_ch / kd_temp)
                    ch_bce = -(
                        t_ch_p * F.logsigmoid(s_ch / kd_temp)
                        + (1.0 - t_ch_p) * F.logsigmoid(-s_ch / kd_temp)
                    ) * (kd_temp ** 2)
                    char_kd = (ch_bce * r_cmsk).sum() / r_cmsk.sum().clamp(min=1.0)

                    crf_anchor = (
                        F.mse_loss(model.crf.transitions.float(), v2_trans)
                        + F.mse_loss(model.crf.start_transitions.float(), v2_start)
                        + F.mse_loss(model.crf.end_transitions.float(), v2_end)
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
                        f"    [Gen 14 LwF-QAT] ep={ep} step={step}/{len(tr_loader)} "
                        f"base={run_base/step:.4f} char={run_char/step:.4f} kl={run_kl/step:.4f} "
                        f"elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

                curr_batch, curr_fut = next_batch, next_fut

            # Validation (including exact mixed-token byte accuracy)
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
                f"  [Gen 14 LwF-QAT] Epoch {ep}/{epochs} | val_loss={v_loss/max(1, len(va_loader)):.4f} | "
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
    out_dir = root / "checkpoints" / "gen_14_single_tier_crf"
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 14,
            "variant": "gen14_entity_id32_iban_jwt_single_span_lwf_qat",
            "lwf_teacher": "v2_onnx/model_int8.onnx",
            "calibrated_temperature": best_t,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(
        f"  [Gen 14 Calibrated] T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s "
        "-> exporting checkpoints/gen_14_onnx...",
        flush=True,
    )
    export_gen9_onnx_bundle(
        ckpt_dir=out_dir,
        out_dir=root / "checkpoints" / "gen_14_onnx",
        save_bf16_safetensors=True,
        generation=14,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 14 Targeted LwF-QAT Polish")
    parser.add_argument("--phase", required=True, choices=["data", "train", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.phase in ("data", "all"):
        build_gen14_corpus(root)
    if args.phase in ("train", "all"):
        train_gen14_lwf_qat(root, epochs=args.epochs)


if __name__ == "__main__":
    main()

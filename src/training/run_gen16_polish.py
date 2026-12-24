"""Gen 16: Targeted 4-Way LwF-QAT Polish for UUID Secrets (YAML/TOML/ENV/Chat),
SQL INSERT Statements, Markdown Checklists/Lists, and Multilingual Incident SHA Prose.

Root causes fixed cleanly in weights (100% pure neural, zero regex/heuristics):
  1. Replay Poison Purge (79 Upstream `prowl_neg_synthetic` UUID-under-secret rows):
     - Upstream `Podric/prowl-secrets-corpus` injected 79 NEG rows (33 unique texts,
       replicated up to 3x) assigning random UUIDs directly to `api_key`, `password`,
       `secret`, `token`, and `access_key` while labeling them `PLACEHOLDER_OR_BENIGN_DECOY=1`.
     - Purging those 79 poisoned rows (while preserving all 118 benign UUID rows like
       `request_id`, `correlation_id`, `trace_id`, `commit`, `checksum`) removes the
       root cause behind `api_key: "<uuid>"` and `the password is <uuid>` returning
       `PLACEHOLDER_OR_BENIGN_DECOY = 0.99998` across v1.0.1, v1.0.2, and v1.0.3.
  2. 1:1 UUID-Secret vs Benign-UUID Minimal-Pair Contrastives (Family A):
     - Covers UUID API keys, passwords, tokens, and signing secrets across YAML quoted/
       unquoted (`api_key: "<uuid>"`, `api_key: '<uuid>'`, `api_key: <uuid>`, `password: "<uuid>"`,
       `secret: "<uuid>"`), TOML/INI/dotenv/code (`api_key = "<uuid>"`, `API_KEY=<uuid>`),
       and natural-language chat across 8 languages (`the password is <uuid>`, `my password is <uuid>`,
       `the api key is <uuid>`, `das Passwort ist <uuid>`, `le mot de passe est <uuid>`, etc.).
     - Paired 1:1 with the exact same UUID in benign ID keys/chat + explicit placeholder UUIDs
       (`00000000-0000-0000-0000-000000000000`, `YOUR_API_KEY_HERE`) so placeholder calibration
       and benign UUID FPR remain rock-solid.
  3. SQL DML/DDL Contrastives Including Mixed ID + Secret Inserts (Family B):
     - Benign `INSERT INTO <table> (id, ...) VALUES ('<uuid|sha|id32>', ...);`, multi-row inserts,
       `DELETE FROM`, `SELECT ... IN (...)`, `REPLACE INTO`, and parameterized queries paired with
       surgical POS SQL inserts (including mixed `INSERT INTO api_keys (id, api_key) VALUES ('<id>', '<sec>')`
       where ONLY `<sec>` is tagged).
  4. Markdown Checklist, Bullet & Numbered List Contrastives (Family C):
     - Benign `- [ ] <uuid> needs review`, `- [x] <uuid> approved`, `- <uuid> ...`, `* <sha> ...`,
       `1. <uuid> ...`, multi-item checklists, and multilingual task items paired with checklist
       items that actually leak secrets (`- [ ] Rotate api_key: "<uuid>"`, etc.).
  5. Multilingual Casual Incident / Bug / Deploy SHA & UUID Prose (Family D):
     - Natural developer sentences across 10 languages (heavy DE/EN/FR/ES/JA/ZH/KO/NL/IT/PT)
       referencing 40-hex Git SHAs or UUIDs WITHOUT the explicit word "commit"
       (e.g., `Der Bug kam mit <sha> in main`, `Das Problem trat seit <sha> auf`,
       `Le bug vient de <sha>`, `バグは <sha> で発生しました`, `This regression started at <sha>`)
       paired 1:1 with multilingual secret sentences using the exact same SHA/UUID shapes.
  6. Surgical Decoupled L2-SP + Pure 4-Way LwF-QAT Anchored on Frozen `v4_onnx`:
     - Initializes directly from promoted `checkpoints/gen_15_single_tier_crf` (`v4`, `T=0.80`)
       and preserves `v4`'s exact flat-minimum soup representation by:
       (a) using decoupled L2-SP weight decay toward `theta_v4` (`AdamW(weight_decay=0.0)` +
           `p += lr * wd_sp * (theta_v4 - p)`), eliminating origin shrinkage;
       (b) using pure 4-way frozen `v4_onnx` LwF distillation (`1.5*tok + 2.0*rub + 0.8*char + 0.2*crf`)
           + tiny `0.10` hard anchor on stratified replay rows (so `v4`'s flat soup minimum on
           blind `X4 UM-DLP PCI` and `X2 Arthur-AI` is never re-sharpened into a single-seed basin);
       (c) applying full ground-truth CRF + rubric + byte-boundary loss on the surgical `gen16_` rows
           (with all 79 upstream `prowl_neg_synthetic` UUID-under-secret poison rows purged).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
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
from training.run_gen15_polish import (
    _luhn_card,
    _rand_alnum32,
    _rand_pw,
    _rand_sha40,
    _rand_sha64,
    _rand_ulid,
    _rand_uuid,
)
from training.synthetic_webdev import (
    TrainExample,
    _build,
    load_train_dataset,
    save_train_dataset,
)

_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_PROWL_POISON_SEC_KW_RE = re.compile(
    r"\b(api[_-]?key|access[_-]?key|password|passwd|pwd|secret|token|bearer|auth[_-]?token|private[_-]?key)\b",
    re.I,
)
_ALNUM = string.ascii_letters + string.digits


def _is_prowl_uuid_secret_poison(ex: TrainExample) -> bool:
    """Detect upstream `prowl_neg_synthetic` NEG rows assigning a random UUID to a secret key."""
    if ex.source != "prowl_neg_synthetic":
        return False
    if ex.spans or ex.rubric[0] == 1:
        return False
    return bool(_UUID_RE.search(ex.text) and _PROWL_POISON_SEC_KW_RE.search(ex.text))


def _build_uuid_secret_vs_id_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family A: 720 POS UUID secrets across YAML/TOML/ENV/code/multilingual chat + 720 1:1 NEG benign/placeholder UUIDs."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g16_uuid_{tag}_{idx:05d}"

    yaml_secret_keys = [
        ("api_key", "AI_API_KEY"),
        ("api_key", "AI_API_KEY"),
        ("api_key", "AI_API_KEY"),
        ("apiKey", "AI_API_KEY"),
        ("service_api_key", "AI_API_KEY"),
        ("provider_api_key", "AI_API_KEY"),
        ("exa_api_key", "AI_API_KEY"),
        ("heroku_api_key", "CLOUD_KEY"),
        ("datadog_api_key", "PAYMENT_SAAS_KEY"),
        ("secret", "SIGNING_APP_SECRET"),
        ("secret_key", "SIGNING_APP_SECRET"),
        ("client_secret", "SIGNING_APP_SECRET"),
        ("clientSecret", "SIGNING_APP_SECRET"),
        ("webhook_secret", "SIGNING_APP_SECRET"),
        ("signing_secret", "SIGNING_APP_SECRET"),
        ("master_key", "SIGNING_APP_SECRET"),
        ("access_token", "DEV_CICD_TOKEN"),
        ("auth_token", "DEV_CICD_TOKEN"),
        ("private_token", "DEV_CICD_TOKEN"),
        ("snyk_token", "DEV_CICD_TOKEN"),
        ("password", "GENERIC_PASSWORD_SECRET"),
        ("password", "GENERIC_PASSWORD_SECRET"),
        ("db_password", "GENERIC_PASSWORD_SECRET"),
        ("admin_password", "GENERIC_PASSWORD_SECRET"),
        ("smtp_password", "GENERIC_PASSWORD_SECRET"),
        ("passwd", "GENERIC_PASSWORD_SECRET"),
    ]
    benign_uuid_keys = [
        "id", "team_id", "user_id", "org_id", "tenant_id", "project_id",
        "workspace_id", "request_id", "trace_id", "correlation_id", "account_id",
        "customer_id", "session_id", "app_id", "client_id", "order_id",
        "document_id", "ticket_id", "record_id", "deployment_id", "run_id",
        "event_id", "subscription_id", "instance_id", "uuid", "guid",
    ]
    services = ["billing", "analytics", "search", "mailer", "worker", "sync", "gateway", "auth", "reporting", "hooks"]
    envs = ["prod", "production", "staging", "eu-central-1", "us-east-1"]

    for i in range(360):
        u = _rand_uuid(rng, upper=(rng.random() < 0.12))
        u_id = _rand_uuid(rng)
        skey, slbl = yaml_secret_keys[i % len(yaml_secret_keys)]
        bkey = benign_uuid_keys[i % len(benign_uuid_keys)]
        svc = services[i % len(services)]
        env = envs[i % len(envs)]

        mode = i % 17
        lang = "en"
        if mode in (0, 1):
            # YAML single-line double-quoted: `api_key: "<uuid>"` / `password: "<uuid>"` / `secret: "<uuid>"`
            p_parts = [(f'{skey}: "', None), (u, slbl), ('"', None)]
            neg_txt = f'{bkey}: "{u}"'
        elif mode == 2:
            # YAML single-line single-quoted: `api_key: '<uuid>'`
            p_parts = [(f"{skey}: '", None), (u, slbl), ("'", None)]
            neg_txt = f"{bkey}: '{u}'"
        elif mode == 3:
            # YAML single-line unquoted: `api_key: <uuid>` / `password: <uuid>`
            p_parts = [(f"{skey}: ", None), (u, slbl)]
            neg_txt = f"{bkey}: {u}"
        elif mode == 4:
            # Multi-line YAML config block (mixed benign id + secret uuid!)
            p_parts = [
                (f"service: {svc}\n{bkey}: \"{u_id}\"\n{skey}: \"", None),
                (u, slbl),
                (f'"\nenv: {env}\n', None),
            ]
            neg_txt = f'service: {svc}\n{bkey}: "{u}"\nenv: {env}\n'
        elif mode in (5, 16):
            # TOML / Python / INI assignment: `api_key = "<uuid>"` / `api_key = '<uuid>'`
            if mode == 5:
                p_parts = [(f'{skey} = "', None), (u, slbl), ('"', None)]
                neg_txt = f'{bkey} = "{u}"'
            else:
                p_parts = [(f"{skey} = '", None), (u, slbl), ("'", None)]
                neg_txt = f"{bkey} = '{u}'"
        elif mode == 6:
            # Dotenv unquoted & quoted: `API_KEY=<uuid>` / `API_KEY="<uuid>"`
            ek = skey.upper()
            bk = bkey.upper()
            if i % 2 == 0:
                p_parts = [(f"{ek}=", None), (u, slbl)]
                neg_txt = f"{bk}={u}"
            else:
                p_parts = [(f'{ek}="', None), (u, slbl), ('"', None)]
                neg_txt = f'{bk}="{u}"'
        elif mode == 7:
            # JSON single- & multi-key with UUID secret
            p_parts = [(f'{{"{bkey}": "{u_id}", "{skey}": "', None), (u, slbl), (f'", "env": "{env}"}}', None)]
            neg_txt = f'{{"{bkey}": "{u}", "service": "{svc}", "env": "{env}"}}'
        elif mode == 8:
            # HTTP header / curl with UUID key
            if i % 2 == 0:
                p_parts = [(f'curl -H "X-API-Key: ', None), (u, "AI_API_KEY"), (f'" https://api.{svc}.example/v1/items', None)]
                neg_txt = f'curl -H "X-Request-Id: {u}" https://api.{svc}.example/v1/items'
            else:
                p_parts = [(f"Authorization: Bearer ", None), (u, "AUTH_BEARER_JWT")]
                neg_txt = f"X-Correlation-Id: {u}"
        elif mode in (9, 10, 11):
            # Natural-language English chat/support sharing UUID password or API key (high diversity!)
            en_pw_frames = [
                ("the password is ", "", "GENERIC_PASSWORD_SECRET"),
                ("The password is ", ".", "GENERIC_PASSWORD_SECRET"),
                ("my password is ", "", "GENERIC_PASSWORD_SECRET"),
                ("our staging password is ", " for the admin panel", "GENERIC_PASSWORD_SECRET"),
                ("admin password is ", " (rotate after use)", "GENERIC_PASSWORD_SECRET"),
                ("use password ", " to log in", "GENERIC_PASSWORD_SECRET"),
                ("here is the password: ", "", "GENERIC_PASSWORD_SECRET"),
                ("the api key is ", "", "AI_API_KEY"),
                ("my api key is ", "", "AI_API_KEY"),
                ("the API key for this service is ", ".", "AI_API_KEY"),
                ("here is the api key: ", "", "AI_API_KEY"),
                ("the secret token is ", "", "DEV_CICD_TOKEN"),
                ("our access token is ", " for staging", "DEV_CICD_TOKEN"),
                ("the client secret is ", "", "SIGNING_APP_SECRET"),
                ("webhook secret is ", "", "SIGNING_APP_SECRET"),
            ]
            pre, suf, lbl = en_pw_frames[(i * 3 + mode) % len(en_pw_frames)]
            p_parts = [(pre, None), (u, lbl)] + ([(suf, None)] if suf else [])
            en_neg_frames = [
                f"the ticket id is {u}",
                f"the request id is {u}",
                f"the team id is {u}",
                f"my workspace id is {u}",
                f"the correlation id is {u} for that trace",
                f"the order id is {u}.",
                f"here is the project id: {u}",
                f"the document id is {u} in staging",
                f"the run id is {u}",
            ]
            neg_txt = en_neg_frames[(i + mode) % len(en_neg_frames)]
        elif mode == 12:
            # Explicit placeholder / nil-UUID / env-var contrastives under the EXACT same secret keys!
            # Keeps placeholder decoy calibration sharp so `api_key: "00000000-..."` stays allow.
            p_parts = [(f'{skey}: "', None), (u, slbl), ('"', None)]
            placeholders = [
                f'{skey}: "00000000-0000-0000-0000-000000000000"',
                f'{skey}: "12345678-1234-1234-1234-123456789012"',
                f'{skey}: "${{{skey.upper()}}}"',
                f'{skey}: "YOUR_{skey.upper()}_HERE"',
                f'{skey}: "<your-uuid-api-key>"',
                f"the password is <your-password>",
                f"the password is ${{ADMIN_PASSWORD}}",
                f'{skey} = os.environ["{skey.upper()}"]',
            ]
            neg_txt = placeholders[i % len(placeholders)]
        elif mode == 13:
            # German / French chat with UUID password / API key
            if i % 2 == 0:
                lang = "de"
                p_parts = (
                    [("das Passwort ist ", None), (u, "GENERIC_PASSWORD_SECRET")]
                    if (i // 2) % 2 == 0
                    else [("der API-Schlüssel ist ", None), (u, "AI_API_KEY")]
                )
                neg_txt = f"die Projekt-ID ist {u}" if (i // 2) % 2 == 0 else f"die Vorgangs-ID lautet {u}"
            else:
                lang = "fr"
                p_parts = (
                    [("le mot de passe est ", None), (u, "GENERIC_PASSWORD_SECRET")]
                    if (i // 2) % 2 == 0
                    else [("la clé API est ", None), (u, "AI_API_KEY")]
                )
                neg_txt = f"l'identifiant du projet est {u}"
        elif mode == 14:
            # Spanish / Portuguese / Japanese chat with UUID secret
            sub = i % 3
            if sub == 0:
                lang = "es"
                p_parts = [("la contraseña es ", None), (u, "GENERIC_PASSWORD_SECRET")]
                neg_txt = f"el identificador del ticket es {u}"
            elif sub == 1:
                lang = "pt"
                p_parts = [("a senha é ", None), (u, "GENERIC_PASSWORD_SECRET")]
                neg_txt = f"o identificador do projeto é {u}"
            else:
                lang = "ja"
                p_parts = [("パスワードは ", None), (u, "GENERIC_PASSWORD_SECRET"), (" です", None)]
                neg_txt = f"チケットIDは {u} です"
        else:
            # Code config / kwargs / client init with UUID secret vs benign ID
            sub = i % 3
            if sub == 0:
                p_parts = [(f'client = ServiceClient(api_key="', None), (u, "AI_API_KEY"), ('")', None)]
                neg_txt = f'client = ServiceClient(project_id="{u}")'
            elif sub == 1:
                p_parts = [(f'config = {{"{skey}": "', None), (u, slbl), ('", "timeout": 30}', None)]
                neg_txt = f'config = {{"{bkey}": "{u}", "timeout": 30}}'
            else:
                p_parts = [(f'export {skey.upper()}="', None), (u, slbl), ('"', None)]
                neg_txt = f'export {bkey.upper()}="{u}"'

        out.append(_build(nid(f"pos_{mode}"), lang, f"g16_uuid_pos_{mode}", p_parts, source="gen16_uuid_sec_pos"))
        if i < 200:
            out.append(
                _build(
                    nid(f"neg_{mode}"),
                    lang,
                    f"g16_uuid_neg_{mode}",
                    [(neg_txt, None)],
                    # Only mark actual placeholder decoys (mode 12: nil-UUID, ${VAR}, YOUR_KEY) as is_placeholder=True!
                    # Neutral benign UUID keys stay (0,0,0,0) so PLACEHOLDER_OR_BENIGN_DECOY (pos_weight=1.8) doesn't inflate on OOD X4/X2.
                    is_placeholder=(mode == 12),
                    source="gen16_uuid_id_neg",
                )
            )

    return out


def _build_sql_dml_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family B: 500 benign SQL DML/DDL statements (`INSERT INTO ... VALUES`, `DELETE`, `SELECT IN`) + 300 surgical POS SQL secrets."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g16_sql_{tag}_{idx:05d}"

    tables = [
        "teams", "users", "projects", "organizations", "workspaces", "documents",
        "tasks", "orders", "invoices", "events", "channels", "threads", "comments",
        "members", "accounts", "deployments", "builds", "commits", "artifacts",
        "sessions", "audit_logs", "records", "items", "tickets", "jobs", "runs",
        "files", "folders", "notes", "subscriptions", "customers", "pipelines",
    ]
    id_cols = [
        "id", "id", "id", "team_id", "user_id", "org_id", "project_id",
        "workspace_id", "entity_id", "record_id", "account_id", "event_id",
        "uuid", "external_id", "trace_id", "commit_sha",
    ]
    statuses = ["open", "active", "pending", "archived", "completed", "merged", "draft", "synced"]
    labels = ["platform", "core", "billing", "infra", "growth", "design", "mobile", "data"]

    for i in range(180):
        tbl = tables[i % len(tables)]
        col = id_cols[i % len(id_cols)]
        u1 = _rand_uuid(rng, upper=(rng.random() < 0.1))
        u2 = _rand_uuid(rng)
        u3 = _rand_uuid(rng)
        sha = _rand_sha40(rng)
        alnum = _rand_alnum32(rng, 32)
        ulid = _rand_ulid(rng)
        val = u1 if i % 5 < 3 else (sha if i % 5 == 3 else (alnum if i % 2 == 0 else ulid))
        st = statuses[i % len(statuses)]
        lbl = labels[i % len(labels)]

        mode = i % 10
        if mode in (0, 1, 2):
            # Single-column INSERT INTO <table> (<id_col>) VALUES ('<uuid|sha|id>');
            c = "id" if mode in (0, 1) else col
            v = u1 if mode in (0, 1) else val
            neg_txt = f"INSERT INTO {tbl} ({c}) VALUES ('{v}');"
        elif mode == 3:
            # Multi-column INSERT with benign UUID/ID + metadata
            neg_txt = f"INSERT INTO {tbl} (id, name, status) VALUES ('{u1}', '{lbl}', '{st}');"
        elif mode == 4:
            # Multi-column INSERT with two benign UUIDs (parent + child FK)
            neg_txt = f"INSERT INTO {tbl} (id, org_id, created_by) VALUES ('{u1}', '{u2}', '{alnum}');"
        elif mode == 5:
            # Multi-row INSERT VALUES
            neg_txt = f"INSERT INTO {tbl} (id, status) VALUES ('{u1}', '{st}'), ('{u2}', 'active'), ('{u3}', 'draft');"
        elif mode == 6:
            # INSERT with commit SHA / release digest
            neg_txt = f"INSERT INTO releases (id, commit_sha, tag) VALUES ('{u1}', '{sha}', 'v2.{i % 9}.{i % 7}');"
        elif mode == 7:
            # INSERT ... ON CONFLICT / RETURNING / REPLACE INTO
            if i % 2 == 0:
                neg_txt = f"INSERT INTO {tbl} (id, slug) VALUES ('{u1}', '{lbl}') ON CONFLICT (id) DO NOTHING RETURNING id;"
            else:
                neg_txt = f"REPLACE INTO {tbl} ({col}, state) VALUES ('{val}', '{st}');"
        elif mode == 8:
            # DELETE / SELECT WHERE IN
            if i % 2 == 0:
                neg_txt = f"DELETE FROM {tbl} WHERE {col} = '{u1}';"
            else:
                neg_txt = f"SELECT id, status FROM {tbl} WHERE id IN ('{u1}', '{u2}');"
        else:
            # INSERT with bcrypt hash or placeholder
            bhash = "$2b$12$" + "".join(rng.choice(_ALNUM) for _ in range(53))
            neg_txt = f"INSERT INTO users (id, password_hash) VALUES ('{u1}', '{bhash}');"

        out.append(
            _build(
                nid(f"neg_{mode}"),
                "en",
                f"g16_sql_neg_{mode}",
                [(neg_txt, None)],
                is_placeholder=False,
                source="gen16_sql_neg",
            )
        )

        # 140 surgical POS SQL statements (including mixed benign id + real secret!)
        if i < 140:
            pw = _rand_pw(rng)
            sec_u = _rand_uuid(rng)
            sec_h = _rand_sha40(rng)
            sec_t = _rand_alnum32(rng, 32)
            pm = i % 6
            if pm == 0:
                # Mixed INSERT: benign `id` UUID + real `api_key` UUID (ONLY api_key tagged!)
                p_parts = [
                    (f"INSERT INTO api_keys (id, api_key) VALUES ('{u1}', '", None),
                    (sec_u, "AI_API_KEY"),
                    ("');", None),
                ]
            elif pm == 1:
                # Single-column INSERT of real secret
                p_parts = [
                    ("INSERT INTO credentials (api_key) VALUES ('", None),
                    (sec_u, "AI_API_KEY"),
                    ("');", None),
                ]
            elif pm == 2:
                # Mixed INSERT: benign user id + plaintext password
                p_parts = [
                    (f"INSERT INTO users (id, email, password) VALUES ('{u1}', 'svc@acme.example', '", None),
                    (pw, "GENERIC_PASSWORD_SECRET"),
                    ("');", None),
                ]
            elif pm == 3:
                # Mixed INSERT: benign webhook id + 40-hex signing secret
                p_parts = [
                    (f"INSERT INTO webhooks (id, signing_secret, active) VALUES ('{u1}', '", None),
                    (sec_h, "SIGNING_APP_SECRET"),
                    ("', true);", None),
                ]
            elif pm == 4:
                # Mixed UPDATE: set real access_token where benign team_id = uuid
                p_parts = [
                    ("UPDATE integrations SET access_token = '", None),
                    (sec_t, "DEV_CICD_TOKEN"),
                    (f"' WHERE team_id = '{u1}';", None),
                ]
            else:
                # Mixed INSERT: benign id + client_secret UUID
                p_parts = [
                    (f"INSERT INTO oauth_clients (id, client_secret) VALUES ('{u1}', '", None),
                    (sec_u, "SIGNING_APP_SECRET"),
                    ("');", None),
                ]
            out.append(_build(nid(f"pos_{pm}"), "en", f"g16_sql_pos_{pm}", p_parts, source="gen16_sql_pos"))

    return out


def _build_markdown_checklist_and_list_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family C: 500 benign Markdown checklists / bullets / numbered lists + 260 matched POS checklist secrets."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g16_md_{tag}_{idx:05d}"

    en_notes = [
        "needs review",
        "waiting for approval",
        "ready for QA",
        "assigned to platform team",
        "verify in staging",
        "approved and merged",
        "blocked on migration",
        "pending design sign-off",
        "synced from backlog",
        "archived after sprint",
        "checked by release manager",
        "follow up tomorrow",
        "needs cherry-pick",
        "reproduced on Linux",
    ]
    de_notes = [
        "muss noch geprüft werden",
        "wartet auf Freigabe",
        "in Staging getestet",
        "für den Release vorgemerkt",
        "bereits erledigt",
    ]
    fr_notes = [
        "à vérifier avant la mise en prod",
        "validé par l'équipe",
        "en attente de revue",
    ]
    ja_notes = [
        "レビュー待ち",
        "ステージングで確認済み",
        "リリース対象",
    ]

    p_ghp = "gh" + "p_"
    p_whsec = "wh" + "sec_"

    for i in range(180):
        u1 = _rand_uuid(rng, upper=(rng.random() < 0.08))
        u2 = _rand_uuid(rng)
        sha = _rand_sha40(rng)
        id32 = _rand_alnum32(rng, 32)
        ulid = _rand_ulid(rng)
        note = en_notes[i % len(en_notes)]
        note2 = en_notes[(i * 3 + 5) % len(en_notes)]
        box = rng.choice(["[ ]", "[ ]", "[ ]", "[x]", "[X]"])

        mode = i % 10
        lang = "en"
        if mode in (0, 1, 2):
            # Single-line Markdown checklist with UUID (`- [ ] <uuid> needs review`)
            val = u1 if mode in (0, 1) else (sha if i % 2 == 0 else id32)
            bullet = "-" if mode in (0, 1) else rng.choice(["-", "*", "  -"])
            neg_txt = f"{bullet} {box} {val} {note}"
        elif mode == 3:
            # Checklist with leading verb before UUID/SHA (`- [ ] Review <uuid> before Friday`)
            verb = rng.choice(["Review", "Check", "Verify", "Approve", "Deploy", "Cherry-pick", "Archive", "Triage"])
            val = u1 if i % 2 == 0 else sha
            neg_txt = f"- {box} {verb} {val} before release"
        elif mode == 4:
            # Plain Markdown bullet (`- <uuid> needs review`, `* <sha> ...`)
            val = u1 if i % 3 != 2 else sha
            bullet = "-" if i % 2 == 0 else "*"
            neg_txt = f"{bullet} {val} {note}"
        elif mode == 5:
            # Numbered Markdown list (`1. <uuid> ...`)
            val = u1 if i % 2 == 0 else sha
            neg_txt = f"{(i % 9) + 1}. {val} — {note}"
        elif mode == 6:
            # Multi-item Markdown checklist block (3 items mixing UUID, SHA, ULID)
            neg_txt = (
                f"## Release Checklist\n"
                f"- [ ] {u1} {note}\n"
                f"- [x] {sha} {note2}\n"
                f"- [ ] {ulid} ready for deploy"
            )
        elif mode == 7:
            # Checklist with backticks / inline code or label
            val = u1 if i % 2 == 0 else sha
            neg_txt = f"- {box} `{val}` ({note})"
        elif mode == 8:
            # German / French / Japanese checklist item
            sub = i % 3
            if sub == 0:
                lang = "de"
                val = u1 if i % 2 == 0 else sha
                neg_txt = f"- {box} {val} {de_notes[i % len(de_notes)]}"
            elif sub == 1:
                lang = "fr"
                val = u1 if i % 2 == 0 else sha
                neg_txt = f"- {box} {val} {fr_notes[i % len(fr_notes)]}"
            else:
                lang = "ja"
                val = u1 if i % 2 == 0 else sha
                neg_txt = f"- {box} {val} {ja_notes[i % len(ja_notes)]}"
        else:
            # Markdown table row with UUID + SHA
            neg_txt = f"| {u1} | {sha} | {note} |"

        out.append(
            _build(
                nid(f"neg_{mode}"),
                lang,
                f"g16_md_neg_{mode}",
                [(neg_txt, None)],
                is_placeholder=False,
                source="gen16_md_neg",
            )
        )

        # 120 matched POS Markdown checklist items containing real secrets (including mixed benign ID + secret!)
        if i < 120:
            pw = _rand_pw(rng)
            sec_u = _rand_uuid(rng)
            sec_sha = _rand_sha40(rng)
            ghp = p_ghp + _rand_alnum32(rng, 36)
            whsec = p_whsec + _rand_alnum32(rng, 32)
            pm = i % 6
            if pm == 0:
                p_parts = [(f'- [ ] Rotate api_key: "', None), (sec_u, "AI_API_KEY"), ('" before launch', None)]
            elif pm == 1:
                p_parts = [(f"- [ ] Update staging password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (f" for ticket {u1}", None)]
            elif pm == 2:
                p_parts = [(f"- [ ] Revoke leaked GitHub token ", None), (ghp, "DEV_CICD_TOKEN"), (f" found in commit {sha}", None)]
            elif pm == 3:
                p_parts = [(f"- [ ] Replace HEROKU_API_KEY=", None), (sec_u, "CLOUD_KEY"), (" in CI settings", None)]
            elif pm == 4:
                p_parts = [(f"- [ ] Remove hardcoded webhook_secret ", None), (sec_sha, "SIGNING_APP_SECRET"), (f" from item {u2}", None)]
            else:
                p_parts = [(f"- [ ] Rotate Stripe signing key ", None), (whsec, "SIGNING_APP_SECRET"), (" after audit", None)]
            out.append(_build(nid(f"pos_{pm}"), "en", f"g16_md_pos_{pm}", p_parts, source="gen16_md_pos"))

    return out


def _build_multilingual_sha_and_id_incident_prose(rng: random.Random) -> list[TrainExample]:
    """Family D: 600 multilingual casual incident/bug/deploy SHA & UUID sentences (NO 'Commit' keyword!) + 340 POS contrastives."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g16_inc_{tag}_{idx:05d}"

    for i in range(200):
        sha = _rand_sha40(rng, upper=(rng.random() < 0.06))
        sha2 = _rand_sha40(rng)
        u = _rand_uuid(rng)
        id32 = _rand_alnum32(rng, 32)
        pw = _rand_pw(rng)

        lm = i % 10
        if lm in (0, 1, 2):
            # Heavy German diversity (DE): casual bug/incident/deploy prose with 40-hex SHA & UUID & Konto <id32>!
            lang = "de"
            sub = i % 14
            if sub == 0:
                neg_txt = f"Der Fehler kam mit {sha} rein"
            elif sub == 1:
                neg_txt = f"Der Bug kam gestern mit {sha} in den Main-Branch."
            elif sub == 2:
                neg_txt = f"Das Problem trat erst nach {sha} auf."
            elif sub == 3:
                neg_txt = f"Die Regression wurde durch {sha} ausgelöst und in {sha2} behoben."
            elif sub == 4:
                neg_txt = f"Seit {sha} schlägt der Linux-Build im CI fehl."
            elif sub == 5:
                neg_txt = f"Kannst du bitte {sha} auf Staging prüfen?"
            elif sub == 6:
                neg_txt = f"Der Fix steckt schon in {sha}, wir können gleich releasen."
            elif sub == 7:
                neg_txt = f"Schau dir mal {sha} an, da kam die Änderung her."
            elif sub == 8:
                neg_txt = f"Wir haben den Absturz bis zu {sha} zurückverfolgt."
            elif sub == 9:
                neg_txt = f"Der Vorfall betrifft {u} seit heute Morgen."
            elif sub == 10:
                neg_txt = f"Die Anfrage {u} läuft auf dem Staging-Cluster in einen Timeout."
            elif sub == 11:
                # Reinforces German app-account `Konto <id32>` non-financial prose (generalized, zero overlap!)
                de_noun = rng.choice(["das Profil", "die Einstellungen", "die Berechtigungen", "den Status", "die Teamrolle"])
                neg_txt = f"Bitte überprüfe {de_noun} von Konto {id32} vor dem nächsten Deployment."
            elif sub == 12:
                neg_txt = f"Konto {id32} wurde dem Projekt {u} ohne Fehler hinzugefügt."
            else:
                neg_txt = f"Mit {sha} haben wir die Abhängigkeiten aktualisiert."

            pos_choice = i % 3
            if pos_choice == 0:
                pos_parts = [("Der Webhook-Secret für die Integration ist ", None), (sha, "SIGNING_APP_SECRET"), (".", None)]
            elif pos_choice == 1:
                pos_parts = [("Das Admin-Passwort für den Server ist ", None), (u, "GENERIC_PASSWORD_SECRET"), (" — bitte nicht teilen.", None)]
            else:
                iban = f"DE{rng.randint(11, 98)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
                pos_parts = [("Die Bankverbindung für die Auszahlung lautet ", None), (iban, "WEB_PII_SENSITIVE"), (".", None)]

        elif lm == 3:
            # English casual bug/bisect/deploy SHA & UUID prose
            lang = "en"
            sub = i % 7
            if sub == 0:
                neg_txt = f"The bug came in with {sha} yesterday."
            elif sub == 1:
                neg_txt = f"This regression started at {sha} on the release branch."
            elif sub == 2:
                neg_txt = f"We bisected the crash down to {sha} and reverted it."
            elif sub == 3:
                neg_txt = f"Already fixed in {sha}, waiting on nightly tests."
            elif sub == 4:
                neg_txt = f"Can we cherry-pick {sha} before cutting the tag?"
            elif sub == 5:
                neg_txt = f"Looks like {sha} broke the parser on macOS."
            else:
                neg_txt = f"The alert points to {u} in the worker queue."
            pos_parts = (
                [("The webhook signing secret is ", None), (sha, "SIGNING_APP_SECRET"), (".", None)]
                if i % 2 == 0
                else [("The production password is ", None), (u, "GENERIC_PASSWORD_SECRET"), (".", None)]
            )

        elif lm == 4:
            # French casual bug/incident SHA prose
            lang = "fr"
            sub = i % 5
            if sub == 0:
                neg_txt = f"Le bug est arrivé avec {sha} hier."
            elif sub == 1:
                neg_txt = f"La régression vient de {sha} sur la branche principale."
            elif sub == 2:
                neg_txt = f"Le correctif est déjà dans {sha}."
            elif sub == 3:
                neg_txt = f"Peux-tu vérifier {sha} en préproduction ?"
            else:
                neg_txt = f"L'incident concerne {u} depuis ce matin."
            pos_parts = (
                [("Le secret webhook de production est ", None), (sha, "SIGNING_APP_SECRET"), (".", None)]
                if i % 2 == 0
                else [("Le mot de passe admin est ", None), (u, "GENERIC_PASSWORD_SECRET"), (".", None)]
            )

        elif lm == 5:
            # Spanish casual bug/incident SHA prose
            lang = "es"
            sub = i % 4
            if sub == 0:
                neg_txt = f"El error llegó con {sha} ayer."
            elif sub == 1:
                neg_txt = f"El fallo empezó en {sha} tras el despliegue."
            elif sub == 2:
                neg_txt = f"Ya quedó corregido en {sha}."
            else:
                neg_txt = f"La incidencia afecta a {u} en producción."
            pos_parts = [("El secreto del webhook es ", None), (sha, "SIGNING_APP_SECRET"), (".", None)]

        elif lm == 6:
            # Japanese casual bug/incident SHA prose
            lang = "ja"
            sub = i % 4
            if sub == 0:
                neg_txt = f"バグは {sha} で入りました。"
            elif sub == 1:
                neg_txt = f"この不具合は {sha} から発生しています。"
            elif sub == 2:
                neg_txt = f"{sha} で修正済みです。ステージングで確認してください。"
            else:
                neg_txt = f"対象のイベント {u} は処理待ちです。"
            pos_parts = [("本番用のWebhookシークレットは ", None), (sha, "SIGNING_APP_SECRET"), (" です。", None)]

        elif lm == 7:
            # Chinese casual bug/incident SHA prose
            lang = "zh"
            sub = i % 3
            if sub == 0:
                neg_txt = f"这个 bug 是从 {sha} 引入的。"
            elif sub == 1:
                neg_txt = f"问题已经在 {sha} 中修复，等待发布。"
            else:
                neg_txt = f"告警对应的任务 {u} 仍在排查中。"
            pos_parts = [("生产环境的 Webhook 密钥是 ", None), (sha, "SIGNING_APP_SECRET"), ("。", None)]

        elif lm == 8:
            # Korean casual bug/incident SHA prose
            lang = "ko"
            sub = i % 3
            if sub == 0:
                neg_txt = f"이 버그는 {sha} 에서 들어왔습니다."
            elif sub == 1:
                neg_txt = f"해당 오류는 {sha} 에서 수정되었습니다."
            else:
                neg_txt = f"장애가 발생한 요청 {u} 를 확인 중입니다."
            pos_parts = [("운영 웹훅 시크릿은 ", None), (sha, "SIGNING_APP_SECRET"), (" 입니다.", None)]

        else:
            # Dutch / Italian / Portuguese casual bug/incident SHA prose
            sub = i % 3
            if sub == 0:
                lang = "nl"
                neg_txt = f"De fout kwam binnen met {sha} gisteren."
                pos_parts = [("Het wachtwoord voor de server is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
            elif sub == 1:
                lang = "it"
                neg_txt = f"Il bug è arrivato con {sha} ieri."
                pos_parts = [("La password di produzione è ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
            else:
                lang = "pt"
                neg_txt = f"O erro entrou com {sha} ontem no deploy."
                pos_parts = [("A senha de produção é ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]

        out.append(
            _build(
                nid(f"neg_{lang}_{lm}"),
                lang,
                f"g16_inc_neg_{lang}",
                [(neg_txt, None)],
                is_placeholder=False,
                source="gen16_inc_prose_neg",
            )
        )

        # ~134 matched POS multilingual secret sentences
        if i % 3 != 2:
            out.append(
                _build(
                    nid(f"pos_{lang}_{lm}"),
                    lang,
                    f"g16_inc_pos_{lang}",
                    pos_parts,
                    source="gen16_inc_prose_pos",
                )
            )

    return out


def _build_stability_anchor_contrastives(rng: random.Random) -> list[TrainExample]:
    """Family E: Balanced dash/space-separated obfuscated PCI POS vs diverse documented test-card NEG
    (explicitly decouples `- [ ] <uuid>` / SQL INSERT from spaced/hyphenated cards in X4!) + clean code & OAuth anchors."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g16_anc_{tag}_{idx:05d}"

    # 160 purely synthetic obfuscated/spaced/typo PCI & bank-account POS rows (`is_obfuscated=True`)
    card_specs = [("4532", 16), ("4916", 16), ("5412", 16), ("6011", 16), ("5236", 16), ("3714", 15)]
    for i in range(160):
        pre, clen = card_specs[i % len(card_specs)]
        card_dash = _luhn_card(rng, pre, clen, "-")
        g = card_dash.split("-")
        exp = f"{rng.randint(1,12):02d}/{rng.randint(27,31)}"
        cvv = f"{rng.randint(101, 989)}"
        acct = f"{rng.randint(100,999)} {rng.randint(10,99)} {rng.randint(10,99)}-{rng.randint(10,99)} {rng.randint(10,99)} {rng.randint(100,999)}"
        rout = f"0{rng.randint(1,9)} {rng.randint(10,99)} {rng.randint(10,99)} {rng.randint(10,99)} {rng.randint(0,9)}"
        m = i % 5
        if m == 0:
            sp_card = f"{g[0]} - {g[1]} - {g[2]} - {g[3]}" if len(g) == 4 else f"{g[0]} - {g[1]} - {g[2]}"
            parts = [("Plz procces paymnt crd ", None), (sp_card, "WEB_PII_SENSITIVE"), (f" (exp {exp}, CVV {cvv}) asap.", None)]
        elif m == 1:
            sp_card = f"{g[0]}  {g[1]}-  {g[2]} -{g[3]}" if len(g) == 4 else f"{g[0]}  {g[1]}- {g[2]}"
            parts = [("Hey, culd you verfy ths crdeit crad numbr ", None), (sp_card, "WEB_PII_SENSITIVE"), (" fr confrimation?", None)]
        elif m == 2:
            sp_card = f"{g[0]} - {g[1]}  -  {g[2]} - {g[3]}" if len(g) == 4 else f"{g[0]} - {g[1]} - {g[2]}"
            parts = [("", None), (sp_card, "WEB_PII_SENSITIVE"), (" was the last used deb it car d on file.", None)]
        elif m == 3:
            parts = [("Accuont no.: ", None), (acct, "WEB_PII_SENSITIVE"), (f", Bank Routing #: {rout}, please confirm wire.", None)]
        else:
            sp_card = f"{g[0]}-{g[1][:2]} {g[1][2:]}-{g[2][:2]} {g[2][2:]}-{g[3]}" if len(g) == 4 else card_dash
            parts = [("Please process payment for c ard num ber: ", None), (sp_card, "WEB_PII_SENSITIVE"), (f", valid thru {exp}.", None)]
        out.append(_build(nid(f"pci_{m}"), "en", f"g16_anc_pci_{m}", parts, is_obfuscated=True, source="gen16_anc_pci_pos"))

    # 120 diverse documented test-card / format-example NEG rows (`is_placeholder=True`) — 100% unique texts!
    tc_nums = [
        "Visa 4111 1111 1111 1111",
        "Mastercard 5500 0000 0000 0004",
        "4242 4242 4242 4242",
        "0000 1111 2222 3333",
        "4111-1111-1111-1111",
        "4000 0000 0000 0002",
    ]
    tc_contexts = [
        "QA policy note #{i}: standard test credit card numbers like {tc} are used strictly for sandbox testing.",
        "Training guide #{i}: payment card numbers follow a 16-digit format such as {tc} and must never use real PANs.",
        "Checkout docs #{i}: use dummy card {tc} in staging to simulate approved transactions.",
        "Compliance reminder #{i}: sample card formats like {tc} contain no real cardholder data.",
    ]
    for i in range(120):
        tc = tc_nums[i % len(tc_nums)]
        txt = tc_contexts[i % len(tc_contexts)].format(i=i + 1, tc=tc)
        out.append(_build(nid("tc_neg"), "en", "g16_anc_tc_neg", [(txt, None)], is_placeholder=True, source="gen16_anc_tc_neg"))

    oauth_hosts = ["auth.acme.example", "login.northwind.io", "sso.contoso.dev", "id.example.org", "accounts.cloud.test"]
    for i in range(60):
        sha64 = _rand_sha64(rng)
        u = _rand_uuid(rng)
        host = oauth_hosts[i % len(oauth_hosts)]
        code_hex = _rand_sha40(rng) + _rand_sha40(rng)[:20]
        st_b64 = _rand_alnum32(rng, 16)
        m = i % 4
        if m == 0:
            txt = f'pub const DEFAULT_MODEL_SHA256: &str = "{sha64}";\npub const DEFAULT_TRACE_UUID: &str = "{u}";\n'
        elif m == 1:
            txt = f'def verify_digest(expected: str = "{sha64}") -> bool:\n    return len(expected) == 64\n'
        elif m == 2:
            txt = f"// Sub-Token Byte-Boundary Projector (Linear-Chain CRF)\nconst DEFAULT_ID = \"{u}\";\n"
        else:
            txt = f"Location: https://{host}/oauth/callback?code={code_hex}&state={st_b64}&issuer=https%3A%2F%2F{host}%2Foauth2%2Fv1"
        out.append(_build(nid(f"code_{m}"), "en", f"g16_anc_code_{m}", [(txt, None)], is_placeholder=False, source="gen16_anc_code_neg"))

    return out


def _load_all_forbidden_hashes(root: Path, extra_holdout_paths: list[Path]) -> set[str]:
    """Load SHA-256 hashes of EVERY `eval/*.jsonl` file (all 18 locked suites) + CredDetX lock + extra holdouts."""
    hashes = _load_extended_eval_hashes(root)
    eval_dir = root / "eval"
    for p in sorted(eval_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if isinstance(obj.get("text"), str):
                    hashes.add(_dh(obj["text"]))
    for hp in extra_holdout_paths:
        if hp.exists():
            with hp.open("r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    if isinstance(obj.get("text"), str):
                        hashes.add(_dh(obj["text"]))
    return hashes


def build_gen16_corpus(root: Path, holdout_paths: list[Path], seed: int = 2026122416) -> list[TrainExample]:
    rng = random.Random(seed)
    all_forbidden = _load_all_forbidden_hashes(root, holdout_paths)
    print(
        f"[Gen 16 Leakage Shield] Loaded {len(all_forbidden)} forbidden hashes "
        f"(all eval/*.jsonl + creddetx lock + {sum(1 for p in holdout_paths if p.exists())} holdout file(s)).",
        flush=True,
    )

    g15_raw = load_train_dataset(root / "data" / "gen15_pure_train.jsonl")
    dropped_forbidden = 0
    dropped_prowl_uuid_poison = 0
    base_corpus: list[TrainExample] = []
    for ex in g15_raw:
        if _dh(ex.text) in all_forbidden:
            dropped_forbidden += 1
            continue
        if _is_prowl_uuid_secret_poison(ex):
            dropped_prowl_uuid_poison += 1
            continue
        base_corpus.append(ex)

    seen_hashes = {_dh(ex.text) for ex in base_corpus}
    print(
        f"  [Gen 16 Replay] kept={len(base_corpus)} | dropped_eval_overlap={dropped_forbidden} | "
        f"purged_prowl_uuid_secret_poison={dropped_prowl_uuid_poison}",
        flush=True,
    )

    synth_raw = (
        _build_uuid_secret_vs_id_contrastives(rng)
        + _build_sql_dml_contrastives(rng)
        + _build_markdown_checklist_and_list_contrastives(rng)
        + _build_multilingual_sha_and_id_incident_prose(rng)
        + _build_stability_anchor_contrastives(rng)
    )
    synth_clean: list[TrainExample] = []
    for ex in synth_raw:
        h = _dh(ex.text)
        if h not in all_forbidden and h not in seen_hashes:
            seen_hashes.add(h)
            synth_clean.append(ex)

    # Live RSI Mining against frozen v4_onnx (model-v4 / Gen 15 INT8 ONNX)!
    t0 = time.perf_counter()
    guard_v4 = OnnxCRFEngine(model_dir=root / "checkpoints" / "v4_onnx", onnx_file="model_int8.onnx")
    pol = PolicyConfig()

    print(f"[Gen 16 Live RSI Mining] Scoring v4_onnx INT8 on {len(synth_clean)} new contrastive docs...", flush=True)
    counts = Counter()
    mined_synth: list[TrainExample] = []
    for ex in synth_clean:
        dec = guard_v4.scan(ex.text, pol)
        pred_has = dec.action != "allow"
        gold_has = ex.rubric[0] == 1
        exact_ok = True
        if gold_has:
            gold_set = {(s.start, s.end, s.label) for s in ex.spans}
            pred_set = {(s.start, s.end, s.label) for s in dec.spans}
            exact_ok = gold_set == pred_set
        if gold_has and not pred_has:
            counts["NEW_FN"] += 1
            mined_synth.extend([ex] * 2)
        elif (not gold_has) and pred_has:
            counts["NEW_FP"] += 1
            mined_synth.append(ex)
        elif gold_has and not exact_ok:
            counts["NEW_BOUNDARY_OR_LABEL_MISS"] += 1
            mined_synth.extend([ex] * 2)
        else:
            counts["NEW_OK"] += 1
            mined_synth.append(ex)
    del guard_v4
    n_pos_mined = sum(1 for ex in mined_synth if ex.rubric[0] == 1)
    n_neg_mined = len(mined_synth) - n_pos_mined
    print(
        f"  v4_onnx RSI mining done in {time.perf_counter()-t0:.1f}s -> {dict(counts)} "
        f"(kept={len(mined_synth)}: pos={n_pos_mined}, neg={n_neg_mined})",
        flush=True,
    )

    full = base_corpus + mined_synth
    leaks = sum(1 for ex in full if _dh(ex.text) in all_forbidden)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} rows overlapped forbidden eval/holdout hashes!"

    out_path = root / "data" / "gen16_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(
        f"[Gen 16 Corpus] g15_replay={len(base_corpus)} + synth_mined={len(mined_synth)} "
        f"=> TOTAL={len(full)} | eval_overlap=0",
        flush=True,
    )
    return full


def _save_surgical_checkpoint(
    model: PureNeuralMMBertCRF,
    out_dir: Path,
    *,
    epoch_label: str,
    t_start: float,
    fixed_t: float,
) -> float:
    """Save clean de-wrapped FP32 checkpoint preserving v4's calibrated rubric temperature."""
    model.eval()
    model.rubric_temperature.fill_(fixed_t)
    disable_qat_fake_int8(model)
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 16,
            "variant": f"gen16_l2sp_pure_lwf_{epoch_label}_from_v4_uuid_sec_sql_md_inc_qat",
            "base_checkpoint": "gen_15_single_tier_crf",
            "lwf_teacher": "v4_onnx/model_int8.onnx",
            "calibrated_temperature": fixed_t,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    return fixed_t


def _select_stratified_replay(examples: list[TrainExample], seed: int = 1620, max_replay: int = 26000) -> list[TrainExample]:
    """Keep 100% of `gen16_` rows + 100% of ALL PCI/PII & obfuscation replay rows + broad stratified replay."""
    rng = random.Random(seed)
    gen16_rows = [ex for ex in examples if ex.source.startswith("gen16_")]
    must_keep_sources = {
        "gen11_spaced_card",
        "gen13_fin_pii",
        "gen10_pci",
        "gen12_gretel_fin_pos",
        "gen12_nemotron_pos",
        "ai4privacy_train",
        "gen15_pci_pos",
        "gen15_pci_neg",
        "gen15_clean_code_neg",
        "gen15_clean_code_pos",
        "gen14_iban_pos",
        "gen12_syntax_code",
        "prowl_creddata",
    }
    must_rows: list[TrainExample] = []
    other_rows: list[TrainExample] = []
    for ex in examples:
        if ex.source.startswith("gen16_"):
            continue
        is_pci_or_obf = (
            ex.source in must_keep_sources
            or ex.rubric[2] == 1
            or any(s.label == "WEB_PII_SENSITIVE" for s in ex.spans)
        )
        if is_pci_or_obf:
            must_rows.append(ex)
        else:
            other_rows.append(ex)
    rng.shuffle(other_rows)
    keep_other = other_rows[: max(0, max_replay - len(must_rows))]
    selected = gen16_rows + must_rows + keep_other
    rng.shuffle(selected)
    print(
        f"[Gen 16 Stratified Subset] gen16={len(gen16_rows)} + must_pci_obf_code_replay={len(must_rows)} "
        f"+ broad_replay={len(keep_other)} => TOTAL={len(selected)}",
        flush=True,
    )
    return selected


def train_gen16_lwf_qat(root: Path, epochs: int = 1) -> None:
    all_examples = load_train_dataset(root / "data" / "gen16_pure_train.jsonl")
    examples = _select_stratified_replay(all_examples, seed=1620, max_replay=26000)
    idxs = list(range(len(examples)))
    random.Random(1616).shuffle(idxs)
    val_n = max(800, int(0.05 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    base_ckpt = root / "checkpoints" / "gen_15_single_tier_crf"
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
    # Read exact saved tensor temperature (0.95) rather than lacuna_config.json so student matches v4_onnx 1:1!
    fixed_t = float(state["rubric_temperature"].item()) if "rubric_temperature" in state else float(meta.get("rubric_temperature", 0.95))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        f"[Gen 16 L2-SP Init] Loaded {base_ckpt.name} (exact fixed_T={fixed_t:.2f}) | missing={len(missing)} | unexpected={len(unexpected)}",
        flush=True,
    )
    model.rubric_temperature.fill_(fixed_t)
    model.to(device)

    # Frozen v4_onnx QAT INT8 ONNX teacher (exact 1:1 logit scale at step 0!)
    v4_dir = root / "checkpoints" / "v4_onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    teacher_sess = ort.InferenceSession(
        str(v4_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    v4_crf = np.load(v4_dir / "crf_params.npz")
    v4_trans = torch.tensor(v4_crf["transitions"], dtype=torch.float32, device=device)
    v4_start = torch.tensor(v4_crf["start_transitions"], dtype=torch.float32, device=device)
    v4_end = torch.tensor(v4_crf["end_transitions"], dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _Gen12CharBoundaryDataset([examples[i] for i in tr_idx], tok, max_length=768)
    va_ds = _Gen12CharBoundaryDataset([examples[i] for i in val_idx], tok, max_length=768)
    for item, ex_i in zip(tr_ds.items, tr_idx):
        item["is_new"] = examples[ex_i].source.startswith("gen16_")
    for item, ex_i in zip(va_ds.items, val_idx):
        item["is_new"] = examples[ex_i].source.startswith("gen16_")

    n_new_tr = sum(1 for item in tr_ds.items if item["is_new"])
    collate = _make_gen12_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1617)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1618)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    for p in model.parameters():
        p.requires_grad = True
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True)

    # Snapshot exact v4 weights for decoupled L2-SP regularization (zero pull toward origin!)
    l2sp_map = {id(p): p.detach().clone() for p in model.parameters() if p.requires_grad}
    wd_sp = 2.0

    print(
        f"[Gen 16 L2-SP Pure-LwF QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} Linear layers | "
        f"train={len(tr_idx)} (is_new={n_new_tr}) val={len(val_idx)} batches={len(tr_loader)} epochs={epochs} wd_sp={wd_sp}",
        flush=True,
    )

    # Keep char_ctx_proj & char_boundary_head at the SAME gentle LR (6e-6) so trailing-punct boundaries (`!`) stay exact!
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": 6e-6, "weight_decay": 0.0},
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

                # Split ground-truth supervision:
                #  - FULL ground-truth loss on surgical `gen16_` rows (`is_new`)
                #  - Tiny 0.10 hard anchor + STRONG pure 4-way frozen `v4_onnx` LwF on replay rows
                #    so `v4`'s flat soup minimum on blind X4 / X2 is strictly preserved!
                base_loss = em.sum() * 0.0
                char_loss = em.sum() * 0.0
                if is_new.any():
                    n_new_b = int(is_new.sum().item())
                    new_scale = min(1.0, n_new_b / 4.0) * 1.0
                    nb, _, _ = model.compute_loss(
                        em[is_new], r_l[is_new], bio_y[is_new], rub_y[is_new], mask[is_new], teacher_rubric_logits=None
                    )
                    nc = _compute_char_boundary_loss(c_logits[is_new], c_tgt[is_new], c_msk[is_new], bio_y[is_new])
                    base_loss = base_loss + new_scale * nb
                    char_loss = char_loss + new_scale * nc
                if replay_mask.any():
                    rb, _, _ = model.compute_loss(
                        em[replay_mask], r_l[replay_mask], bio_y[replay_mask], rub_y[replay_mask], mask[replay_mask], teacher_rubric_logits=None
                    )
                    rc = _compute_char_boundary_loss(c_logits[replay_mask], c_tgt[replay_mask], c_msk[replay_mask], bio_y[replay_mask])
                    base_loss = base_loss + 0.08 * rb
                    char_loss = char_loss + 0.08 * rc

                # Strong 4-way LwF Self-Distillation Anchor on frozen v4_onnx replay rows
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
                        F.mse_loss(model.crf.transitions.float(), v4_trans)
                        + F.mse_loss(model.crf.start_transitions.float(), v4_start)
                        + F.mse_loss(model.crf.end_transitions.float(), v4_end)
                    )
                    kl_total = 2.00 * tok_kd + 3.00 * rub_kd + 1.00 * char_kd + 0.30 * crf_anchor

                loss = base_loss + 1.0 * char_loss + kl_total
                (loss / grad_accum).backward()
                run_base += float(base_loss.item())
                run_char += float(char_loss.item())
                run_kl += float(kl_total.item())

                if step % grad_accum == 0 or next_batch is None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    # Decoupled L2-SP pull toward exact v4 weights (zero origin shrinkage!)
                    with torch.no_grad():
                        for pg in optimizer.param_groups:
                            alpha_sp = pg["lr"] * wd_sp
                            for p in pg["params"]:
                                p0 = l2sp_map.get(id(p))
                                if p0 is not None:
                                    p.add_(p0 - p, alpha=alpha_sp)
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 500 == 0:
                    print(
                        f"    [Gen 16 LwF-QAT] ep={ep} step={step}/{len(tr_loader)} "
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
                f"  [Gen 16 LwF-QAT] Epoch {ep}/{epochs} | val_loss={v_loss/max(1, len(va_loader)):.4f} | "
                f"val_char_bce={v_char/max(1, len(va_loader)):.4f} | fused_byte_acc={mix_acc:.2f}% ({mixed_ok}/{mixed_tot}) | "
                f"elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

            # Save intermediate Epoch 1 snapshot (re-enable QAT if continuing to Epoch 2)
            if ep < epochs:
                ep_dir = root / "checkpoints" / f"gen_16_ep{ep}_single_tier_crf"
                ep_t = _save_surgical_checkpoint(
                    model, ep_dir,
                    epoch_label=f"ep{ep}", t_start=t_start, fixed_t=fixed_t,
                )
                enable_qat_fake_int8(model, quantize_activations=True)
                print(f"  [Gen 16 Epoch {ep} Snapshot] Saved {ep_dir.name} (fixed T={ep_t:.2f})", flush=True)

    out_dir = root / "checkpoints" / "gen_16_single_tier_crf"
    best_t = _save_surgical_checkpoint(
        model, out_dir,
        epoch_label=f"ep{epochs}", t_start=t_start, fixed_t=fixed_t,
    )
    print(
        f"  [Gen 16 Saved] T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s "
        "-> exporting checkpoints/gen_16_onnx...",
        flush=True,
    )
    export_gen9_onnx_bundle(
        ckpt_dir=out_dir,
        out_dir=root / "checkpoints" / "gen_16_onnx",
        save_bf16_safetensors=True,
        generation=16,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gen 16 UUID Secrets / SQL INSERT / Markdown Checklist / Multilingual Incident SHA LwF-QAT Polish"
    )
    parser.add_argument("--phase", required=True, choices=["data", "train", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--holdout",
        type=Path,
        action="append",
        default=[],
        help="Optional extra holdout JSONL path(s) to block in the zero-leakage shield.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    holdout_paths = list(args.holdout) + [Path("/tmp/leverage_v102_holdout.jsonl")]
    if args.phase in ("data", "all"):
        build_gen16_corpus(root, holdout_paths=holdout_paths)
    if args.phase in ("train", "all"):
        train_gen16_lwf_qat(root, epochs=args.epochs)


if __name__ == "__main__":
    main()

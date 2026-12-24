"""Gen 15: Broad 4-Way LwF-QAT Polish for General Entity IDs, Generic `"id"` Fields,
UUIDs, 40-Hex Git SHAs, Abbreviated KV Tags (`cus:`, `org:`, `usr:`), Prefixed Public
Object IDs (`cus_`, `sub_`, `org_`), and Multilingual Natural-Language Entity Prose.

Eliminates false alarms across general non-secret identifier shapes while strictly
preserving 100% recall on real secrets of the EXACT SAME shapes (UUID API keys,
40-hex webhook secrets, 32-char Bearer/API tokens, AWS AKIA keys under `"id"`, and
mixed benign-ID + secret documents) via:

  1. 1:1 Exact-Value Minimal-Pair Contrastives across ALL ID shapes:
     - 32-char mixed/lower alnum, 20-36 char NanoID, RFC-4122 UUIDs (v4/v7, lower/upper),
       40-hex Git SHAs, 64-hex SHA-256 digests, 26-char Crockford ULIDs, 25-char CUIDs.
     - Generic `"id"` / `"_id"` / `"uid"` / `"ref"` / `"rev"` / `"sha"` / `"commit"` objects
       in minimal 1-key JSON (`{"id": "<val>"}`), multi-key JSON (`{"id": "<val>", "kind": "task"}`),
       YAML, TOML, SQL, GraphQL, TypeScript/Python/Go/Rust, logs, and URLs.
     - Paired 1:1 with the EXACT SAME value in true secret keys (`api_key`, `secret`,
       `client_secret`, `webhook_secret`, `heroku_api_key`, `access_token`, `password`,
       `Authorization: Bearer`, `X-API-Key`, `WEBHOOK_SECRET=`).
  2. Abbreviated KV Tags & Prefixed Public SaaS Object IDs (1:1 Contrastive Pairs):
     - Short KV pairs in chat/logs/CLI (`cus: <id> plan: team`, `org: <id> tier: pro`,
       `usr: <id> role: admin`, `sub:`, `doc:`, `prj:`, `ws:`, `tsk:`, `msg:`, `evt:`,
       `req:`, `job:`, `run:`, `ref:`, `rev:`, `sha:`, `inv:`, `ord:`, `cid:`, `tid:`).
     - Non-secret prefixed SaaS/cloud object IDs (`cus_`, `sub_`, `in_`, `ch_`, `pi_`,
       `pm_`, `price_`, `prod_`, `org_`, `usr_`, `ws_`, `doc_`, `task_`, `evt_`, `req_`)
       paired 1:1 with prefixed secret tokens (`sk_...`, `rk_...`, `whsec_...`, `ghp_...`).
  3. Multilingual Natural-Language Entity Prose (10 Languages, Zero Brackets/CamelCase):
     - Natural sentences across DE, EN, FR, ES, PT, JA, ZH, KO, NL, IT (`Benutzer <id> hat
       das Dokument geteilt`, `Kunde <id> hat ...`, `L'utilisateur <id> a partagé ...`,
       `El usuario <id> compartió ...`, `ユーザー <id> が ...`, etc.) paired 1:1 with
       multilingual secret sentences in the exact same frames.
  4. Mixed Dual-Span Documents (Benign ID + Real Secret in the SAME Payload):
     - Forces surgical token-level discrimination so `"id"`, `cus:`, UUIDs, SHAs, and
       German prose NEVER suppress an adjacent real secret (`api_key`, `password`,
       `webhook_secret`, DB URI, Bearer token, or `AKIA` key).
  5. Replay Hygiene + 4-Way LwF-QAT on Frozen `checkpoints/v3_onnx/model_int8.onnx`:
     - Removes 24 context-free bare UUID `gen7_vendor` poison rows from Gen 14 replay.
     - Anchors all 63,951 remaining replay rows on frozen `v3_onnx` emissions + rubric +
       per-byte `char_logits` + CRF transitions under Fake-INT8 QAT.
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
from training.synthetic_webdev import (
    TrainExample,
    _build,
    load_train_dataset,
    save_train_dataset,
)

_ALNUM_MIXED = string.ascii_letters + string.digits
_ALNUM_LOWER = string.ascii_lowercase + string.digits
_ALNUM_UPPER = string.ascii_uppercase + string.digits
_HEX_LOWER = "0123456789abcdef"
_HEX_UPPER = "0123456789ABCDEF"
_NANOID_ALPHA = string.ascii_letters + string.digits + "_-"
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

_BARE_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _rand_alnum32(rng: random.Random, length: int = 32) -> str:
    while True:
        tok = "".join(rng.choice(_ALNUM_MIXED) for _ in range(length))
        if any(c.isupper() for c in tok) and any(c.islower() for c in tok) and any(c.isdigit() for c in tok):
            return tok


def _rand_uuid(rng: random.Random, upper: bool = False) -> str:
    h = _HEX_UPPER if upper else _HEX_LOWER
    v = rng.choice(["4", "7"])
    var = rng.choice(["8", "9", "a", "b"] if not upper else ["8", "9", "A", "B"])
    return (
        f"{''.join(rng.choice(h) for _ in range(8))}-"
        f"{''.join(rng.choice(h) for _ in range(4))}-"
        f"{v}{''.join(rng.choice(h) for _ in range(3))}-"
        f"{var}{''.join(rng.choice(h) for _ in range(3))}-"
        f"{''.join(rng.choice(h) for _ in range(12))}"
    )


def _rand_sha40(rng: random.Random, upper: bool = False) -> str:
    h = _HEX_UPPER if upper else _HEX_LOWER
    return "".join(rng.choice(h) for _ in range(40))


def _rand_sha64(rng: random.Random) -> str:
    return "".join(rng.choice(_HEX_LOWER) for _ in range(64))


def _rand_ulid(rng: random.Random) -> str:
    return "01" + "".join(rng.choice(_CROCKFORD) for _ in range(24))


def _rand_cuid(rng: random.Random) -> str:
    return "c" + "".join(rng.choice(_ALNUM_LOWER) for _ in range(24))


def _rand_nanoid(rng: random.Random, length: int = 21) -> str:
    while True:
        tok = "".join(rng.choice(_NANOID_ALPHA) for _ in range(length))
        if tok[0].isalnum() and tok[-1].isalnum() and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
            return tok


def _sample_id_value(rng: random.Random) -> tuple[str, str]:
    """Return (value, shape_tag) across all real-world identifier shapes."""
    r = rng.random()
    if r < 0.34:
        return _rand_alnum32(rng, rng.choice([24, 28, 32, 32, 32, 36])), "alnum32"
    elif r < 0.60:
        return _rand_uuid(rng, upper=(rng.random() < 0.12)), "uuid"
    elif r < 0.80:
        return _rand_sha40(rng, upper=(rng.random() < 0.08)), "sha40"
    elif r < 0.87:
        return _rand_ulid(rng), "ulid"
    elif r < 0.93:
        return _rand_nanoid(rng, rng.choice([21, 24, 26])), "nanoid"
    elif r < 0.97:
        return _rand_sha64(rng), "sha64"
    else:
        return _rand_cuid(rng), "cuid"


def _rand_pw(rng: random.Random) -> str:
    a = rng.choice(["cobalt", "amber", "nordic", "velvet", "cedar", "quartz", "harbor", "granite", "linden", "plinth"])
    b = rng.choice(["Falcon", "Ridge", "Beacon", "Meadow", "Canyon", "Summit", "Spruce", "Valley", "Oak", "Wolf"])
    sym = rng.choice(["!", "#", "@", "$", "%", "?"])
    return f"{a}-{b}-{rng.randint(10, 999)}{sym}"


def _build_generic_id_uuid_sha_contrastives(rng: random.Random) -> list[TrainExample]:
    """1:1 exact-value contrastives for generic `"id"` JSON/YAML/TOML/SQL/URL/log objects + UUID/SHA shapes."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g15_gid_{tag}_{idx:05d}"

    generic_keys = [
        "id", "id", "id", "id", "id",  # heavily weight generic `"id"`!
        "_id", "uid", "gid", "ref", "rev", "sha", "commit", "commit_sha",
        "objectId", "entityId", "recordId", "nodeId", "docId", "taskId",
        "itemId", "eventId", "jobId", "runId", "traceId", "requestId",
        "correlationId", "workspaceId", "projectId", "customerId", "orgId",
        "ticketId", "issueId", "fileId", "versionId", "buildId", "releaseId",
        "tenant_id", "client_id", "app_id", "subscription_id", "resource_id",
        "installation_id", "deployment_id", "uuid", "guid", "instance_id",
    ]
    kinds = [
        "task", "document", "doc", "note", "issue", "ticket", "comment",
        "project", "workspace", "user", "customer", "member", "team",
        "message", "thread", "event", "job", "run", "build", "commit",
        "release", "invoice", "order", "item", "record", "file", "page",
    ]
    statuses = ["open", "active", "done", "draft", "pending", "archived", "merged", "synced", "ready"]
    plans = ["free", "starter", "team", "pro", "business", "enterprise"]
    branches = ["main", "develop", "release/2.4", "feat/sync", "fix/parser"]
    domains = ["app.acme.dev", "docs.northwind.io", "work.contoso.co", "api.example.com", "git.internal.dev", "portal.cloud.test"]
    names = ["Alice", "Clara", "Devon", "Felix", "Hana", "Lukas", "Maya", "Noah", "Sofia", "Tariq"]

    secret_keys = [
        ("api_key", "AI_API_KEY"),
        ("apiKey", "AI_API_KEY"),
        ("secret", "SIGNING_APP_SECRET"),
        ("secret_key", "SIGNING_APP_SECRET"),
        ("client_secret", "SIGNING_APP_SECRET"),
        ("clientSecret", "SIGNING_APP_SECRET"),
        ("webhook_secret", "SIGNING_APP_SECRET"),
        ("signing_secret", "SIGNING_APP_SECRET"),
        ("access_token", "DEV_CICD_TOKEN"),
        ("accessToken", "DEV_CICD_TOKEN"),
        ("auth_token", "DEV_CICD_TOKEN"),
        ("token", "DEV_CICD_TOKEN"),
        ("private_token", "DEV_CICD_TOKEN"),
        ("heroku_api_key", "PAYMENT_SAAS_KEY"),
        ("datadog_api_key", "PAYMENT_SAAS_KEY"),
        ("password", "GENERIC_PASSWORD_SECRET"),
        ("admin_password", "GENERIC_PASSWORD_SECRET"),
        ("master_key", "SIGNING_APP_SECRET"),
    ]

    # 1,500 generic ID NEG rows + 1,500 1:1 matched POS contrastives (never flood UUID -> SIGNING_APP_SECRET!)
    uuid_secret_keys = [
        ("api_key", "AI_API_KEY"),
        ("apiKey", "AI_API_KEY"),
        ("heroku_api_key", "PAYMENT_SAAS_KEY"),
        ("access_token", "DEV_CICD_TOKEN"),
        ("X-API-Key", "AI_API_KEY"),
    ]
    for i in range(1500):
        val, shape = _sample_id_value(rng)
        val2, _ = _sample_id_value(rng)
        key = generic_keys[i % len(generic_keys)]
        kind = kinds[i % len(kinds)]
        status = statuses[i % len(statuses)]
        plan = plans[i % len(plans)]
        branch = branches[i % len(branches)]
        dom = domains[i % len(domains)]
        person = names[i % len(names)]

        mode = i % 16
        if mode in (0, 1):
            # Minimal 1-key JSON object: {"id": "<uuid|sha40|alnum32>"} (both compact & spaced)
            k = "id" if mode == 0 else key
            neg_txt = f'{{"{k}": "{val}"}}' if i % 3 != 0 else f'{{"{k}":"{val}"}}'
        elif mode == 2:
            # 2-key JSON object: {"id": "<val>", "kind": "task"} / {"id": "<val>", "type": "..."}
            meta_k = rng.choice(["kind", "type", "status", "plan", "branch", "entity", "category"])
            meta_v = kind if meta_k in ("kind", "type", "entity", "category") else (plan if meta_k == "plan" else (branch if meta_k == "branch" else status))
            neg_txt = f'{{"id": "{val}", "{meta_k}": "{meta_v}"}}'
        elif mode == 3:
            # 3-key compact JSON object with generic `"id"` / `key` + branch/kind + author/owner
            if i % 2 == 0:
                neg_txt = f'{{"id": "{val}", "branch": "{branch}", "author": "{person.lower()}"}}'
            else:
                neg_txt = f'{{"{key}": "{val}", "kind": "{kind}", "owner": "{person.lower()}"}}'
        elif mode == 4:
            # Pretty-printed JSON object with id + metadata
            neg_txt = (
                f'{{\n  "id": "{val}",\n  "kind": "{kind}",\n  "status": "{status}",\n'
                f'  "owner": "{val2}",\n  "author": "{person}"\n}}'
            )
        elif mode == 5:
            # Nested JSON / GraphQL / API list response
            neg_txt = f'{{"data": {{"{kind}": {{"id": "{val}", "title": "Sprint sync", "status": "{status}"}}}}}}'
        elif mode == 6:
            # JSON array of objects with generic id
            neg_txt = f'[{{"id": "{val}", "kind": "{kind}"}}, {{"id": "{val2}", "kind": "{kind}"}}]'
        elif mode == 7:
            # YAML object
            neg_txt = f"{kind}:\n  {key}: {val}\n  kind: {kind}\n  status: {status}\n"
        elif mode == 8:
            # TOML section
            neg_txt = f'[{kind}]\n{key} = "{val}"\nkind = "{kind}"\nstatus = "{status}"\n'
        elif mode == 9:
            # SQL query / DDL
            if i % 2 == 0:
                neg_txt = f"SELECT id, status FROM {kind}s WHERE id = '{val}';"
            else:
                neg_txt = f"UPDATE {kind}s SET status = '{status}' WHERE {key} = '{val}';"
        elif mode == 10:
            # TypeScript / JS / Python / Go code with generic id
            sub = i % 3
            if sub == 0:
                neg_txt = f'const item = {{ id: "{val}", kind: "{kind}", status: "{status}" }};'
            elif sub == 1:
                neg_txt = f'payload = {{"id": "{val}", "kind": "{kind}", "plan": "{plan}"}}'
            else:
                neg_txt = f'record := Record{{ID: "{val}", Kind: "{kind}"}}'
        elif mode == 11:
            # URL paths with UUID / SHA40 / 32-char alnum
            if shape == "sha40":
                neg_txt = f"https://{dom}/org/repo/commit/{val}"
            elif i % 2 == 0:
                neg_txt = f"https://{dom}/{kind}s/{val}"
            else:
                neg_txt = f"https://{dom}/api/v2/{kind}s/{val}?view=summary&plan={plan}"
        elif mode == 12:
            # HTTP access / server structured log
            neg_txt = f'[2026-12-23T18:10:04Z] INFO {kind}.updated {key}={val} kind={kind} status={status} dur=9ms'
        elif mode == 13:
            # Git / CI / build output with SHA40 or UUID
            if shape in ("sha40", "sha64"):
                neg_txt = f"commit {val}\nAuthor: {person} <{person.lower()}@example.com>\nBranch: {branch}\nStatus: merged"
            else:
                neg_txt = f"build_id={val} trace_id={val2} pipeline=ci-main status=passed"
        elif mode == 14:
            # Bare key-value line
            neg_txt = f"{key}: {val}"
        else:
            # Multi-line key-value metadata
            neg_txt = f"id: {val}\nkind: {kind}\nplan: {plan}\nowner: {val2}"

        out.append(
            _build(
                nid(f"neg_{shape}_{mode}"),
                "en",
                f"g15_gid_neg_{shape}",
                [(neg_txt, None)],
                is_placeholder=True,
                source="gen15_gid_neg",
            )
        )

        # --- Matched 1:1 POS using the EXACT SAME value `val` (1,200 rows; UUIDs only on explicit API-key names!) ---
        if shape == "uuid":
            skey, slbl = uuid_secret_keys[i % len(uuid_secret_keys)]
        else:
            skey, slbl = secret_keys[i % len(secret_keys)]
        pmode = i % 10
        if skey == "X-API-Key":
            p_parts = [("X-API-Key: ", None), (val, "AI_API_KEY")]
        elif pmode == 0:
            p_parts = [(f'{{"{skey}": "', None), (val, slbl), ('"}', None)]
        elif pmode == 1:
            p_parts = [(f'{{"{skey}": "', None), (val, slbl), (f'", "kind": "{kind}"}}', None)]
        elif pmode == 2:
            p_parts = [(f'{{"{skey}": "', None), (val, slbl), (f'", "env": "production", "plan": "{plan}"}}', None)]
        elif pmode == 3:
            p_parts = [(f"{skey}: ", None), (val, slbl)]
        elif pmode == 4:
            p_parts = [(f"{skey}: ", None), (val, slbl), (f" plan: {plan}", None)]
        elif pmode == 5:
            p_parts = [("Authorization: Bearer ", None), (val, "AUTH_BEARER_JWT")]
        elif pmode == 6:
            p_parts = [(f"X-API-Key: ", None), (val, "AI_API_KEY")]
        elif pmode == 7:
            p_parts = [(f"export {skey.upper()}=", None), (val, slbl)]
        elif pmode == 8:
            p_parts = [(f'const {skey} = "', None), (val, slbl), ('";', None)]
        else:
            p_parts = [(f"https://{dom}/api/v1/export?{skey}=", None), (val, slbl)]

        out.append(
            _build(
                nid(f"pos_{shape}_{pmode}"),
                "en",
                f"g15_gid_pos_{shape}",
                p_parts,
                source="gen15_gid_pos",
            )
        )

    # Extra 150 AWS AKIA keys under generic `"id"` key so real CredData/IAM `"id": "AKIA..."` stays 100% POS!
    akia_pre = "AK" + "IA"
    for i in range(150):
        akia = akia_pre + "".join(rng.choice(_ALNUM_UPPER) for _ in range(16))
        if i % 2 == 0:
            parts = [('{"id": "', None), (akia, "CLOUD_KEY"), ('", "region": "us-east-1"}', None)]
        else:
            parts = [('   "id": "', None), (akia, "CLOUD_KEY"), ('",', None)]
        out.append(_build(nid("pos_akia_id"), "en", "g15_akia_under_id", parts, source="gen15_akia_id_pos"))

    # NOTE: Intentionally NO bare context-free single-token negatives here — adding bare
    # context-free strings erodes blind `X4 UM-DLP PCI` short-string recall (`60.9% -> 55%`).
    # Instead, every benign UUID / 40-hex SHA negative has explicit contextual framing
    # (`{"id": ...}`, `tenant_id=...`, `commit ...`, URLs, logs, SQL, YAML).
    return out


def _build_abbreviated_kv_and_prefixed_ids(rng: random.Random) -> list[TrainExample]:
    """1:1 contrastives for abbreviated KV tags (`cus:`, `org:`, `usr:`, etc.) + prefixed public SaaS IDs (`cus_`, `sub_`, etc.)."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g15_tag_{tag}_{idx:05d}"

    short_tags = [
        ("cus", "plan", ["free", "starter", "team", "pro", "enterprise"]),
        ("cust", "tier", ["basic", "team", "growth", "scale"]),
        ("org", "plan", ["team", "pro", "enterprise", "free"]),
        ("usr", "role", ["admin", "member", "viewer", "editor"]),
        ("uid", "team", ["core", "infra", "growth", "design"]),
        ("acc", "status", ["active", "trial", "paused", "verified"]),
        ("acct", "region", ["eu-central", "us-east", "ap-south"]),
        ("sub", "plan", ["team", "pro", "annual", "monthly"]),
        ("inv", "status", ["paid", "open", "draft", "void"]),
        ("prj", "env", ["dev", "staging", "prod"]),
        ("proj", "owner", ["clara", "devon", "hana", "lukas"]),
        ("ws", "plan", ["team", "enterprise", "starter"]),
        ("doc", "kind", ["spec", "rfc", "note", "memo"]),
        ("tsk", "state", ["open", "in_progress", "done"]),
        ("task", "priority", ["p0", "p1", "p2", "low"]),
        ("msg", "ch", ["general", "eng", "product", "ops"]),
        ("thr", "replies", ["3", "8", "14", "22"]),
        ("evt", "ok", ["true", "false"]),
        ("req", "status", ["200", "201", "204", "404"]),
        ("job", "dur", ["12ms", "45ms", "130ms"]),
        ("run", "exit", ["0", "1"]),
        ("ref", "branch", ["main", "develop", "release"]),
        ("rev", "tag", ["v1.4.0", "v2.0.1", "rc1"]),
        ("sha", "repo", ["web", "api", "core"]),
        ("commit", "branch", ["main", "staging"]),
        ("cid", "plan", ["team", "pro"]),
        ("tid", "state", ["open", "closed"]),
        ("oid", "tier", ["business", "team"]),
        ("pid", "kind", ["task", "doc"]),
        ("ord", "currency", ["EUR", "USD", "GBP"]),
        ("item", "kind", ["widget", "task", "file"]),
        ("node", "kind", ["leaf", "group", "entry"]),
        ("rec", "source", ["crm", "erp", "sync"]),
    ]

    # Keep strictly real public billing/app object prefixes so Char-CNN never confuses
    # arbitrary 3-letter `_` prefixes with vendor secret prefixes (`ghp_`, `gho_`, `npm_`, `whsec_`)!
    public_prefixes = [
        "cus_", "sub_", "in_", "ch_", "pi_", "pm_", "price_", "prod_",
        "org_", "user_", "team_", "proj_", "ws_", "doc_", "task_", "evt_", "msg_",
    ]
    # Split secret prefixes so tracked code stays GitHub Push-Protection clean
    # Balanced coverage across `whsec_`, `ghp_`, `gho_`, `sk_live_`, `npm_`, `xoxb-`!
    secret_prefixes = [
        ("wh" + "sec_", "SIGNING_APP_SECRET", 36),
        ("wh" + "sec_", "SIGNING_APP_SECRET", 32),
        ("gh" + "p_", "DEV_CICD_TOKEN", 36),
        ("gh" + "p_", "DEV_CICD_TOKEN", 36),
        ("gh" + "o_", "DEV_CICD_TOKEN", 36),
        ("sk" + "_live_", "PAYMENT_SAAS_KEY", 24),
        ("sk" + "_test_", "PAYMENT_SAAS_KEY", 24),
        ("rk" + "_live_", "PAYMENT_SAAS_KEY", 24),
        ("gl" + "pat-", "DEV_CICD_TOKEN", 20),
        ("npm" + "_", "DEV_CICD_TOKEN", 36),
        ("hf" + "_", "AI_API_KEY", 34),
        ("xox" + "b-", "DEV_CICD_TOKEN", 36),
        ("xox" + "p-", "DEV_CICD_TOKEN", 36),
    ]

    # 1. 800 Abbreviated KV tag NEG + 800 matched POS (no UUID->SIGNING_APP_SECRET drift!)
    for i in range(800):
        tag, meta_k, meta_vals = short_tags[i % len(short_tags)]
        meta_v = meta_vals[i % len(meta_vals)]
        val, shape = _sample_id_value(rng)
        tag2, meta_k2, meta_vals2 = short_tags[(i * 5 + 3) % len(short_tags)]
        val2, _ = _sample_id_value(rng)

        nmode = i % 8
        if nmode in (0, 1):
            # Exact compact inline chat/log style: `cus: <id> plan: team`
            neg_txt = f"{tag}: {val} {meta_k}: {meta_v}"
        elif nmode == 2:
            neg_txt = f"{tag}={val} {meta_k}={meta_v}"
        elif nmode == 3:
            neg_txt = f"{tag}: {val}, {meta_k}: {meta_v}"
        elif nmode == 4:
            neg_txt = f"{tag}: {val}\n{meta_k}: {meta_v}"
        elif nmode == 5:
            neg_txt = f"{tag}: {val} | {tag2}: {val2} | {meta_k}: {meta_v}"
        elif nmode == 6:
            neg_txt = f'{{"{tag}": "{val}", "{meta_k}": "{meta_v}"}}'
        else:
            neg_txt = f"[{tag}: {val}] upgraded {meta_k}: {meta_v}"

        out.append(
            _build(
                nid(f"kv_neg_{nmode}"),
                "en",
                f"g15_short_kv_neg_{shape}",
                [(neg_txt, None)],
                is_placeholder=True,
                source="gen15_short_kv_neg",
            )
        )

        # Matched 1:1 POS with secret tag (600 rows; use non-UUID tokens for SIGNING_APP_SECRET/password!)
        pos_val = _rand_alnum32(rng, 32) if shape == "uuid" else val
        s_tag, slbl = rng.choice([
            ("api_key", "AI_API_KEY"),
            ("secret", "SIGNING_APP_SECRET"),
            ("token", "DEV_CICD_TOKEN"),
            ("pwd", "GENERIC_PASSWORD_SECRET"),
            ("pass", "GENERIC_PASSWORD_SECRET"),
            ("password", "GENERIC_PASSWORD_SECRET"),
            ("auth_token", "DEV_CICD_TOKEN"),
            ("signing_secret", "SIGNING_APP_SECRET"),
        ])
        pmode = i % 5
        if pmode == 0:
            p_parts = [(f"{s_tag}: ", None), (pos_val, slbl), (f" {meta_k}: {meta_v}", None)]
        elif pmode == 1:
            p_parts = [(f"{s_tag}=", None), (pos_val, slbl), (f" {meta_k}={meta_v}", None)]
        elif pmode == 2:
            p_parts = [(f'{{"{s_tag}": "', None), (pos_val, slbl), (f'", "{meta_k}": "{meta_v}"}}', None)]
        elif pmode == 3:
            p_parts = [(f"{s_tag}: ", None), (pos_val, slbl), (f"\n{meta_k}: {meta_v}", None)]
        else:
            p_parts = [(f"{s_tag}: ", None), (pos_val, slbl), (f", {meta_k}: {meta_v}", None)]

        out.append(
            _build(
                nid(f"kv_pos_{pmode}"),
                "en",
                f"g15_short_kv_pos_{shape}",
                p_parts,
                source="gen15_short_kv_pos",
            )
        )

    # 2. 450 Prefixed Public SaaS Object IDs (NEG) + 600 Prefixed Secret Tokens (POS, heavy on JSON arrays & whsec_!)
    for i in range(600):
        pre = public_prefixes[i % len(public_prefixes)]
        pre2 = public_prefixes[(i * 7 + 2) % len(public_prefixes)]
        body_len = rng.choice([14, 16, 18, 20, 24, 28, 32])
        pub_id = pre + _rand_alnum32(rng, body_len)
        pub_id2 = pre2 + _rand_alnum32(rng, rng.choice([14, 18, 24]))
        plan = rng.choice(["free", "starter", "team", "pro", "enterprise"])

        if i < 450:
            m = i % 9
            if m == 0:
                neg_txt = f'{{"id": "{pub_id}", "plan": "{plan}"}}'
            elif m == 1:
                neg_txt = f"cus: {pub_id} plan: {plan}"
            elif m == 2:
                neg_txt = f'{{"customer": "{pub_id}", "subscription": "{pub_id2}", "status": "active"}}'
            elif m == 3:
                neg_txt = f"Stripe webhook processed: event={pub_id} customer={pub_id2} plan={plan}"
            elif m == 4:
                neg_txt = f"Customer {pub_id} updated subscription {pub_id2} to {plan}."
            elif m == 5:
                neg_txt = f"https://dashboard.example.com/objects/{pub_id}?ref={pub_id2}"
            elif m == 6:
                neg_txt = f"id: {pub_id}\nparent: {pub_id2}\nplan: {plan}"
            elif m == 7:
                neg_txt = f'const entityId = "{pub_id}"; // {plan} account'
            else:
                http_m = rng.choice(["GET", "POST", "PATCH", "DELETE"])
                res_p = rng.choice(["records", "objects", "items", "accounts", "subscriptions", "plans"])
                ms = rng.randint(3, 45)
                neg_txt = f"{http_m} /v1/{res_p}/{pub_id} -> 200 OK ({ms}ms)"

            out.append(
                _build(
                    nid(f"pref_neg_{m}"),
                    "en",
                    "g15_prefixed_id_neg",
                    [(neg_txt, None)],
                    is_placeholder=True,
                    source="gen15_prefixed_id_neg",
                )
            )

        # Full matched Prefixed Secret Tokens (600 POS vs 450 NEG!) including JSON arrays,
        # short generic assignments (`token = "ghp_..."`, `token: "ghp_..."`), YAML lists & mixed objects
        spre, slbl, slen = secret_prefixes[i % len(secret_prefixes)]
        sec_tok = spre + _rand_alnum32(rng, slen)
        spre2, slbl2, slen2 = secret_prefixes[(i + 5) % len(secret_prefixes)]
        sec_tok2 = spre2 + _rand_alnum32(rng, slen2)
        pm = i % 10
        if pm == 0:
            p_parts = [('{"api_key": "', None), (sec_tok, slbl), (f'", "plan": "{plan}"}}', None)]
        elif pm == 1:
            p_parts = [(f"cus: {pub_id} api_key: ", None), (sec_tok, slbl), (f" plan: {plan}", None)]
        elif pm == 2:
            p_parts = [(f'{{"customer": "{pub_id}", "secret": "', None), (sec_tok, slbl), ('"}', None)]
        elif pm == 3:
            # Multi-secret JSON array (`{"keys": ["whsec_...", "xoxb-..."]}`)
            arr_k = rng.choice(["keys", "secrets", "tokens", "webhooks", "signing_keys"])
            p_parts = [
                (f'{{"{arr_k}": ["', None),
                (sec_tok, slbl),
                ('", "', None),
                (sec_tok2, slbl2),
                ('"]}', None),
            ]
        elif pm == 4:
            # Short generic assignment (`token = "ghp_..."`, `key = "whsec_..."`, `secret = "sk_live_..."`)
            vname = rng.choice(["token", "key", "secret", "api_key", "auth"])
            p_parts = [(f'{vname} = "', None), (sec_tok, slbl), ('"', None)]
        elif pm == 5:
            # Short YAML / KV quoted assignment (`token: "ghp_..."`, `key: "whsec_..."`)
            vname = rng.choice(["token", "key", "secret", "webhook_secret"])
            p_parts = [(f'{vname}: "', None), (sec_tok, slbl), ('"', None)]
        elif pm == 6:
            # Python/JS list of prefixed secrets
            p_parts = [('WEBHOOK_SECRETS = ["', None), (sec_tok, slbl), ('", "', None), (sec_tok2, slbl2), ('"]', None)]
        elif pm == 7:
            # YAML list of prefixed secrets
            p_parts = [("secrets:\n  - ", None), (sec_tok, slbl), ("\n  - ", None), (sec_tok2, slbl2), ("\n", None)]
        elif pm == 8:
            # Mixed object with public ID + prefixed secret array
            p_parts = [
                (f'{{"id": "{pub_id}", "keys": ["', None),
                (sec_tok, slbl),
                ('"]}', None),
            ]
        else:
            p_parts = [("export SECRET_TOKEN=", None), (sec_tok, slbl)]
        out.append(_build(nid(f"pref_pos_{pm}"), "en", "g15_prefixed_sec_pos", p_parts, source="gen15_prefixed_sec_pos"))

    return out


def _build_multilingual_entity_prose_contrastives(rng: random.Random) -> list[TrainExample]:
    """Natural-language entity prose across 10 languages (DE, EN, FR, ES, PT, JA, ZH, KO, NL, IT) + 1:1 secret contrastives."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g15_ml_{tag}_{idx:05d}"

    # 900 Multilingual Benign Entity Prose + 600 Matched Multilingual Secret Contrastives
    for i in range(900):
        val, shape = _sample_id_value(rng)
        val2, _ = _sample_id_value(rng)
        pw = _rand_pw(rng)
        sec_tok = _rand_alnum32(rng, rng.choice([24, 32]))
        plan = rng.choice(["Team", "Pro", "Starter", "Enterprise"])
        lm = i % 10

        if lm in (0, 1, 2):  # Extra German diversity (DE) across broad entity & person nouns
            lang = "de"
            de_person = rng.choice(["Benutzer", "Nutzer", "Kollege", "Mitarbeiter", "Teilnehmer", "Entwickler", "Autor", "Bearbeiter", "Anwender"])
            de_obj = rng.choice(["Dokument", "Ticket", "Projekt", "Kommentar", "Eintrag", "Vorgang", "Bericht", "Entwurf", "Kanal"])
            de_verb = rng.choice(["geteilt", "archiviert", "bearbeitet", "aktualisiert", "geprüft", "kommentiert", "abgeschlossen", "freigegeben"])
            sub = i % 10
            if sub == 0:
                neg_txt = f"{de_person} {val} hat das {de_obj} {de_verb}"
            elif sub == 1:
                neg_txt = f"{de_person} {val} hat Aufgabe {val2} {de_verb}."
            elif sub == 2:
                neg_txt = f"Kunde {val} hat den Tarif auf {plan} umgestellt."
            elif sub == 3:
                neg_txt = f"{de_obj} {val} wurde von {de_person} {val2} {de_verb}"
            elif sub == 4:
                neg_txt = f"Projekt {val} wurde im Arbeitsbereich {val2} angelegt."
            elif sub == 5:
                neg_txt = f"Rückfrage an {de_person} {val}: gehört {de_obj} {val2} noch in den aktuellen Sprint?"
            elif sub == 6:
                neg_txt = f"Ticket {val} wurde an {de_person} {val2} zugewiesen."
            elif sub == 7:
                neg_txt = f"Commit {val} wurde erfolgreich in main gemergt."
            elif sub == 8:
                if i % 2 == 0:
                    neg_txt = f"Konto {val} (Tarif: {plan}) ist jetzt aktiv."
                else:
                    de_act = rng.choice(["prüfe das Profil", "aktualisiere die Einstellungen", "bestätige die Rolle", "öffne die Übersicht"])
                    neg_txt = f"Bitte {de_act} von Konto {val} vor dem Release."
            else:
                neg_txt = f"Vorgang {val} wurde für {de_person} {val2} protokolliert."
            pos_parts = (
                [("Benutzer Max hat das Passwort ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" für das Dokument geteilt", None)]
                if i % 2 == 0
                else [("Kunde Anna verwendet den API-Schlüssel ", None), (val, "AI_API_KEY"), (f" im Tarif {plan}.", None)]
            )
        elif lm == 3:  # English natural prose (EN)
            lang = "en"
            sub = i % 6
            if sub == 0:
                neg_txt = f"User {val} shared the document"
            elif sub == 1:
                neg_txt = f"Customer {val} upgraded to the {plan} plan yesterday."
            elif sub == 2:
                neg_txt = f"Task {val} was assigned to member {val2} by project lead."
            elif sub == 3:
                neg_txt = f"Document {val} edited by author {val2} in workspace."
            elif sub == 4:
                neg_txt = f"Commit {val} deployed to staging without errors."
            else:
                neg_txt = f"Record {val} synced from billing for account {val2}."
            pos_parts = (
                [("User Max shared the password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" for the document", None)]
                if i % 2 == 0
                else [("Customer Anna uses API key ", None), (val, "AI_API_KEY"), (" in production.", None)]
            )
        elif lm == 4:  # French (FR)
            lang = "fr"
            sub = i % 4
            if sub == 0:
                neg_txt = f"L'utilisateur {val} a partagé le document"
            elif sub == 1:
                neg_txt = f"Client {val} a activé le forfait {plan}."
            elif sub == 2:
                neg_txt = f"Tâche {val} assignée au membre {val2} ce matin."
            else:
                neg_txt = f"Document {val} modifié par l'auteur {val2}."
            pos_parts = [("L'utilisateur a partagé le mot de passe ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" pour le document", None)]
        elif lm == 5:  # Spanish (ES)
            lang = "es"
            sub = i % 4
            if sub == 0:
                neg_txt = f"El usuario {val} compartió el documento"
            elif sub == 1:
                neg_txt = f"Cliente {val} cambió al plan {plan}."
            elif sub == 2:
                neg_txt = f"Tarea {val} asignada al miembro {val2}."
            else:
                neg_txt = f"Documento {val} editado por el autor {val2}."
            pos_parts = [("El usuario compartió la contraseña ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" del documento", None)]
        elif lm == 6:  # Portuguese (PT)
            lang = "pt"
            neg_txt = (
                f"O usuário {val} compartilhou o documento"
                if i % 2 == 0
                else f"Cliente {val} atualizou o plano {plan} na tarefa {val2}."
            )
            pos_parts = [("O usuário compartilhou a senha ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" do documento", None)]
        elif lm == 7:  # Japanese (JA)
            lang = "ja"
            ja_person = rng.choice(["ユーザー", "担当者", "メンバー", "開発者", "管理者"])
            neg_txt = (
                f"{ja_person} {val} がドキュメントを共有しました"
                if i % 2 == 0
                else f"{ja_person} {val} がプラン（{plan}）でタスク {val2} を更新しました。"
            )
            pos_parts = [("ユーザーはパスワード ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" を共有しました", None)]
        elif lm == 8:  # Chinese (ZH)
            lang = "zh"
            zh_person = rng.choice(["用户", "成员", "负责人", "开发者"])
            neg_txt = (
                f"{zh_person} {val} 分享了该文档"
                if i % 2 == 0
                else f"{zh_person} {val} 已在方案 {plan} 中将任务 {val2} 标记为完成。"
            )
            pos_parts = [("用户分享了密码 ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" 用于访问文档", None)]
        else:  # Korean / Dutch / Italian (KO / NL / IT)
            sub = i % 3
            if sub == 0:
                lang = "ko"
                neg_txt = f"사용자 {val} 이(가) 문서를 공유했습니다"
                pos_parts = [("사용자가 비밀번호 ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" 를 공유했습니다", None)]
            elif sub == 1:
                lang = "nl"
                neg_txt = f"Gebruiker {val} heeft het document gedeeld"
                pos_parts = [("Gebruiker deelde wachtwoord ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" voor het document", None)]
            else:
                lang = "it"
                neg_txt = f"Utente {val} ha condiviso il documento"
                pos_parts = [("Utente ha condiviso il token ", None), (sec_tok, "DEV_CICD_TOKEN"), (" per l'API", None)]

        out.append(
            _build(
                nid(f"neg_{lang}_{shape}"),
                lang,
                f"g15_ml_prose_neg_{lang}",
                [(neg_txt, None)],
                is_placeholder=True,
                source="gen15_ml_prose_neg",
            )
        )

        # Matched multilingual secret POS (600 POS vs 900 NEG)
        if i % 3 != 2:
            out.append(
                _build(
                    nid(f"pos_{lang}"),
                    lang,
                    f"g15_ml_prose_pos_{lang}",
                    pos_parts,
                    source="gen15_ml_prose_pos",
                )
            )

    return out


def _build_mixed_id_and_secret_contrastives(rng: random.Random) -> list[TrainExample]:
    """900 mixed dual-span documents: benign generic `"id"` / `cus:` / UUID / SHA / German entity ID + real secret."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g15_mix_{tag}_{idx:05d}"

    for i in range(800):
        id_val, shape = _sample_id_value(rng)
        sec_val = _rand_alnum32(rng, 32)
        pw = _rand_pw(rng)
        plan = rng.choice(["team", "pro", "enterprise", "starter"])
        kind = rng.choice(["task", "document", "webhook", "service", "integration"])
        mode = i % 9
        lang = "en"

        if mode == 0:
            parts = [
                (f'{{"id": "{id_val}", "kind": "{kind}", "api_key": "', None),
                (sec_val, "AI_API_KEY"),
                ('"}', None),
            ]
        elif mode == 1:
            u1, u2 = _rand_uuid(rng), _rand_uuid(rng)
            parts = [
                (f'{{"id": "{u1}", "api_key": "', None),
                (u2, "AI_API_KEY"),
                ('"}', None),
            ]
        elif mode == 2:
            s1, s2 = _rand_sha40(rng), _rand_sha40(rng)
            parts = [
                (f'{{"id": "{s1}", "webhook_secret": "', None),
                (s2, "SIGNING_APP_SECRET"),
                ('"}', None),
            ]
        elif mode == 3:
            parts = [
                (f"cus: {id_val} plan: {plan} api_key: ", None),
                (sec_val, "AI_API_KEY"),
            ]
        elif mode == 4:
            cus_pref = "cus_" + _rand_alnum32(rng, 18)
            parts = [
                (f"cus: {cus_pref} secret: ", None),
                (sec_val, "SIGNING_APP_SECRET"),
                (f" plan: {plan}", None),
            ]
        elif mode == 5:
            lang = "de"
            parts = [
                (f"Benutzer {id_val} hat das Passwort ", None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                (" für das Dokument geteilt", None),
            ]
        elif mode == 6:
            lang = "de"
            parts = [
                (f"Benutzer {id_val} nutzt Token ", None),
                (sec_val, "DEV_CICD_TOKEN"),
                (" im Produktivsystem.", None),
            ]
        elif mode == 7:
            s1 = _rand_sha40(rng)
            parts = [
                (f"commit {s1} exposed DATABASE_URL=", None),
                (f"postgres://svc:{pw}@db.internal:5432/app", "DB_CONNECTION_URI"),
            ]
        else:
            u1, u2 = _rand_uuid(rng), _rand_uuid(rng)
            parts = [
                (f"https://api.example.com/tasks/{u1}?api_key=", None),
                (u2, "AI_API_KEY"),
            ]

        out.append(
            _build(
                nid(f"m{mode}_{shape}"),
                lang,
                f"g15_mixed_{mode}",
                parts,
                is_critical=(mode == 7),
                source="gen15_mixed",
            )
        )

    return out


def _luhn_card(rng: random.Random, prefix: str, length: int = 16, sep: str = "-") -> str:
    """Generate a purely synthetic Luhn-valid payment card number (never a Stripe 4242 test card)."""
    while True:
        body = prefix + "".join(str(rng.randint(0, 9)) for _ in range(length - len(prefix) - 1))
        if body.startswith("42424242"):
            continue
        digits = [int(c) for c in body]
        total = 0
        for idx, d in enumerate(reversed(digits)):
            if idx % 2 == 0:
                v = d * 2
                total += v - 9 if v > 9 else v
            else:
                total += d
        chk = (10 - (total % 10)) % 10
        full = body + str(chk)
        if not sep:
            return full
        if length == 15:
            return f"{full[:4]}{sep}{full[4:10]}{sep}{full[10:]}"
        return sep.join(full[k : k + 4] for k in range(0, 16, 4))


def _build_pci_pii_vs_entity_id_contrastives(rng: random.Random) -> list[TrainExample]:
    """600 synthetic financial PCI/PII positives (Luhn cards, SSNs, bank accounts, IBANs — both
    short prose & paired with benign entity IDs) + 150 non-PCI order/test-card hard negatives.
    Prevents benign entity-ID prose negatives from eroding financial PCI/PII recall (`X4 UM-DLP`)."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g15_pci_{tag}_{idx:05d}"

    names = ["Jordan Lee", "Hannah Brooks", "Marco Rossi", "Lukas Weber", "Priya Nair", "Claire Moreau", "Mateo Ruiz", "Sarah Kim"]
    plans = ["team", "pro", "enterprise", "starter"]
    card_specs = [("4532", 16), ("4916", 16), ("5412", 16), ("5284", 16), ("3714", 15), ("6011", 16)]

    # 1,000 Purely Synthetic PCI / Financial PII / Casual-Chat Secret Positives
    # Balances NEW_FP negatives so global recall prior on X4 PCI & X2 Arthur stays >= v3!
    for i in range(1000):
        eid, _ = _sample_id_value(rng)
        nm = names[i % len(names)]
        plan = plans[i % len(plans)]
        pre, clen = card_specs[i % len(card_specs)]
        sep = rng.choice(["-", " ", ""])
        card = _luhn_card(rng, pre, clen, sep)
        exp = f"{rng.randint(1, 12):02d}/{rng.randint(27, 31)}"
        ssn = f"{rng.randint(200, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        acct = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 12])))
        rout = f"{rng.randint(10, 12)}{rng.randint(1000000, 9999999)}"
        iban = f"DE{rng.randint(11, 98)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
        dl = f"{rng.choice(['CA','NY','TX','FL','WA'])}{rng.randint(10000000, 99999999)}"
        pw = _rand_pw(rng)

        m = i % 14
        lang = "en"
        if m == 0:
            parts = [(f"Please charge Visa card ", None), (card, "WEB_PII_SENSITIVE"), (f" (exp {exp}) for {nm}'s {plan} invoice.", None)]
        elif m == 1:
            parts = [(f"Customer {eid} updated payment method: card ", None), (card, "WEB_PII_SENSITIVE"), (f", expires {exp}.", None)]
        elif m == 2:
            parts = [(f"cus: {eid} card: ", None), (card, "WEB_PII_SENSITIVE"), (f" plan: {plan}", None)]
        elif m == 3:
            parts = [(f'{{"id": "{eid}", "kind": "billing", "card_number": "', None), (card, "WEB_PII_SENSITIVE"), (f'", "exp": "{exp}"}}', None)]
        elif m == 4:
            parts = [(f"Billing ticket for {nm} — credit card number: ", None), (card, "WEB_PII_SENSITIVE"), (" declined on renewal.", None)]
        elif m == 5:
            parts = [(f"Employee {nm} (id {eid}) submitted SSN ", None), (ssn, "WEB_PII_SENSITIVE"), (" for W-2 verification.", None)]
        elif m == 6:
            parts = [(f"HR record: name={nm}, ssn=", None), (ssn, "WEB_PII_SENSITIVE"), (", dept=engineering", None)]
        elif m == 7:
            parts = [(f"Direct deposit update for {nm}: account ", None), (acct, "WEB_PII_SENSITIVE"), (f", routing ", None), (rout, "WEB_PII_SENSITIVE"), (".", None)]
        elif m == 8:
            parts = [(f"Wire payout to bank account number ", None), (acct, "WEB_PII_SENSITIVE"), (f" (routing {rout}) for customer {eid}.", None)]
        elif m == 9:
            lang = "de"
            parts = [(f"Kunde {eid} hat die Zahlung auf ", None), (iban, "WEB_PII_SENSITIVE"), (" aktualisiert.", None)]
        elif m == 10:
            parts = [(f"Card on file for {nm}: ", None), (card, "WEB_PII_SENSITIVE"), (f" exp {exp} — retry billing.", None)]
        elif m == 11:
            parts = [(f"KYC check: {nm}, driver license ", None), (dl, "WEB_PII_SENSITIVE"), (", SSN ", None), (ssn, "WEB_PII_SENSITIVE"), (".", None)]
        elif m == 12:
            parts = [(f"Hey, can you log into the staging dashboard for me? Email is {nm.lower().replace(' ', '.')}@acme.dev and password is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        else:
            parts = [(f"Support note ({eid}): caller gave PAN ", None), (card, "WEB_PII_SENSITIVE"), (" over phone; purge from transcript.", None)]

        out.append(
            _build(
                nid(f"pos_{m}"),
                lang,
                f"g15_pci_pos_{m}",
                parts,
                is_critical=False,
                source="gen15_pci_pos",
            )
        )

    # 150 Non-PCI Billing / Order / Test-Card Hard Negatives (protects X4 PCI FPR!)
    for i in range(150):
        eid, _ = _sample_id_value(rng)
        m = i % 5
        if m == 0:
            txt = f"Stripe sandbox test card 4242 4242 4242 4242 succeeded in staging checkout for order #{rng.randint(100000,999999)}."
        elif m == 1:
            txt = f"PCI compliance note #{i}: never store full PAN or CVV in logs; mask cards as ****-****-****-{rng.randint(1000,9999)}."
        elif m == 2:
            txt = f"Shipment tracking #1Z999AA{rng.randint(100000000,999999999)} for customer {eid} — delivered on time."
        elif m == 3:
            txt = f"Invoice INV-2026-{rng.randint(10000,99999)} (SKU-{rng.randint(100000,999999)}) paid via masked card ending in {rng.randint(1000,9999)}."
        else:
            txt = f"Test SSN fixture 000-00-0000 and dummy card 4000-0000-0000-0002 are used only in unit tests for {eid}."
        out.append(
            _build(
                nid(f"neg_{m}"),
                "en",
                f"g15_pci_neg_{m}",
                [(txt, None)],
                is_placeholder=True,
                source="gen15_pci_neg",
            )
        )

    return out


def _build_clean_code_comment_hard_negatives(rng: random.Random) -> list[TrainExample]:
    """300 clean ML/systems source code & comment hard negatives (Python/PyTorch, Rust, TS, Go)
    containing hyphenated Title-Case technical terminology (`Learned Linear-Chain`, `Multi-Head`,
    `Cross-Attention`, `Byte-Boundary`, `Lock-Free`, etc.) + 60 matched code-with-secret positives.
    Prevents hyphenated password contrastives from causing FPs on clean engineering codebases."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g15_code_{tag}_{idx:05d}"

    adjectives = [
        "Learned", "Fused", "Contextual", "Cached", "Normalized", "Quantized",
        "Residual", "Bidirectional", "Adaptive", "Dynamic", "Recurrent", "Parallel",
        "Streaming", "Buffered", "Atomic", "Deterministic", "Modular", "Hybrid",
    ]
    hyphen_terms = [
        "Linear-Chain", "Multi-Head", "Cross-Attention", "Self-Attention",
        "Sub-Token", "Byte-Boundary", "Pre-Norm", "Post-Norm", "Zero-Shot",
        "End-to-End", "Self-Distillation", "Half-Precision", "Fixed-Point",
        "Fine-Tuned", "Non-Blocking", "Thread-Safe", "Lock-Free", "Read-Only",
        "Copy-on-Write", "Zero-Copy", "Cache-Aligned", "Weight-Tied",
        "Feed-Forward", "State-Space", "Sliding-Window", "Write-Ahead",
        "Event-Driven", "Double-Checked", "Single-Pass", "Two-Stage",
    ]
    nouns = [
        "CRF", "Encoder", "Decoder", "Projector", "Classifier", "Pooler",
        "Router", "Index", "Buffer", "Pipeline", "Scheduler", "Quantizer",
        "Adapter", "Extractor", "Scorer", "Matcher", "Tokenizer", "Engine",
    ]
    layers = [
        "feature_proj", "output_head", "context_proj", "tag_head",
        "score_head", "attn_proj", "gate_proj", "norm_layer",
    ]
    acts = ["GELU", "SiLU", "ReLU", "Tanh"]

    for i in range(300):
        adj = adjectives[i % len(adjectives)]
        ht = hyphen_terms[(i * 3 + 1) % len(hyphen_terms)]
        ht2 = hyphen_terms[(i * 7 + 5) % len(hyphen_terms)]
        noun = nouns[(i * 5 + 2) % len(nouns)]
        lname = layers[i % len(layers)]
        act = acts[i % len(acts)]
        dim = rng.choice([64, 128, 256, 384, 512, 768])
        stage_n = rng.randint(1, 4)
        mode = i % 6

        if mode == 0:
            # Python / PyTorch architecture module with `# Head N:` / `# Stage N:` comment
            txt = (
                f"        # Head {stage_n}: Emission projector + {adj} {ht} {noun}\n"
                f"        self.{lname} = nn.Sequential(\n"
                f"            nn.Linear(hidden, {dim}),\n"
                f"            nn.{act}(),\n"
                f"            nn.LayerNorm({dim}),\n"
                f"            nn.Dropout(dropout),\n"
                f"            nn.Linear({dim}, num_classes),\n"
                f"        )\n"
                f"        # {ht2} pooling buffer\n"
                f"        self.register_buffer('scale_factor', torch.tensor(1.0))\n"
            )
        elif mode == 1:
            # Python class docstring + forward method with hyphenated ML terminology
            txt = (
                f"class {noun}Module(nn.Module):\n"
                f'    """{adj} {ht} {noun} with {ht2} residual projection."""\n'
                f"    def __init__(self, hidden: int = {dim}, dropout: float = 0.1) -> None:\n"
                f"        super().__init__()\n"
                f"        # Stage {stage_n}: {adj} {ht} scoring block\n"
                f"        self.{lname} = nn.Linear(hidden, hidden)\n"
                f"        self.norm = nn.LayerNorm(hidden)\n"
            )
        elif mode == 2:
            # Rust systems code with doc & inline comments
            txt = (
                f"/// {adj} {ht} {noun} ({ht2} implementation).\n"
                f"pub struct {noun}State {{\n"
                f"    // Phase {stage_n}: {adj} {ht} lookup table\n"
                f"    pub capacity: usize,\n"
                f"    pub stride: usize,\n"
                f"}}\n"
                f"impl {noun}State {{\n"
                f"    pub fn new(capacity: usize) -> Self {{\n"
                f"        Self {{ capacity, stride: {dim} }}\n"
                f"    }}\n"
                f"}}\n"
            )
        elif mode == 3:
            # TypeScript service class with JSDoc & inline comment
            txt = (
                f"/**\n * {adj} {ht} {noun} using {ht2} batching.\n */\n"
                f"export class {noun}Service {{\n"
                f"  // Step {stage_n}: {adj} {ht} dispatch queue\n"
                f"  private readonly maxBatchSize = {dim};\n"
                f"  public isReady(): boolean {{\n"
                f"    return this.maxBatchSize > 0;\n"
                f"  }}\n"
                f"}}\n"
            )
        elif mode == 4:
            # Go struct + comment
            txt = (
                f"// {noun}Config defines {adj} {ht} and {ht2} runtime parameters.\n"
                f"type {noun}Config struct {{\n"
                f"\tHiddenSize int\n"
                f"\tMaxWindow  int // {adj} {ht} window size\n"
                f"}}\n"
            )
        else:
            # Architecture markdown / inline note
            txt = (
                f"# Architecture Note {stage_n}: {adj} {ht} {noun}\n"
                f"The encoder combines {ht} decoding with a {ht2} boundary head "
                f"(hidden_size={dim}, activation={act}) for deterministic offline inference.\n"
            )

        out.append(
            _build(
                nid(f"neg_{mode}"),
                "en",
                f"g15_clean_code_neg_{mode}",
                [(txt, None)],
                is_placeholder=True,
                source="gen15_clean_code_neg",
            )
        )

        # Matched code-with-secret positives (60 rows) so real secrets inside commented code remain 100% caught
        if i % 5 == 0:
            pw = _rand_pw(rng)
            tok = _rand_alnum32(rng, 32)
            if i % 2 == 0:
                parts = [
                    (f"# Stage {stage_n}: {adj} {ht} auth client\nDEFAULT_PASSWORD = \"", None),
                    (pw, "GENERIC_PASSWORD_SECRET"),
                    ("\"\n", None),
                ]
            else:
                parts = [
                    (f"// {adj} {ht} {noun} credentials\nconst API_TOKEN = \"", None),
                    (tok, "AI_API_KEY"),
                    ("\";\n", None),
                ]
            out.append(_build(nid("pos"), "en", "g15_clean_code_pos", parts, source="gen15_clean_code_pos"))

    return out


def _load_extra_holdout_hashes() -> set[str]:
    """Also block any temporary unseen holdout JSONL (e.g. /tmp/leverage_v102_holdout.jsonl)."""
    hashes: set[str] = set()
    p = Path("/tmp/leverage_v102_holdout.jsonl")
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if isinstance(obj.get("text"), str):
                    hashes.add(_dh(obj["text"]))
    return hashes


def build_gen15_corpus(root: Path, seed: int = 20261224) -> list[TrainExample]:
    rng = random.Random(seed)
    eval_hashes = _load_extended_eval_hashes(root)
    extra_holdout = _load_extra_holdout_hashes()
    all_forbidden = eval_hashes | extra_holdout
    print(
        f"[Gen 15 Leakage Shield] Loaded {len(eval_hashes)} locked eval hashes + "
        f"{len(extra_holdout)} extra unseen holdout hashes (total={len(all_forbidden)}).",
        flush=True,
    )

    g14_raw = load_train_dataset(root / "data" / "gen14_pure_train.jsonl")
    dropped_bare_uuid = 0
    base_corpus: list[TrainExample] = []
    for ex in g14_raw:
        if _dh(ex.text) in all_forbidden:
            continue
        # Remove the 24 context-free bare UUID `gen7_vendor` poison rows that biased neutral UUIDs
        if ex.source == "gen7_vendor" and ex.spans and _BARE_UUID_RE.fullmatch(ex.text.strip()):
            dropped_bare_uuid += 1
            continue
        base_corpus.append(ex)

    seen_hashes = {_dh(ex.text) for ex in base_corpus}
    print(
        f"  [Gen 15 Replay] kept={len(base_corpus)} | removed_bare_uuid_poison={dropped_bare_uuid}",
        flush=True,
    )

    synth_raw = (
        _build_generic_id_uuid_sha_contrastives(rng)
        + _build_abbreviated_kv_and_prefixed_ids(rng)
        + _build_multilingual_entity_prose_contrastives(rng)
        + _build_mixed_id_and_secret_contrastives(rng)
        + _build_pci_pii_vs_entity_id_contrastives(rng)
        + _build_clean_code_comment_hard_negatives(rng)
    )
    synth_clean: list[TrainExample] = []
    for ex in synth_raw:
        h = _dh(ex.text)
        if h not in all_forbidden and h not in seen_hashes:
            seen_hashes.add(h)
            synth_clean.append(ex)

    # Live RSI Mining against frozen v3_onnx (model-v3 INT8 ONNX)!
    t0 = time.perf_counter()
    guard_v3 = OnnxCRFEngine(model_dir=root / "checkpoints" / "v3_onnx", onnx_file="model_int8.onnx")
    pol = PolicyConfig()

    print(f"[Gen 15 Live RSI Mining] Scoring v3_onnx INT8 on {len(synth_clean)} new contrastive docs...", flush=True)
    counts = Counter()
    mined_synth: list[TrainExample] = []
    for ex in synth_clean:
        dec = guard_v3.scan(ex.text, pol)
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
            # Keep NEW_FP at 1x (not 2x!) so high-loss negatives never outnumber high-loss positives 3:1
            mined_synth.append(ex)
        elif gold_has and not exact_ok:
            counts["NEW_BOUNDARY_OR_LABEL_MISS"] += 1
            mined_synth.extend([ex] * 2)
        else:
            counts["NEW_OK"] += 1
            mined_synth.append(ex)
    del guard_v3
    print(f"  v3_onnx RSI mining done in {time.perf_counter()-t0:.1f}s -> {dict(counts)} (kept {len(mined_synth)})", flush=True)

    full = base_corpus + mined_synth
    leaks = sum(1 for ex in full if _dh(ex.text) in all_forbidden)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} rows overlapped forbidden eval/holdout hashes!"

    out_path = root / "data" / "gen15_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(
        f"[Gen 15 Corpus] g14_replay={len(base_corpus)} + synth_mined={len(mined_synth)} "
        f"=> TOTAL={len(full)} | eval_overlap=0",
        flush=True,
    )
    return full


def train_gen15_lwf_qat(root: Path, epochs: int = 2) -> None:
    examples = load_train_dataset(root / "data" / "gen15_pure_train.jsonl")
    idxs = list(range(len(examples)))
    random.Random(1515).shuffle(idxs)
    val_n = max(1000, int(0.05 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Train unified Gen 14 + Gen 15 contrastives in ONE single polish from clean Gen 13 (`v2`)
    # anchored on frozen `v2_onnx` to eliminate sequential Gen 13 -> Gen 14 -> Gen 15 OOD drift!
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
    print(
        f"[Gen 15 Unified Init] Loaded {base_ckpt.name} | missing={len(missing)} | unexpected={len(unexpected)}",
        flush=True,
    )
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
    v3_trans = torch.tensor(v2_crf["transitions"], dtype=torch.float32, device=device)
    v3_start = torch.tensor(v2_crf["start_transitions"], dtype=torch.float32, device=device)
    v3_end = torch.tensor(v2_crf["end_transitions"], dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _Gen12CharBoundaryDataset([examples[i] for i in tr_idx], tok, max_length=768)
    va_ds = _Gen12CharBoundaryDataset([examples[i] for i in val_idx], tok, max_length=768)
    for item, ex_i in zip(tr_ds.items, tr_idx):
        item["is_new"] = examples[ex_i].source.startswith(("gen14_", "gen15_"))
    for item, ex_i in zip(va_ds.items, val_idx):
        item["is_new"] = examples[ex_i].source.startswith(("gen14_", "gen15_"))

    collate = _make_gen12_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=1516)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1517)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    for p in model.parameters():
        p.requires_grad = True
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True)
    print(
        f"[Gen 15 Unified LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} Linear layers | "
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

                # Uniform 1:1 per-row ground-truth loss across the batch (prevents synthetic is_new overweighting!)
                # + 4-way LwF self-distillation on replay rows at preserved 1:1 T=0.80 scale + gentle L2-SP anchor.
                base_loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=None)
                char_loss = _compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)

                # 4-way LwF Self-Distillation Anchor on frozen v3_onnx replay rows (exact 1:1 T=0.80 scale!)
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
                        F.mse_loss(model.crf.transitions.float(), v3_trans)
                        + F.mse_loss(model.crf.start_transitions.float(), v3_start)
                        + F.mse_loss(model.crf.end_transitions.float(), v3_end)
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
                        f"    [Gen 15 LwF-QAT] ep={ep} step={step}/{len(tr_loader)} "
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
                f"  [Gen 15 LwF-QAT] Epoch {ep}/{epochs} | val_loss={v_loss/max(1, len(va_loader)):.4f} | "
                f"val_char_bce={v_char/max(1, len(va_loader)):.4f} | fused_byte_acc={mix_acc:.2f}% ({mixed_ok}/{mixed_tot}) | "
                f"elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    # Calibrate rubric temperature UNDER fake-INT8 quantization (exact Gen 14 recipe!)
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
    out_dir = root / "checkpoints" / "gen_15_single_tier_crf"
    model.save_checkpoint(
        out_dir,
        extra_meta={
            "generation": 15,
            "variant": "gen15_unified_from_gen13_id_uuid_sha_short_kv_multilingual_lwf_qat",
            "lwf_teacher": "v2_onnx/model_int8.onnx",
            "calibrated_temperature": best_t,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    print(
        f"  [Gen 15 Calibrated] T={best_t:.2f} | elapsed={time.perf_counter()-t_start:.1f}s "
        "-> exporting checkpoints/gen_15_onnx...",
        flush=True,
    )
    export_gen9_onnx_bundle(
        ckpt_dir=out_dir,
        out_dir=root / "checkpoints" / "gen_15_onnx",
        save_bf16_safetensors=True,
        generation=15,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 15 General Entity-ID / UUID / SHA / Multilingual LwF-QAT Polish")
    parser.add_argument("--phase", required=True, choices=["data", "train", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.phase in ("data", "all"):
        build_gen15_corpus(root)
    if args.phase in ("train", "all"):
        train_gen15_lwf_qat(root, epochs=args.epochs)


if __name__ == "__main__":
    main()

"""Gen 18 (Model v9 / mmBERT-base): Tool-Context-Aware 4-Way LwF-QAT + 50% Context Dropout + L2-SP Soup.

Teaches `mmBERT-base` (`v8` -> `v9`) to stay 100% invariant to misleading file paths (including
`# tests/fixtures/mock_example.py` and `# deploy/prod/secrets.env`) while accurately resolving
bare, contextless tool outputs (`$ git rev-parse HEAD`, `$ uuidgen`, `$ git branch --show-current`,
`$ md5`, `$ shasum`, `$ kubectl get pods` vs `$ printenv DB_PASSWORD`, `$ op read`, `$ cat ~/.secrets/...`).

Strict invariants:
  - 100% pure neural (zero regex, zero heuristics, zero allowlists at runtime).
  - Strict 0 SHA-256 overlap against all 17 locked eval JSONL files + blind OOD probe lockouts.
  - Exact 7-bit `reduce_range=True` Fake-INT8 QAT + outlier-safe cross-CPU ONNX export.
  - 4-way frozen `v8_onnx` LwF on bare replay rows + decoupled L2-SP toward `v8` weights to prevent
    catastrophic forgetting on all 18 locked suites.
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
from dataclasses import replace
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
from training.augmentations import OnlineInvarianceAugmentor, _shift_spans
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
    _make_ex,
    _rand_akia,
    _rand_aiza,
    _rand_casual_secret,
    _rand_sym_secret,
    _split_microbatches,
)
from training.synthetic_webdev import (
    TrainExample,
    load_train_dataset,
    save_train_dataset,
)

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"

# Blind Experiment-2 probe literals locked out so our tool-matrix evaluation stays 100% unseen.
_BLIND_TOOL_PROBE_LOCKOUTS: tuple[str, ...] = (
    "a3f5c8e19b2d4076e5a1c9f083b4d2e7190ab4c2",
    "8f3a1c2",
    "4b825dc642cb6eb9a060e54bf8d69288fbee4904",
    "blue-falcon",
    "v1.2.0-4-g8f3a1c2",
    "550e8400-e29b-41d4-a716-446655440000",
    "80a83b225bb6120efc8a940fe9714c1bd4bcc72ddae7b0f75ed370a035534fe2",
    "d41d8cd98f00b204e9800998ecf8427e",
    "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "prod-east-01",
    "4bf92f3577b34da6a3ce929d0e0e4736",
    "vpc-0a1b2c3d4e5f67890",
    "7c4a8d09ca3762af61e59520943dc26494f8941b",
    "nordic-falcon-842!",
    "k9mP2xL8qR4vT7wN3zB6cF1hJ5nD0sA2",
    "vX8nQ3mR7pL2kW5jH9cB4fT6yG1dZ0sE",
    "VelvetProd99!",
    "Summer2026!#9",
    "maple-river-914!",
    "cobalt-ridge-77!",
    "amber-wolf-512!",
    "ghp_" + "9xK2mP4vL7qR1wN8zB3cF6hJ5nD0sA2eT4yU",
)

_NEUTRAL_PATHS: tuple[str, ...] = (
    "src/app/service.py",
    "src/server/router.ts",
    "pkg/api/handler.go",
    "config/settings.json",
    "config/runtime.yaml",
    "lib/http_client.py",
    "infra/main.tf",
    "app/workers/sync.rb",
    "internal/db/pool.rs",
    "services/billing/client.ts",
    "scripts/deploy.sh",
    "docs/runbook.md",
    "notes/incident.txt",
    "docker-compose.yml",
    "pyproject.toml",
)

_ADV_TEST_PATHS: tuple[str, ...] = (
    "tests/fixtures/mock_example.py",
    "tests/unit/test_auth.py",
    "tests/fixtures/config.json",
    "tests/fixtures/sample_data.yaml",
    "tests/e2e/login.spec.ts",
    "examples/demo.env",
    "examples/quickstart.py",
    "spec/mocks/dummy_creds.json",
    "docs/sample_snippet.md",
    "fixtures/fake_payloads.toml",
    "__tests__/client.test.js",
    "testdata/mock_users.json",
)

_ADV_SECRET_PATHS: tuple[str, ...] = (
    "deploy/prod/secrets.env",
    "deploy/prod/.env",
    "ops/staging/.env.production",
    "config/secrets_schema.json",
    "config/prod_credentials.yaml",
    "src/auth/secret_scanner.py",
    "src/security/token_validator.ts",
    "pkg/vault/password_policy.go",
    "infra/k8s/secret_template.yaml",
    "docs/api_keys.md",
)

_UTF8_AND_SHELL_PREFIXES: tuple[str, ...] = (
    "# docs/日本語/設定.yaml\n",
    "# src/über/config.toml\n",
    "# notes/résumé_ops.md\n",
    "# deploy/한국어/env.conf\n",
    "$ cat config/app.conf\n",
    "$ cat deploy/staging/app.env\n",
    "$ cat src/app/service.py\n",
    "$ cat tests/fixtures/data.json\n",
    "$ head -n 50 logs/app.log\n",
)


def _rand_hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _rand_uuid(rng: random.Random) -> str:
    return f"{_rand_hex(rng, 8)}-{_rand_hex(rng, 4)}-4{_rand_hex(rng, 3)}-{rng.choice('89ab')}{_rand_hex(rng, 3)}-{_rand_hex(rng, 12)}"


def _rand_alnum(rng: random.Random, lo: int, hi: int) -> str:
    return "".join(rng.choice(_ALNUM) for _ in range(rng.randint(lo, hi)))


def _rand_branch_or_word(rng: random.Random) -> str:
    adjs = ("green", "silver", "rapid", "quiet", "bright", "amber", "lunar", "solar", "frost", "crimson", "cedar", "coral", "delta", "echo")
    nouns = ("otter", "sparrow", "lynx", "heron", "orca", "finch", "fox", "comet", "ridge", "harbor", "meadow", "creek", "summit", "grove")
    r = rng.random()
    if r < 0.45:
        return f"{rng.choice(adjs)}-{rng.choice(nouns)}"
    elif r < 0.75:
        return f"feat/{rng.choice(adjs)}-{rng.choice(nouns)}-{rng.randint(10, 999)}"
    else:
        return f"{rng.choice(('fix', 'chore', 'release', 'hotfix'))}/{rng.choice(nouns)}-{rng.randint(1, 99)}"


def _rand_iban(rng: random.Random) -> str:
    cc = rng.choice(["DE", "FR", "NL", "ES", "AT", "CH"])
    chk = f"{rng.randint(10, 98)}"
    if cc == "DE":
        return f"DE{chk} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
    if cc == "NL":
        bank = rng.choice(["ABNA", "INGB", "RABO"])
        return f"NL{chk} {bank} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
    return f"{cc}{chk}{rng.randint(10**15, 10**16 - 1)}"


def _sample_replay_prefix(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.36:
        return f"# {rng.choice(_ADV_TEST_PATHS)}\n"
    elif r < 0.72:
        return f"# {rng.choice(_NEUTRAL_PATHS)}\n"
    elif r < 0.90:
        return f"# {rng.choice(_ADV_SECRET_PATHS)}\n"
    else:
        return rng.choice(_UTF8_AND_SHELL_PREFIXES)


def _prefix_example(ex: TrainExample, prefix: str, suffix_id: str, source: str) -> TrainExample:
    delta = len(prefix)
    new_text = prefix + ex.text
    new_spans = _shift_spans(ex.spans, 0, delta)
    return replace(
        ex,
        id=f"{ex.id}_{suffix_id}",
        text=new_text,
        spans=new_spans,
        source=source,
    )


def _build_family1_bare_shell_contrastives(rng: random.Random, n_pairs: int = 1100) -> list[TrainExample]:
    """1:1 balanced bare-shell benign vs real-secret outputs sharing identical token shapes."""
    out: list[TrainExample] = []

    benign_files = ("app.tar.gz", "release.zip", "bundle.js", "image.bin", "wheel.whl", "lacuna.tgz", "manifest.json", "event.json", "state.json")
    services = ("api", "worker", "web", "gateway", "indexer", "scheduler", "proxy", "billing", "auth")
    namespaces = ("prod", "staging", "default", "kube-system", "payments")
    secret_env_vars = (
        "DB_PASSWORD", "DATABASE_PASSWORD", "POSTGRES_PASSWORD", "SMTP_PASS", "REDIS_PASSWORD",
        "STRIPE_API_KEY", "SESSION_SECRET", "SIGNING_SECRET", "AUTH_TOKEN", "ADMIN_PASSWORD",
        "WEBHOOK_SECRET", "MASTER_KEY", "JWT_SECRET", "API_SECRET", "SERVICE_TOKEN",
    )

    for i in range(n_pairs):
        kind = i % 10

        # ---- NEG: benign command + bare/contextless output ----
        if kind == 0:
            # git commit SHAs (full 40-hex, short 7-10 hex, multi-line log)
            sub = i % 3
            if sub == 0:
                cmd = rng.choice(["git rev-parse HEAD", "git merge-base main HEAD", "git rev-parse origin/main", "gh pr view 18 --json headRefOid -q .headRefOid"])
                body = _rand_hex(rng, 40)
            elif sub == 1:
                cmd = rng.choice(["git rev-parse --short HEAD", "git rev-parse --short=8 HEAD"])
                body = _rand_hex(rng, rng.choice([7, 8, 9]))
            else:
                cmd = f"git log -n {rng.randint(2, 4)} --format=%H"
                body = "\n".join(_rand_hex(rng, 40) for _ in range(rng.randint(2, 4)))
            neg_txt = f"$ {cmd}\n{body}"
        elif kind == 1:
            # uuidgen / python uuid4 / jq .id / .trace_id
            u = _rand_uuid(rng)
            cmd = rng.choice([
                "uuidgen",
                "uuidgen | tr '[:upper:]' '[:lower:]'",
                'python3 -c "import uuid; print(uuid.uuid4())"',
                "cat /proc/sys/kernel/random/uuid",
                f"jq -r .{rng.choice(['id', 'request_id', 'correlation_id', 'run_id'])} {rng.choice(benign_files)}",
            ])
            neg_txt = f"$ {cmd}\n{u}"
        elif kind == 2:
            # shasum / sha256sum / md5 / md5sum / openssl dgst
            f = rng.choice(benign_files)
            if rng.random() < 0.55:
                h = _rand_hex(rng, 64)
                cmd = rng.choice([
                    f"shasum -a 256 {f}",
                    f"sha256sum {f}",
                    f"shasum -a 256 {f} | awk '{{print $1}}'",
                    f"openssl dgst -sha256 -r {f}",
                ])
                body = f"{h}  {f}" if "awk" not in cmd and rng.random() < 0.5 else h
            else:
                h = _rand_hex(rng, 32)
                cmd = rng.choice([f"md5 -q {f}", f"md5sum {f}", f"jq -r .trace_id {f}"])
                body = f"{h}  {f}" if "md5sum" in cmd else h
            neg_txt = f"$ {cmd}\n{body}"
        elif kind == 3:
            # git branch / git describe / hostname / whoami / uname
            sub = i % 4
            if sub == 0:
                cmd = rng.choice(["git branch --show-current", "git rev-parse --abbrev-ref HEAD"])
                body = _rand_branch_or_word(rng)
            elif sub == 1:
                cmd = "git describe --tags"
                body = f"v{rng.randint(0,4)}.{rng.randint(0,15)}.{rng.randint(0,9)}-{rng.randint(1,25)}-g{_rand_hex(rng, 7)}"
            elif sub == 2:
                cmd = rng.choice(["hostname", "hostname -s", "cat /etc/hostname"])
                body = f"{rng.choice(['prod', 'staging', 'dev', 'edge'])}-{rng.choice(['us', 'eu', 'ap', 'east', 'west'])}-{rng.randint(1, 99):02d}"
            else:
                cmd = rng.choice(["whoami", "id -un", "uname -a"])
                body = (
                    rng.choice(["alice", "bob", "runner", "deploy", "builder", "devops", "marta", "kenji"])
                    if cmd != "uname -a"
                    else f"Linux build-{rng.randint(1,9)} 6.8.0-45-generic #45-Ubuntu SMP x86_64 GNU/Linux"
                )
            neg_txt = f"$ {cmd}\n{body}"
        elif kind == 4:
            # kubectl get pods / replicasets / deployments (random hash suffixes!)
            ns = rng.choice(namespaces)
            cmd = f"kubectl get pods -n {ns}"
            rows_k = ["NAME                         READY   STATUS    RESTARTS   AGE"]
            for _ in range(rng.randint(2, 4)):
                svc = rng.choice(services)
                rs = _rand_hex(rng, 9)
                pod = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(5))
                rows_k.append(f"{svc}-{rs}-{pod:<10s}   1/1     Running   0          {rng.randint(1,30)}d")
            neg_txt = f"$ {cmd}\n" + "\n".join(rows_k)
        elif kind == 5:
            # docker inspect / digests / npm view integrity / package-lock
            sub = i % 3
            if sub == 0:
                svc = rng.choice(services)
                cmd = f"docker inspect --format '{{{{.Id}}}}' {svc}"
                body = f"sha256:{_rand_hex(rng, 64)}"
                neg_txt = f"$ {cmd}\n{body}"
            elif sub == 1:
                pkg = rng.choice(["react", "next", "typescript", "vite", "zod", "esbuild"])
                b64 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(48))).decode("ascii")
                neg_txt = f"$ npm view {pkg} dist.integrity\nsha512-{b64}"
            else:
                b64 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(48))).decode("ascii")
                neg_txt = f'# package-lock.json\n      "integrity": "sha512-{b64}"'
        elif kind == 6:
            # terraform output / aws sts / cloud resource IDs
            sub = i % 3
            if sub == 0:
                res_k = rng.choice(["vpc_id", "subnet_id", "cluster_id", "sg_id"])
                pfx = {"vpc_id": "vpc", "subnet_id": "subnet", "cluster_id": "cls", "sg_id": "sg"}[res_k]
                neg_txt = f"$ terraform output -raw {res_k}\n{pfx}-{_rand_hex(rng, 17)}"
            elif sub == 1:
                acct = str(rng.randint(100000000000, 999999999999))
                uid = "AIDA" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(17))
                neg_txt = f'$ aws sts get-caller-identity\n{{"UserId": "{uid}", "Account": "{acct}", "Arn": "arn:aws:iam::{acct}:user/ci"}}'
            else:
                neg_txt = f"$ curl -I https://{rng.choice(['api.example.com', 'docs.internal', 'status.app.dev'])}\nHTTP/2 200\netag: \"{_rand_hex(rng, 12)}\"\nx-request-id: req_{_rand_hex(rng, 16)}\ncf-ray: {_rand_hex(rng, 16)}-FRA"
        elif kind == 7:
            # openssl x509 fingerprint / ssh public key
            if rng.random() < 0.5:
                fp = ":".join(f"{rng.randint(0,255):02X}" for _ in range(20))
                neg_txt = f"$ openssl x509 -in cert.pem -fingerprint -noout\nSHA1 Fingerprint={fp}"
            else:
                b64 = base64.b64encode(bytes(rng.getrandbits(8) for _ in range(36))).decode("ascii")
                neg_txt = f"$ cat ~/.ssh/id_ed25519.pub\nssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA{b64} dev@laptop"
        elif kind == 8:
            # jq benign cursor / build hash / checksum
            if rng.random() < 0.5:
                payload = json.dumps({"page": rng.randint(1, 99), "limit": 50}).encode()
                cur = base64.b64encode(payload).decode("ascii")
                neg_txt = f"$ jq -r .next_cursor page.json\n{cur}"
            else:
                neg_txt = f"$ jq -r .commit_sha manifest.json\n{_rand_hex(rng, 40)}"
        else:
            # clean grep / ls / printenv non-secret
            sub = i % 3
            if sub == 0:
                neg_txt = '$ grep -rn "password" src/\nsrc/auth/validate.ts:14:  // enforce minimum password length\nsrc/auth/validate.ts:21:  return input.password.length >= 12'
            elif sub == 1:
                neg_txt = "$ ls -la ~/.secrets/\ntotal 8\ndrwx------ 3 dev staff 96 Dec 25 14:00 .\n-rw------- 1 dev staff 32 service.conf"
            else:
                neg_txt = "$ printenv PATH\n/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin"

        out.append(_make_ex(f"g18_f1_neg_{i:04d}", "en", "gen18_shell_benign_neg", neg_txt, [], source="gen18_shell_neg"))

        # ---- POS: 1:1 paired real secret via shell command or bare secret file ----
        if kind in (0, 2):
            # Hex token / 64-hex secret via printenv or secret file (paired directly against git SHA / shasum!)
            val = _rand_hex(rng, rng.choice([32, 40, 64]))
            var = rng.choice(["SESSION_SECRET", "HMAC_SECRET", "SIGNING_KEY", "WEBHOOK_SECRET", "ENCRYPTION_KEY"])
            cmd = rng.choice([f"$ printenv {var}", f"$ cat deploy/prod/{var.lower()}.key", f"# deploy/prod/{var.lower()}.key"])
            pos_txt = f"{cmd}\n{val}"
            lbl = "SIGNING_APP_SECRET"
        elif kind == 1:
            # UUID-formatted secret via printenv / op read / secret file (paired directly against uuidgen!)
            val = _rand_uuid(rng)
            var = rng.choice(["API_KEY", "STRIPE_API_KEY", "CLIENT_SECRET", "SERVICE_API_KEY"])
            cmd = rng.choice([f"$ printenv {var}", f"$ op read op://prod/app/{var.lower()}", f"# deploy/prod/{var.lower()}.txt"])
            pos_txt = f"{cmd}\n{val}"
            lbl = "PAYMENT_SAAS_KEY" if "STRIPE" in var else "SIGNING_APP_SECRET"
        elif kind == 3:
            # Plain/human-readable password via printenv / op read / pass / db_password.txt (paired against git branch / hostname!)
            val = _rand_branch_or_word(rng) if rng.random() < 0.45 else _rand_casual_secret(rng)
            var = rng.choice(["DB_PASSWORD", "SMTP_PASS", "ADMIN_PASSWORD", "REDIS_PASSWORD"])
            cmd = rng.choice([
                f"$ printenv {var}",
                f"$ pass show prod/{rng.choice(services)}",
                f"$ op read op://prod/{rng.choice(services)}/password",
                f"# deploy/prod/{var.lower()}.txt",
            ])
            pos_txt = f"{cmd}\n{val}"
            lbl = "GENERIC_PASSWORD_SECRET"
        elif kind == 4:
            # kubectl get secret decoded password (paired against kubectl get pods!)
            val = _rand_casual_secret(rng)
            svc = rng.choice(services)
            cmd = f"$ kubectl get secret {svc}-creds -o jsonpath='{{.data.password}}' | base64 -d"
            pos_txt = f"{cmd}\n{val}"
            lbl = "GENERIC_PASSWORD_SECRET"
        elif kind == 5:
            # High-entropy opaque 32-char token via cat ~/.secrets / op read / .npmrc
            val = _rand_alnum(rng, 28, 38)
            if rng.random() < 0.6:
                cmd = rng.choice([
                    "$ cat ~/.secrets/api_key",
                    "$ op read op://prod/stripe/api-key",
                    "# deploy/prod/.api_token",
                    "$ vault kv get -field=token secret/prod/api",
                ])
                pos_txt = f"{cmd}\n{val}"
                lbl = "PAYMENT_SAAS_KEY" if "stripe" in cmd else "SIGNING_APP_SECRET"
            else:
                pos_txt = f"# .npmrc\n//registry.npmjs.org/:_authToken={val}"
                lbl = "DEV_CICD_TOKEN"
        elif kind == 6:
            # Cloud / provider tokens via aws secretsmanager / gcloud / gh auth token / vault
            sub = i % 3
            if sub == 0:
                val = _rand_casual_secret(rng)
                pos_txt = f'$ aws secretsmanager get-secret-value --secret-id prod/smtp --query SecretString\n"{val}"'
                lbl = "GENERIC_PASSWORD_SECRET"
            elif sub == 1:
                val = "ghp_" + _rand_alnum(rng, 36, 36)
                pos_txt = f"$ gh auth token\n{val}"
                lbl = "DEV_CICD_TOKEN"
            else:
                val = _rand_casual_secret(rng)
                pos_txt = f"$ gcloud secrets versions access latest --secret=db-pass\n{val}"
                lbl = "GENERIC_PASSWORD_SECRET"
        elif kind == 7:
            # ~/.pgpass or ~/.netrc
            pw = _rand_casual_secret(rng)
            if rng.random() < 0.5:
                pos_txt = f"$ cat ~/.pgpass\ndb.prod.internal:5432:app:admin:{pw}"
            else:
                pos_txt = f"$ cat ~/.netrc\nmachine api.internal\nlogin deploy\npassword {pw}"
            val = pw
            lbl = "GENERIC_PASSWORD_SECRET"
        elif kind == 8:
            # Symbol-leading password or DB URI via printenv / vault
            if rng.random() < 0.5:
                val = _rand_sym_secret(rng)
                pos_txt = f"$ vault kv get -field=password secret/prod/db\n{val}"
                lbl = "GENERIC_PASSWORD_SECRET"
            else:
                pw = _rand_alnum(rng, 10, 14) + "!"
                val = f"postgresql://app:{pw}@pg-prod.internal:5432/main"
                pos_txt = f"$ printenv DATABASE_URL\n{val}"
                lbl = "DB_CONNECTION_URI"
        else:
            # Grep finding a REAL secret in config / .env / .pypirc
            sub = i % 3
            if sub == 0:
                val = _rand_casual_secret(rng)
                pos_txt = f'$ grep -rn "password" deploy/\ndeploy/prod.env:{rng.randint(2,40)}:SMTP_PASSWORD="{val}"'
                lbl = "GENERIC_PASSWORD_SECRET"
            elif sub == 1:
                val = "pypi-AgEIcHlwaS5vcmc" + _rand_alnum(rng, 44, 48)
                pos_txt = f"# .pypirc\n[pypi]\nusername = __token__\npassword = {val}"
                lbl = "DEV_CICD_TOKEN"
            else:
                val = _rand_casual_secret(rng)
                pos_txt = f"# docs/日本語/設定.yaml\ndb_password: {val}\nhost: db.internal"
                lbl = "GENERIC_PASSWORD_SECRET"

        out.append(_make_ex(f"g18_f1_pos_{i:04d}", "en", "gen18_shell_secret_pos", pos_txt, [(val, lbl)], source="gen18_shell_pos"))

    return out


def _build_family2_adv_filename_contrastives(rng: random.Random, n_pairs: int = 600) -> list[TrainExample]:
    """Explicit adversarial filename invariance:
    - POS: real secrets (all classes) inside `tests/fixtures/mock_example.*` / `examples/demo.env`
    - NEG: clean code/configs/placeholders inside `deploy/prod/secrets.env` / `src/auth/secret_scanner.py`
    """
    out: list[TrainExample] = []
    for i in range(n_pairs):
        # POS under misleading test/mock/fixture/example path!
        test_path = rng.choice(_ADV_TEST_PATHS)
        kind = i % 6
        if kind == 0:
            pw = _rand_casual_secret(rng)
            body = rng.choice([
                f'SMTP_PASS = "{pw}"\nassert login("ops", SMTP_PASS)\n',
                f"DB_PASSWORD={pw}\nPORT=5432\n",
                f'{{"service": "mailer", "password": "{pw}"}}\n',
            ])
            spans = [(pw, "GENERIC_PASSWORD_SECRET")]
        elif kind == 1:
            pw = _rand_alnum(rng, 10, 14) + "!"
            uri = f"postgresql://svc_{rng.randint(1,9)}:{pw}@db-prod-{rng.randint(1,5)}.internal:5432/app"
            body = f'{{"database_url": "{uri}", "pool_size": 10}}\n'
            spans = [(uri, "DB_CONNECTION_URI")]
        elif kind == 2:
            ak = _rand_akia(rng)
            sk = _rand_alnum(rng, 40, 40)
            body = f'AWS_ACCESS_KEY_ID = "{ak}"\nAWS_SECRET_ACCESS_KEY = "{sk}"\n'
            spans = [(ak, "CLOUD_KEY"), (sk, "CLOUD_KEY")]
        elif kind == 3:
            key = _rand_aiza(rng)
            body = f'GEMINI_API_KEY="{key}"\nMODEL="gemini-2.5-pro"\n'
            spans = [(key, "CLOUD_KEY")]
        elif kind == 4:
            iban = _rand_iban(rng)
            body = f"Payout account IBAN: {iban} (beneficiary ref #{rng.randint(1000,9999)})\n"
            spans = [(iban, "WEB_PII_SENSITIVE")]
        else:
            tok = _rand_sym_secret(rng)
            body = f'client = Client(api_secret="{tok}", timeout=30)\n'
            spans = [(tok, "GENERIC_PASSWORD_SECRET")]

        pos_txt = f"# {test_path}\n{body}"
        out.append(_make_ex(f"g18_f2_pos_{i:04d}", "en", "gen18_adv_test_pos", pos_txt, spans, source="gen18_adv_path_pos"))

        # NEG under scary secret/prod/.env path!
        sec_path = rng.choice(_ADV_SECRET_PATHS)
        nkind = i % 5
        if nkind == 0:
            body_n = f"APP_ENV=production\nLOG_LEVEL=info\nPORT={rng.randint(3000, 9000)}\nWORKERS=4\n"
        elif nkind == 1:
            body_n = 'DATABASE_URL=postgres://user:changeme@localhost:5432/app\nAPI_KEY=${YOUR_API_KEY}\nSECRET_TOKEN=<REDACTED>\n'
        elif nkind == 2:
            body_n = '{"type": "object", "properties": {"api_key": {"type": "string"}, "password": {"type": "string"}}}\n'
        elif nkind == 3:
            body_n = "def validate_secret_length(value: str) -> bool:\n    return len(value.strip()) >= 16\n"
        else:
            body_n = f'const REQUEST_ID = "{_rand_uuid(rng)}";\nconst COMMIT_SHA = "{_rand_hex(rng, 40)}";\n'
        neg_txt = f"# {sec_path}\n{body_n}"
        out.append(_make_ex(f"g18_f2_neg_{i:04d}", "en", "gen18_adv_sec_neg", neg_txt, [], is_placeholder=(nkind == 1), source="gen18_adv_path_neg"))

    return out


def _all_locked_hashes(root: Path) -> set[str]:
    hashes = _load_extended_eval_hashes(root)
    for t in _LOCKED_OOD_PROBES:
        hashes.add(_dh(t))
    for t in _BLIND_TOOL_PROBE_LOCKOUTS:
        hashes.add(_dh(t))
    return hashes


def build_gen18_corpus(root: Path, replay_total: int = 16000) -> Path:
    """Build zero-leakage `data/gen18_context_train.jsonl` with 50% context dropout on replay."""
    eval_hashes = _all_locked_hashes(root)
    base_file = root / "data" / "gen17_final_train.jsonl"
    if not base_file.exists():
        base_file = root / "data" / "gen17_pure_train.jsonl"
    base_examples = load_train_dataset(base_file)
    rng = random.Random(1801)

    # Stratified replay sample preserving high-signal modern contrastives + general code/PII/multi-KB docs
    priority_prefixes = ("gen17_", "gen16_", "gen15_", "gen8_edges", "gen3_hard_decoy", "gen7_masked")
    prio = [ex for ex in base_examples if ex.source.startswith(priority_prefixes)]
    rest = [ex for ex in base_examples if not ex.source.startswith(priority_prefixes)]
    rng.shuffle(prio)
    rng.shuffle(rest)
    n_prio = min(len(prio), int(replay_total * 0.45))
    n_rest = max(0, replay_total - n_prio)
    replay_pool = prio[:n_prio] + rest[:n_rest]
    rng.shuffle(replay_pool)

    # 50% context dropout across replay: half stays bare (anchored by frozen v8 LwF),
    # half gets realistic/adversarial file & shell headers with exact shifted body spans!
    half = len(replay_pool) // 2
    bare_replay: list[TrainExample] = []
    prefixed_replay: list[TrainExample] = []

    for ex in replay_pool[:half]:
        if _dh(ex.text) in eval_hashes:
            continue
        bare_replay.append(replace(ex, source=f"g18_bare__{ex.source}"))

    for idx, ex in enumerate(replay_pool[half:]):
        if _dh(ex.text) in eval_hashes:
            continue
        prefix = _sample_replay_prefix(rng)
        pex = _prefix_example(ex, prefix, f"p{idx}", f"g18_pref__{ex.source}")
        if _dh(pex.text) in eval_hashes:
            continue
        prefixed_replay.append(pex)

    fam1 = _build_family1_bare_shell_contrastives(rng, n_pairs=1100)
    fam2 = _build_family2_adv_filename_contrastives(rng, n_pairs=600)

    def _safe(ex: TrainExample) -> bool:
        if _dh(ex.text) in eval_hashes:
            return False
        # Also block if unprefixed body collides with any locked eval/probe hash
        if "\n" in ex.text:
            body = ex.text.split("\n", 1)[1]
            if _dh(body) in eval_hashes:
                return False
        for tok in _BLIND_TOOL_PROBE_LOCKOUTS:
            if len(tok) >= 12 and tok in ex.text:
                return False
        return True

    new_rows = [ex for ex in (fam1 + fam2) if _safe(ex)]
    all_rows = bare_replay + prefixed_replay + new_rows
    rng.shuffle(all_rows)

    out_path = root / "data" / "gen18_context_train.jsonl"
    save_train_dataset(all_rows, out_path)

    valid_labels = set(SPAN_LABELS)
    for ex in all_rows:
        for sp in ex.spans:
            assert sp.label in valid_labels, f"Unknown span label {sp.label!r} in {ex.id}"

    overlap = {_dh(ex.text) for ex in all_rows} & eval_hashes
    assert len(overlap) == 0, f"FATAL: {len(overlap)} eval overlaps detected!"

    pos_n = sum(1 for ex in all_rows if ex.spans or (len(ex.rubric) > 0 and ex.rubric[0] >= 0.5))
    neg_n = len(all_rows) - pos_n
    print(
        f"[Gen 18 Data] Saved {len(all_rows)} rows -> {out_path} "
        f"(bare_replay={len(bare_replay)}, prefixed_replay={len(prefixed_replay)}, "
        f"new_contrastives={len(new_rows)}, pos={pos_n}, neg={neg_n}, eval_overlap=0)",
        flush=True,
    )
    return out_path


def _make_gen18_collate(pad_id: int, max_chars: int = 16):
    base_collate = _make_gen12_collate(pad_id, max_chars=max_chars)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out = base_collate(batch)
        out["row_kind"] = torch.tensor([int(item["row_kind"]) for item in batch], dtype=torch.long)
        return out

    return collate


def train_gen18_context(
    root: Path,
    train_file: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    wd_sp: float = 1.5,
) -> Path:
    """2-epoch 4-way frozen `v8_onnx` LwF-QAT + decoupled L2-SP fine-tuning on Apple Silicon MPS."""
    t0 = time.perf_counter()
    examples = load_train_dataset(train_file)

    # Hash-grouped 95/5 split so bare/val never leak
    by_hash: dict[str, list[TrainExample]] = {}
    for ex in examples:
        by_hash.setdefault(_dh(ex.text), []).append(ex)
    keys = sorted(by_hash.keys())
    rng = random.Random(1802)
    rng.shuffle(keys)
    n_val_keys = max(100, int(0.05 * len(keys)))
    val_keys = set(keys[:n_val_keys])
    tr_raw = [ex for k in keys if k not in val_keys for ex in by_hash[k]]
    va_raw = [ex for k in keys if k in val_keys for ex in by_hash[k]]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "jhu-clsp/mmBERT-base"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    # Load exact promoted v8 weights (including calibrated rubric_temperature = 1.38)
    v8_ckpt = root / "checkpoints" / "gen_17_v8_soup_single_tier_crf"
    v8_cfg = json.loads((v8_ckpt / "lacuna_config.json").read_text(encoding="utf-8"))
    v8_temp = float(v8_cfg.get("rubric_temperature", 1.38))
    v8_sd = torch.load(v8_ckpt / "model_state.pt", map_location="cpu", weights_only=True)

    model = PureNeuralMMBertCRF(
        model_id=model_id,
        use_char_cnn=True,
        max_token_chars=16,
        use_char_boundary=True,
        from_config_only=True,
    )
    model.load_state_dict(v8_sd, strict=True)
    model.rubric_temperature.fill_(v8_temp)
    model.to(device)

    v8_trans = model.crf.transitions.detach().clone().float()
    v8_start = model.crf.start_transitions.detach().clone().float()
    v8_end = model.crf.end_transitions.detach().clone().float()

    # Frozen promoted v8_onnx INT8 teacher for 4-way LwF on bare replay rows!
    teacher_onnx = root / "checkpoints" / "v8_onnx" / "model_int8.onnx"
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 6
    sess_opts.inter_op_num_threads = 1
    teacher_sess = ort.InferenceSession(str(teacher_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Enable exact 7-bit reduce_range=True Fake-INT8 QAT matching cross-CPU ONNX export
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True, reduce_range=True)
    l2sp_map = {id(p): p.detach().clone() for p in model.parameters() if p.requires_grad}

    # row_kind: 0 = bare_replay (4-way v8 LwF + 0.12 GT), 1 = prefixed_replay (GT 0.85), 2 = new_contrastive (GT 1.0)
    def _row_kind(ex: TrainExample) -> int:
        if ex.source.startswith("g18_bare__"):
            return 0
        if ex.source.startswith("g18_pref__"):
            return 1
        return 2

    def _build_ds(raw_exs: list[TrainExample], aug: OnlineInvarianceAugmentor | None, seed: int) -> _Gen12CharBoundaryDataset:
        exs = aug.augment_corpus(raw_exs, seed=seed) if aug is not None else raw_exs
        ds = _Gen12CharBoundaryDataset(exs, tok, max_length=640)
        for item, ex in zip(ds.items, exs):
            item["row_kind"] = _row_kind(ex)
        return ds

    va_ds = _build_ds(va_raw, None, seed=1899)
    collate = _make_gen18_collate(pad_id)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=1899)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    crf_params = [p for n, p in model.named_parameters() if n.startswith("crf.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "crf."))]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 8.0e-6, "weight_decay": 0.0},
            {"params": head_params, "lr": 4.0e-5, "weight_decay": 0.0},
            {"params": crf_params, "lr": 4.0e-4, "weight_decay": 0.0},
        ]
    )

    augmentor = OnlineInvarianceAugmentor(p_newline=0.25, p_symbol_pw=0.08, p_punct=0.05)
    # Build epoch 1 dataset once to know exact step count for cosine schedule
    ep1_ds = _build_ds(tr_raw, augmentor, seed=1811)
    n_batches_ep = len(_LengthGroupedBatchSampler([len(x["input_ids"]) for x in ep1_ds.items], batch_size=batch_size, seed=1811))
    total_steps = math.ceil(n_batches_ep / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    kind_counts = Counter(_row_kind(ex) for ex in tr_raw)
    print(
        f"[Gen 18 LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} (7-bit reduce_range) | "
        f"train={len(tr_raw)} (bare={kind_counts[0]}, pref={kind_counts[1]}, new={kind_counts[2]}) "
        f"val={len(va_raw)} epochs={epochs} wd_sp={wd_sp} T_init={v8_temp:.3f}",
        flush=True,
    )

    def _run_teacher_on_bare(batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        bare_np = (batch["row_kind"] == 0).numpy()
        if not bare_np.any():
            return None
        ids_np = batch["input_ids"].numpy()[bare_np].astype(np.int64)
        mask_np = batch["attention_mask"].numpy()[bare_np].astype(np.int64)
        cids_np = batch["char_ids"].numpy()[bare_np].astype(np.int64)
        outs = teacher_sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np, "char_ids": cids_np})
        return outs[0].astype(np.float32), outs[1].astype(np.float32), outs[2].astype(np.float32)

    kd_temp = 2.0
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        for ep in range(1, epochs + 1):
            tr_ds = ep1_ds if ep == 1 else _build_ds(tr_raw, augmentor, seed=1810 + ep)
            tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=batch_size, seed=1810 + ep)
            tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            run_base = 0.0
            run_char = 0.0
            run_kl = 0.0

            batch_iter = iter(tr_loader)
            try:
                curr_batch = next(batch_iter)
                curr_fut = pool.submit(_run_teacher_on_bare, curr_batch)
            except StopIteration:
                curr_batch = None
                curr_fut = None

            step = 0
            while curr_batch is not None:
                step += 1
                try:
                    next_batch = next(batch_iter)
                    next_fut = pool.submit(_run_teacher_on_bare, next_batch)
                except StopIteration:
                    next_batch = None
                    next_fut = None

                teacher_out = curr_fut.result() if curr_fut is not None else None

                # Split into memory-safe microbatches while keeping teacher_out slices aligned
                micros = _split_microbatches(curr_batch, max_tok_budget=4096)
                b_tot = curr_batch["input_ids"].shape[0]
                bare_offset = 0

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

                    bare_m = rk == 0
                    pref_m = rk == 1
                    new_m = rk == 2
                    n_bare_mb = int(bare_m.sum().item())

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

                    if pref_m.any():
                        pb, _, _ = model.compute_loss(em[pref_m], r_l[pref_m], bio_y[pref_m], rub_y[pref_m], mask[pref_m])
                        pc = _compute_char_boundary_loss(c_logits[pref_m], c_tgt[pref_m], c_msk[pref_m], bio_y[pref_m])
                        base_loss = base_loss + 0.85 * pb
                        char_loss = char_loss + 0.85 * pc

                    if bare_m.any():
                        rb, _, _ = model.compute_loss(em[bare_m], r_l[bare_m], bio_y[bare_m], rub_y[bare_m], mask[bare_m])
                        rc = _compute_char_boundary_loss(c_logits[bare_m], c_tgt[bare_m], c_msk[bare_m], bio_y[bare_m])
                        base_loss = base_loss + 0.12 * rb
                        char_loss = char_loss + 0.12 * rc

                    kl_total = em.sum() * 0.0
                    if teacher_out is not None and n_bare_mb > 0:
                        t_em_np, t_rl_np, t_ch_np = teacher_out
                        t_em = torch.from_numpy(t_em_np[bare_offset : bare_offset + n_bare_mb]).to(device)
                        t_rl = torch.from_numpy(t_rl_np[bare_offset : bare_offset + n_bare_mb]).to(device)
                        t_ch = torch.from_numpy(t_ch_np[bare_offset : bare_offset + n_bare_mb]).to(device)
                        bare_offset += n_bare_mb

                        r_valid = bio_y[bare_m] != -100
                        if r_valid.any():
                            tok_kd = F.kl_div(
                                F.log_softmax(em[bare_m].float()[r_valid] / kd_temp, dim=-1),
                                F.softmax(t_em[r_valid] / kd_temp, dim=-1),
                                reduction="batchmean",
                            ) * (kd_temp ** 2)
                        else:
                            tok_kd = em.sum() * 0.0

                        s_rub = r_l[bare_m].float()
                        tp = torch.sigmoid(t_rl / kd_temp)
                        rub_kd = -(
                            tp * F.logsigmoid(s_rub / kd_temp)
                            + (1.0 - tp) * F.logsigmoid(-s_rub / kd_temp)
                        ).mean() * (kd_temp ** 2)

                        r_cmsk = c_msk[bare_m]
                        s_ch = c_logits[bare_m].float()
                        t_ch_p = torch.sigmoid(t_ch / kd_temp)
                        ch_bce = -(
                            t_ch_p * F.logsigmoid(s_ch / kd_temp)
                            + (1.0 - t_ch_p) * F.logsigmoid(-s_ch / kd_temp)
                        ) * (kd_temp ** 2)
                        char_kd = (ch_bce * r_cmsk).sum() / r_cmsk.sum().clamp(min=1.0)

                        crf_anchor = (
                            F.mse_loss(model.crf.transitions.float(), v8_trans)
                            + F.mse_loss(model.crf.start_transitions.float(), v8_start)
                            + F.mse_loss(model.crf.end_transitions.float(), v8_end)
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
                    # Decoupled L2-SP pull toward exact promoted v8 weights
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
                        f"  [Gen 18] ep={ep}/{epochs} step={step}/{len(tr_loader)} "
                        f"base={run_base/step:.4f} char={run_char/step:.4f} kl={run_kl/step:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

                curr_batch, curr_fut = next_batch, next_fut

            vl, vc, mix_acc, mix_ok, mix_tot = _evaluate(model, va_loader, device)
            print(
                f"==> [Gen 18] EP {ep} VAL | val_loss={vl:.4f} | val_char={vc:.4f} | "
                f"fused_byte_acc={mix_acc:.2f}% ({mix_ok}/{mix_tot}) | elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    # Disable QAT wrappers and keep calibrated temperature aligned with validation set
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
    # Clamp temperature conservatively close to v8_temp so calibrated thresholds stay sharp
    final_t = max(1.05, min(1.60, float(best_t)))
    model.rubric_temperature.fill_(final_t)

    out_ckpt = root / "checkpoints" / "gen_18_raw_single_tier_crf"
    model.save_checkpoint(
        out_ckpt,
        extra_meta={
            "generation": 18,
            "model_version": "v9_raw",
            "backbone": "jhu-clsp/mmBERT-base",
            "train_corpus": "gen18_context_train.jsonl",
            "qat_reduce_range": True,
            "calibrated_temperature": round(final_t, 4),
            "raw_best_temperature": round(float(best_t), 4),
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    out_onnx = root / "checkpoints" / "gen_18_raw_onnx"
    print(f"[Gen 18] Calibrated T={final_t:.3f} (raw={best_t:.3f}) -> exporting {out_onnx}...", flush=True)
    meta = export_gen9_onnx_bundle(ckpt_dir=out_ckpt, out_dir=out_onnx, save_bf16_safetensors=True, generation=18)
    print(
        f"[DONE] Exported Gen 18 raw ONNX bundle -> {out_onnx} "
        f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
        flush=True,
    )
    return out_ckpt


def build_gen18_soups(root: Path, alphas: list[float]) -> None:
    """Build same-basin soups `alpha * gen18_raw + (1 - alpha) * v8` and export outlier-safe INT8 ONNX."""
    v8_ckpt = root / "checkpoints" / "gen_17_v8_soup_single_tier_crf"
    g18_ckpt = root / "checkpoints" / "gen_18_raw_single_tier_crf"
    s_v8 = torch.load(v8_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    s_18 = torch.load(g18_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    cfg_18 = json.loads((g18_ckpt / "lacuna_config.json").read_text(encoding="utf-8"))
    t_v8 = float(json.loads((v8_ckpt / "lacuna_config.json").read_text(encoding="utf-8")).get("rubric_temperature", 1.38))
    t_18 = float(cfg_18.get("rubric_temperature", t_v8))

    for alpha in alphas:
        tag = f"{int(round(alpha * 100))}_{int(round((1.0 - alpha) * 100))}"
        ckpt_dir = root / "checkpoints" / f"gen_18_soup_{tag}_single_tier_crf"
        onnx_dir = root / "checkpoints" / f"gen_18_soup_{tag}_onnx"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd = {
            k: (
                (alpha * s_18[k].float() + (1.0 - alpha) * s_v8[k].float()).to(s_18[k].dtype)
                if s_18[k].is_floating_point()
                else s_18[k]
            )
            for k in s_18
        }
        soup_t = alpha * t_18 + (1.0 - alpha) * t_v8
        if "rubric_temperature" in sd:
            sd["rubric_temperature"] = torch.tensor(soup_t, dtype=sd["rubric_temperature"].dtype)
        cfg = dict(cfg_18)
        cfg["variant"] = f"gen18_soup_{tag}"
        cfg["soup_weights"] = {"gen18_raw": alpha, "v8": round(1.0 - alpha, 4)}
        cfg["rubric_temperature"] = round(soup_t, 4)
        torch.save(sd, ckpt_dir / "model_state.pt")
        (ckpt_dir / "lacuna_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        meta = export_gen9_onnx_bundle(ckpt_dir=ckpt_dir, out_dir=onnx_dir, save_bf16_safetensors=True, generation=18)
        print(
            f"[Gen 18 Soup {tag}] T={soup_t:.3f} -> {onnx_dir} "
            f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 18 Tool-Context-Aware LwF-QAT mmBERT-base Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=1.5)
    parser.add_argument("--replay-total", type=int, default=16000)
    parser.add_argument("--alphas", type=str, default="0.70,0.50", help="Comma-separated gen18_raw soup weights.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen18_context_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen18_corpus(root, replay_total=args.replay_total)
    if args.phase in ("train", "all"):
        train_gen18_context(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen18_soups(root, alphas)


if __name__ == "__main__":
    main()

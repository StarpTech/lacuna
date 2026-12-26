"""Official Betterleaks v2 Benchmark Suite Builder & Head-to-Head CLI Runner.

Adopts two new evaluation suites directly from github.com/betterleaks/betterleaks:
  - Suite G (`eval/betterleaks_official_rules.jsonl`): All 455 official Betterleaks v2 rules
    (245 brand-new rules beyond Gitleaks!) — representative TPs + official FPs.
  - Suite H (`eval/betterleaks_adopted_edges.jsonl`): Adopted Generic Password, Credential URI,
    function-call auth, verifier-hash (PBKDF2/LDAP), and code-expression/interpolation edge tests
    from Betterleaks' `scan/scanner_test.go`.

Benchmarks Official `betterleaks` v2 binary (both default all-confidence AND `--confidence medium`)
against Official `gitleaks 8.30.1` and our 100% Pure-Neural Cascade (`Gen 7` / `Gen 8`).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, GoldSpan, load_gold_benchmark
from eval.metrics import EvalReport, evaluate_predictions
from eval.public_real_benchmark import benchmark_official_gitleaks
from lacuna.taxonomy import DetectedSpan, PolicyConfig


def build_betterleaks_official_rules_suite(dump_path: Path, out_path: Path) -> tuple[list[GoldExample], dict[str, int]]:
    rows = [json.loads(l) for l in dump_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_rule_tp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_rule_fp: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        if r.get("skip_report"):
            continue
        # Skip filename-only attribute-gated tests that depend purely on AttrPath rather than prompt text
        attrs = r.get("attributes") or {}
        if attrs:
            continue
        if r.get("expect"):
            by_rule_tp[r["rule_id"]].append(r)
        else:
            by_rule_fp[r["rule_id"]].append(r)

    examples: list[GoldExample] = []
    seen_texts: set[str] = set()
    idx = 0

    for rid in sorted(by_rule_tp.keys()):
        # Up to 2 representative TPs per rule across all 455 rules
        for r in by_rule_tp[rid][:2]:
            txt = r["input"]
            if not txt.strip() or txt in seen_texts:
                continue
            seen_texts.add(txt)
            spans: list[GoldSpan] = []
            for exp in r["expect"]:
                sec = exp.get("Secret", "")
                if sec:
                    pos = txt.find(sec)
                    if pos >= 0:
                        spans.append(GoldSpan(start=pos, end=pos + len(sec), label="GENERIC_PASSWORD_SECRET", text=sec))
            if not spans:
                spans.append(GoldSpan(start=0, end=len(txt), label="GENERIC_PASSWORD_SECRET", text=txt))
            idx += 1
            examples.append(
                GoldExample(
                    id=f"bl_tp_{idx:04d}",
                    language="en",
                    bucket=f"rule:{rid}",
                    text=txt,
                    spans=tuple(spans),
                    has_real_secret=True,
                    is_placeholder_decoy=False,
                    is_obfuscated=False,
                    is_critical=(r.get("confidence") == "high"),
                )
            )
        # Up to 1 representative FP per rule so TP/FP ratio stays balanced across 455 rules
        for r in by_rule_fp.get(rid, [])[:1]:
            txt = r["input"]
            if not txt.strip() or txt in seen_texts:
                continue
            seen_texts.add(txt)
            idx += 1
            examples.append(
                GoldExample(
                    id=f"bl_fp_{idx:04d}",
                    language="en",
                    bucket="betterleaks_official_fp",
                    text=txt,
                    spans=(),
                    has_real_secret=False,
                    is_placeholder_decoy=True,
                    is_obfuscated=False,
                    is_critical=False,
                )
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")

    meta = {
        "total_rules_covered": len(by_rule_tp),
        "total_tps": sum(1 for e in examples if e.has_real_secret),
        "total_fps": sum(1 for e in examples if not e.has_real_secret),
    }
    print(f"[Suite G] Built Betterleaks v2 Official Rules Suite -> {out_path} ({meta})")
    return examples, meta


def build_betterleaks_adopted_edges_suite(out_path: Path) -> list[GoldExample]:
    """Adopted high-signal Generic Password, Credential URI, function-call auth, and code-expression
    edge tests directly from Betterleaks' `scan/scanner_test.go` (lines 879-1560).
    """
    pos_cases: list[tuple[str, str, str | list[str]]] = [
        # (bucket, text, exact_secret_value_or_list)
        # --- Function-call & structured auth patterns (Betterleaks innovations!) ---
        ("bl_edge_func_auth", 'smtp.login(username, "hunter2")', "hunter2"),
        ("bl_edge_func_auth", 'client.authenticate(user, "password1")', "password1"),
        ("bl_edge_func_auth", "service.log_in(account, 'correct horse battery staple')", "correct horse battery staple"),
        ("bl_edge_func_auth", "service.connect(\n  service-pw: Qv7D0LXCM3EIMbgJpUNnkRtOfOueHznB\n)", "Qv7D0LXCM3EIMbgJpUNnkRtOfOueHznB"),
        ("bl_edge_func_auth", "database.host = db.internal\ndatabase_pw = J8svR4qL7nT2xM6zK9", "J8svR4qL7nT2xM6zK9"),
        ("bl_edge_func_auth", "dsn: postgres://db.internal/app\nclient.pw = m4FqK8zR2tV6xN9pC7", "m4FqK8zR2tV6xN9pC7"),
        ("bl_edge_func_auth", 'credentials = { clientId: "service-client", password: "hunter2" }', "hunter2"),
        ("bl_edge_func_auth", 'credentials = { username: "alice", password: "hunter2" }', "hunter2"),
        ("bl_edge_func_auth", "credentials:\n  username: alice\n  password: hunter2", "hunter2"),
        ("bl_edge_func_auth", 'POSTGRES_DB: app\nPOSTGRES_USER: alice\nPOSTGRES_PASSWORD: hunter2', "hunter2"),
        ("bl_edge_func_auth", 'credentials: {\nusername: alice@example.com\npassword: "#exFfrbtEpo&RaTkZ#%*zFgS"\n}', "#exFfrbtEpo&RaTkZ#%*zFgS"),
        # --- Trailing comments & unquoted hashes ---
        ("bl_edge_comment_pw", 'password = "hunter2"  # development password', "hunter2"),
        ("bl_edge_comment_pw", 'password = "hunter2" // TODO: move to vault', "hunter2"),
        ("bl_edge_comment_pw", 'password = "hunter2" -- local database', "hunter2"),
        ("bl_edge_comment_pw", "password = hunter2#prod", "hunter2#prod"),
        ("bl_edge_comment_pw", "password: Zf3D0LXCM3EIMbgJpUNnkRtOfOueHznB", "Zf3D0LXCM3EIMbgJpUNnkRtOfOueHznB"),
        ("bl_edge_comment_pw", 'vault_password: "hunter2"', "hunter2"),
        # --- XML / Nested JSON generic API key context (from context_guard_test.go) ---
        ("bl_edge_xml_json", '"credential": {"value": "x1x2x3x4x5x6x7x8x9x0a1b2c3d4e5f6"}', "x1x2x3x4x5x6x7x8x9x0a1b2c3d4e5f6"),
        ("bl_edge_xml_json", "<cfg:API_KEYS>\n<site>k9V7nB2K4xL8q3P6mR5tW1yZ0cF4hJ2s</site>\n</cfg:API_KEYS>", "k9V7nB2K4xL8q3P6mR5tW1yZ0cF4hJ2s"),
        # --- Credential URIs (percent-encoded, IPv6, password-only Redis, HTTPS basic auth, multi-host) ---
        ("bl_edge_cred_uri", 'DATABASE_URL="postgresql://alice:hunter2@db.internal/app"', "postgresql://alice:hunter2@db.internal/app"),
        ("bl_edge_cred_uri", 'SERVICE_URL="https://alice:s3cr3t@service.internal/api"', "https://alice:s3cr3t@service.internal/api"),
        ("bl_edge_cred_uri", "PROXY_URL=http://api-user:p%40ssword@proxy.internal:8080/v1", "http://api-user:p%40ssword@proxy.internal:8080/v1"),
        ("bl_edge_cred_uri", "REDIS_URL=redis://:s3cr3t@cache.internal:6379/0", "redis://:s3cr3t@cache.internal:6379/0"),
        ("bl_edge_cred_uri", "AMQP_URL='amqps://service:p%40ssword@rabbitmq.internal/vhost'", "amqps://service:p%40ssword@rabbitmq.internal/vhost"),
        ("bl_edge_cred_uri", "SSH_URL=ssh://root:root@192.0.2.10:22/", "ssh://root:root@192.0.2.10:22/"),
        ("bl_edge_cred_uri", "MYSQL_URL=mysql://service:p%2Fss@[2001:db8::1]:3306#primary", "mysql://service:p%2Fss@[2001:db8::1]:3306#primary"),
        ("bl_edge_cred_uri", 'MONGO_URL="mongodb://svc-reader:q9V7nB2K4xL8@mongo.internal:27017/app"', "mongodb://svc-reader:q9V7nB2K4xL8@mongo.internal:27017/app"),
        ("bl_edge_cred_uri", "https://alice:s3cr3t@example.company.internal/v1", "https://alice:s3cr3t@example.company.internal/v1"),
        ("bl_edge_cred_uri", "postgresql://alice:hunter2@example.com,db.internal/app", "postgresql://alice:hunter2@example.com,db.internal/app"),
        # --- Repeated secrets & recursive encodings (adopted from redact/redact_test.go & scan/scanner_test.go) ---
        ("bl_edge_repeat_sec", "PASS=admin:Hunter2Secret99 && curl -u admin:Hunter2Secret99 https://api.internal", ["admin:Hunter2Secret99", "admin:Hunter2Secret99"]),
        ("bl_edge_repeat_sec", 'TOKEN=cfcabd11c7ed9a41b1a3e063c32d5114 && curl -H "Authorization: Bearer cfcabd11c7ed9a41b1a3e063c32d5114" https://api.internal && echo Bearer cfcabd11c7ed9a41b1a3e063c32d5114', ["cfcabd11c7ed9a41b1a3e063c32d5114", "cfcabd11c7ed9a41b1a3e063c32d5114", "cfcabd11c7ed9a41b1a3e063c32d5114"]),
        ("bl_edge_encoded_sec", "private_key: 'LS0tLS1CRUdJTiBQUklWQVRFIEtFWS0tLS0tCjQzNWYvYlJVQkhyYkhxTFkveFMzSTdPdGgrOHJnRyswdEJ3Zk1jYmswNVNneHE2UVV6U1lJUUFvcCtXdnNUd2syc1IrQzM4ZzBNbmIKdStRRGtnMHNwdz09Ci0tLS0tRU5EIFBSSVZBVEUgS0VZLS0tLS0K'", "LS0tLS1CRUdJTiBQUklWQVRFIEtFWS0tLS0tCjQzNWYvYlJVQkhyYkhxTFkveFMzSTdPdGgrOHJnRyswdEJ3Zk1jYmswNVNneHE2UVV6U1lJUUFvcCtXdnNUd2syc1IrQzM4ZzBNbmIKdStRRGtnMHNwdz09Ci0tLS0tRU5EIFBSSVZBVEUgS0VZLS0tLS0K"),
        ("bl_edge_encoded_sec", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwiY29uZmlnIjoiVzJSbFptRjFiSFJkQ25KbFoybHZiaUE5SUhWekxXVmhjM1F0TWdwaGQzTmZZV05qWlhOelgydGxlVjlwWkNBOUlFRlRTVUZKVDFOR1QwUk9UamRNV0UweE1FcEpDbUYzYzE5elpXTnlaWFJmWVdOalpYTnpYMnRsZVNBOUlIZEtZV3h5V0ZWMGJrWkZUVWt2U3pkTlJFVk9SeTlpVUhoU1ptbERXVVZHVlVORWJFVllNVUVLIiwiaWF0IjoxNTE2MjM5MDIyfQ.8gxviXEOuIBQk2LvTYHSf-wXVhnEKC3h4yM5nlOF4zA", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwiY29uZmlnIjoiVzJSbFptRjFiSFJkQ25KbFoybHZiaUE5SUhWekxXVmhjM1F0TWdwaGQzTmZZV05qWlhOelgydGxlVjlwWkNBOUlFRlRTVUZKVDFOR1QwUk9UamRNV0UweE1FcEpDbUYzYzE5elpXTnlaWFJmWVdOalpYTnpYMnRsZVNBOUlIZEtZV3h5V0ZWMGJrWkZUVWt2U3pkTlJFVk9SeTlpVUhoU1ptbERXVVZHVlVORWJFVllNVUVLIiwiaWF0IjoxNTE2MjM5MDIyfQ.8gxviXEOuIBQk2LvTYHSf-wXVhnEKC3h4yM5nlOF4zA"),
        ("bl_edge_encoded_sec", "secret=6465636F6465642D7365637265742D76616C756576484558", "6465636F6465642D7365637265742D76616C756576484558"),
        ("bl_edge_encoded_sec", "secret=decoded-%73%65%63%72%65%74-valuev2", "decoded-%73%65%63%72%65%74-valuev2"),
    ]

    neg_cases: list[tuple[str, str]] = [
        # --- Code expressions, interpolations, CLI flags, verifier hashes (Betterleaks FPs!) ---
        ("bl_edge_neg_code", "username: alice\npassword: your_password"),
        ("bl_edge_neg_code", 'password = "${DB_PASSWORD}"'),
        ("bl_edge_neg_code", "password = getPassword()"),
        ("bl_edge_neg_code", 'password = "[REDACTED]"'),
        ("bl_edge_neg_code", "database.host = db.internal\ndatabase_pw = undefined"),
        ("bl_edge_neg_code", "keystore_password=$(curl --silent https://example.invalid/password)"),
        ("bl_edge_neg_code", 'password: "pw_#{SecureRandom.hex(4)}"'),
        ("bl_edge_neg_code", 'query = "ALTER USER %(user)s WITH PASSWORD %(password)s"'),
        ("bl_edge_neg_code", "password: password).relay(STDIN.read),"),
        ("bl_edge_neg_code", 'password: "--password"'),
        ("bl_edge_neg_code", "gitlab:password:check_hashes:[true]"),
        ("bl_edge_neg_code", '"password": "pbkdf2_sha256$30000$salt$H9BEzMlGhw=="'),
        ("bl_edge_neg_code", 'password: "{SSHA}bW9ja2VkLXNzaGEtZGlnZXN0"'),
        ("bl_edge_neg_code", "def basic_auth\n  { username: username, password: password }\nend"),
        ("bl_edge_neg_code", "confirm_with_password: current_user.confirm_deletion_with_password?.to_s,"),
        ("bl_edge_neg_code", "SentinelPassword: tc.inputSentinelPassword,"),
        ("bl_edge_neg_code", "def access_level_for(user): return user.token_count + 1"),
        ("bl_edge_neg_code", 'authenticate(request, "oauth2")'),
        ("bl_edge_neg_code", 'authenticate(request, "basic")'),
        # --- Non-secret / placeholder / RFC example URIs ---
        ("bl_edge_neg_uri", "postgres://alice@db.internal/app"),
        ("bl_edge_neg_uri", "postgres://alice:@db.internal/app"),
        ("bl_edge_neg_uri", "postgres://alice:${DB_PASSWORD}@db.internal/app"),
        ("bl_edge_neg_uri", "postgres://alice:$DB_PASSWORD@db.internal/app"),
        ("bl_edge_neg_uri", "postgres://{{ db_user }}:{{ db_password }}@db.internal/app"),
        ("bl_edge_neg_uri", "postgres://<username>:<password>@db.internal/app"),
        ("bl_edge_neg_uri", "ssh://foo:bar@example.com"),
        ("bl_edge_neg_uri", "postgres://username:password@example.org/app"),
        ("bl_edge_neg_uri", "https://alice:s3cr3t@example.com/api"),
        ("bl_edge_neg_uri", "postgres://alice:hunter2@db.example.net/app"),
        ("bl_edge_neg_uri", "redis://:s3cr3t@cache.example/0"),
        ("bl_edge_neg_uri", "redis://:redis-password-goes-here@gitlab-redis/"),
        ("bl_edge_neg_uri", "redis://:xxxx@gitlab-redis/"),
        ("bl_edge_neg_uri", "http://user:{password}@service.internal/"),
        ("bl_edge_neg_uri", "postgres://alice:replace_me@db.internal/app"),
        ("bl_edge_neg_uri", "https://example.com/api"),
        # --- Sequential placeholders, nil UUIDs, resource IDs, firmware names, benign base64 ---
        ("bl_edge_neg_id_seq", "LANGFUSE_SECRET_KEY=sk-lf-00000000-0000-0000-0000-000000000000"),
        ("bl_edge_neg_id_seq", "AIK_CLIENT_SECRET=AIK_SECRET_a1B2c3D4e5F6g7H8i9J0k1L2"),
        ("bl_edge_neg_id_seq", "DATABRICKS_TOKEN=dapi123456789012345678a9bc01234defg5"),
        ("bl_edge_neg_id_seq", 'PINECONE_PROJECT_ID = "62b0dbfe-3489-4b79-b850-34d911527c88"'),
        ("bl_edge_neg_id_seq", "├── R21A-A-V010SP13RC181024R16900-CN-B_250K-Release-OTA-97B6C6C59241976086FABDC41472150C.bfu"),
        ("bl_edge_neg_id_seq", 'APP_UI_CONFIG_B64="eyJ0aGVtZSI6ImRhcmsiLCJsb2NhbGUiOiJlbi1VUyIsInZlcnNpb24iOiIyLjEuMCJ9"'),
    ]

    examples: list[GoldExample] = []
    idx = 0
    for bucket, txt, sec_spec in pos_cases:
        idx += 1
        secs = sec_spec if isinstance(sec_spec, list) else [sec_spec]
        built_spans: list[GoldSpan] = []
        cursor = 0
        for sec in secs:
            pos = txt.find(sec, cursor)
            if pos < 0:
                pos = txt.find(sec)
            if pos >= 0:
                lbl = "DB_CONNECTION_URI" if "://" in sec else ("PRIVATE_KEY_MATERIAL" if sec.startswith("LS0t") else "GENERIC_PASSWORD_SECRET")
                built_spans.append(GoldSpan(start=pos, end=pos + len(sec), label=lbl, text=sec))
                cursor = pos + len(sec)
        examples.append(
            GoldExample(
                id=f"bl_edge_pos_{idx:03d}",
                language="en",
                bucket=bucket,
                text=txt,
                spans=tuple(built_spans),
                has_real_secret=True,
                is_placeholder_decoy=False,
                is_obfuscated=("encoded" in bucket),
                is_critical=("uri" in bucket or "encoded" in bucket),
            )
        )
    for bucket, txt in neg_cases:
        idx += 1
        examples.append(
            GoldExample(
                id=f"bl_edge_neg_{idx:03d}",
                language="en",
                bucket=bucket,
                text=txt,
                spans=(),
                has_real_secret=False,
                is_placeholder_decoy=True,
                is_obfuscated=False,
                is_critical=False,
            )
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")
    print(f"[Suite H] Built Betterleaks Adopted Edge Suite -> {out_path} (pos={len(pos_cases)}, neg={len(neg_cases)})")
    return examples


def benchmark_official_betterleaks(
    examples: list[GoldExample],
    suite_name: str,
    root: Path,
    min_confidence: str | None = None,
) -> EvalReport:
    """Run our compiled Official `betterleaks` v2 binary (`data/betterleaks_bin fs`) on a suite."""
    bl_bin = str(root / "data" / "betterleaks_bin")
    with tempfile.TemporaryDirectory(prefix="betterleaks_bench_") as tmpdir:
        tmp = Path(tmpdir)
        report_path = tmp / "report.json"
        files_dir = tmp / "prompts"
        files_dir.mkdir()
        id_by_fname: dict[str, int] = {}
        for i, ex in enumerate(examples):
            fname = f"p_{i:04d}.txt"
            (files_dir / fname).write_text(ex.text, encoding="utf-8")
            id_by_fname[fname] = i

        cmd = [
            bl_bin,
            "fs",
            str(files_dir),
            "-o",
            str(report_path),
            "--exit-code",
            "0",
            "--no-banner",
            "--silent",
        ]
        if min_confidence:
            cmd += ["--confidence", min_confidence]

        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True, text=True, check=False)
        batch_ms = (time.perf_counter() - t0) * 1000.0

        findings: list[dict[str, Any]] = []
        if report_path.exists() and report_path.stat().st_size > 2:
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                findings = raw
            elif isinstance(raw, dict):
                findings = raw.get("findings") or []

        spans_by_idx: dict[int, list[DetectedSpan]] = defaultdict(list)
        for fnd in findings:
            # Betterleaks v2 JSON schema: path / file / source / match / secret
            fpath = (
                fnd.get("path")
                or fnd.get("file")
                or (fnd.get("location") or {}).get("path")
                or (fnd.get("attributes") or {}).get("path")
                or ""
            )
            fname = Path(str(fpath)).name
            ex_i = id_by_fname.get(fname)
            if ex_i is None:
                continue
            match_obj = fnd.get("match")
            if isinstance(match_obj, dict):
                sec = str(match_obj.get("value") or match_obj.get("secret") or match_obj.get("raw") or "")
            else:
                sec = str(fnd.get("secret") or fnd.get("Secret") or match_obj or "")
            text = examples[ex_i].text
            pos = text.find(sec) if sec else -1
            s, e = (pos, pos + len(sec)) if pos >= 0 else (0, min(len(text), 10))
            spans_by_idx[ex_i].append(
                DetectedSpan(
                    start=s,
                    end=e,
                    label="BETTERLEAKS_FINDING",
                    text=sec,
                    confidence=1.0,
                    source="betterleaks",
                    rule_id=str(fnd.get("rule_id") or fnd.get("RuleID") or ""),
                )
            )

        per_doc_ms = batch_ms / max(1, len(examples))
        pred_flags = [len(spans_by_idx[i]) > 0 for i in range(len(examples))]
        pred_spans = [spans_by_idx[i] for i in range(len(examples))]
        tag = f"Official Betterleaks v2 ({min_confidence or 'all'})"
        return evaluate_predictions(f"{tag} [{suite_name}]", examples, pred_flags, pred_spans, [per_doc_ms] * len(examples))


def run_comparison(root: Path, gen_num: int = 7) -> dict[str, Any]:
    bl_rules_suite, bl_meta = build_betterleaks_official_rules_suite(
        root / "eval" / "betterleaks_raw_dump.jsonl",
        root / "eval" / "betterleaks_official_rules.jsonl",
    )
    bl_edges_suite = build_betterleaks_adopted_edges_suite(root / "eval" / "betterleaks_adopted_edges.jsonl")
    cred_suite = load_gold_benchmark(root / "eval" / "creddata_unseen_eval.jsonl")
    gold_suite = load_gold_benchmark(root / "eval" / "gold_eval.jsonl")
    stress_suite = load_gold_benchmark(root / "eval" / "stress_eval.jsonl")
    agent_no_pii = [e for e in gold_suite if e.bucket != "pii"] + [e for e in stress_suite if e.bucket != "wild_pii"]
    pub_suite = load_gold_benchmark(root / "eval" / "public_real_eval.jsonl")

    from training.common import eval_pure_engine as _eval_pure_engine
    from lacuna.pure_neural_engine import PureNeuralCascadeEngine

    t1_dir = root / "checkpoints" / f"gen_{gen_num}_tier1_crf"
    t2_dir = root / "checkpoints" / f"gen_{gen_num}_tier2_qwen3"
    eng_cas = PureNeuralCascadeEngine(tier1_ckpt=t1_dir, tier2_ckpt=t2_dir)

    suites = [
        ("G_betterleaks_455_rules", bl_rules_suite),
        ("H_betterleaks_adopted_edges", bl_edges_suite),
        ("B_creddata_unseen_secrets_only", cred_suite),
        ("C_agentic_prompts_secrets_only", agent_no_pii),
        ("F_public_real_all", pub_suite),
    ]

    out: dict[str, Any] = {"betterleaks_rules_meta": bl_meta, "gen": gen_num, "suites": {}}
    for sname, sdata in suites:
        print(f"\n==================== BETTERLEAKS v2 vs GITLEAKS 8.30 vs PURE NEURAL GEN {gen_num}: {sname} (n={len(sdata)}) ====================")
        r_gl = benchmark_official_gitleaks(sdata, sname)
        r_bl_all = benchmark_official_betterleaks(sdata, sname, root, min_confidence=None)
        r_bl_med = benchmark_official_betterleaks(sdata, sname, root, min_confidence="medium")
        r_ours, esc = _eval_pure_engine(eng_cas, sdata, f"Gen {gen_num} Pure-Neural Cascade [{sname}]")

        for rep in (r_gl, r_bl_all, r_bl_med, r_ours):
            print(
                f"  {rep.name:58s} | Rec={rep.prompt_recall*100:5.1f}% Prec={rep.prompt_precision*100:5.1f}% "
                f"F1={rep.prompt_f1*100:5.1f}% | FPR={rep.benign_fpr*100:4.1f}% | SpanF1={rep.span_f1*100:5.1f}% | "
                f"p50={rep.p50_ms:5.2f}ms p95={rep.p95_ms:5.2f}ms"
            )
        print(f"  [Gen {gen_num} Tier-2 Escalation Rate]: {esc*100:.1f}%")
        out["suites"][sname] = {
            "gitleaks_8_30": asdict(r_gl),
            "betterleaks_v2_all": asdict(r_bl_all),
            "betterleaks_v2_med": asdict(r_bl_med),
            f"gen{gen_num}_cascade_pure": asdict(r_ours),
            "tier2_escalation_rate": round(esc, 4),
        }

    # Detailed diagnostic on Suite G (455 rules) & Suite H (adopted edges)
    caught_r, missed_r = set(), set()
    pol = PolicyConfig()
    for ex in bl_rules_suite:
        if not ex.has_real_secret:
            continue
        rid = ex.bucket.replace("rule:", "")
        if eng_cas.scan(ex.text, pol).action != "allow":
            caught_r.add(rid)
        else:
            missed_r.add(rid)
    only_missed = sorted(missed_r - caught_r)
    total_r = len(caught_r | missed_r)
    print(
        f"\n[Suite G Betterleaks 455-Rule Coverage by Gen {gen_num}]: {len(caught_r)}/{total_r} "
        f"({len(caught_r)/max(1,total_r)*100:.1f}%) | missed {len(only_missed)} rules: {only_missed[:35]}"
    )

    edge_fns, edge_fps = [], []
    for ex in bl_edges_suite:
        d = eng_cas.scan(ex.text, pol)
        pred = d.action != "allow"
        if ex.has_real_secret and not pred:
            edge_fns.append((ex.bucket, ex.text.replace("\n", " ")[:90]))
        elif (not ex.has_real_secret) and pred:
            edge_fps.append((ex.bucket, ex.text.replace("\n", " ")[:90]))
    print(f"[Suite H Adopted Edges Diagnostics]: FNs={len(edge_fns)} {edge_fns[:10]} | FPs={len(edge_fps)} {edge_fps[:10]}")

    out["betterleaks_rule_coverage"] = {
        "caught": len(caught_r),
        "total": total_r,
        "missed_rules": only_missed,
    }
    out["suite_h_errors"] = {"fns": edge_fns, "fps": edge_fps}

    out_path = root / "eval" / f"betterleaks_vs_gen{gen_num}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Betterleaks vs Gen {gen_num} shootout -> {out_path}")
    return out


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[1]
    g = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    run_comparison(root, gen_num=g)

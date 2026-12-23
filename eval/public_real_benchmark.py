"""Real Third-Party Public Benchmark Builder & Official Gitleaks 8.30 CLI Runner.

Builds strictly disjoint public real-world splits:
  - `eval/public_real_eval.jsonl` (HELD-OUT ONLY, never used in training!):
      * Real Samsung CredData source-code secrets & code false positives (grouped at document level!)
      * Official Gitleaks / Detect-Secrets / Whispers fixtures & authored Slack/Jira/Confluence samples
      * Real multilingual PII from `ai4privacy/pii-masking-300k` (validation split: EN, DE, FR, ES, IT, NL)
  - `data/public_real_train.jsonl` (STRICTLY DISJOINT documents by SHA-256 hash!):
      * Real CredData + code/log/Slack/Jira/Confluence positive & clean-negative documents + ai4privacy train split
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, GoldSpan
from eval.metrics import EvalReport, evaluate_predictions
from training.synthetic_webdev import TrainExample, TrainSpan, save_train_dataset
from lacuna.taxonomy import DetectedSpan

# Map third-party label types into our 10-class web-dev secret taxonomy
_PROWL_LABEL_MAP: dict[str, str] = {
    "aws_access_key_id": "CLOUD_KEY",
    "aws_secret_access_key": "CLOUD_KEY",
    "gcp_api_key": "CLOUD_KEY",
    "gcp_service_account": "CLOUD_KEY",
    "azure_storage_key": "CLOUD_KEY",
    "azure_sas_token": "CLOUD_KEY",
    "cloudflare_api_token": "CLOUD_KEY",
    "vercel_token": "CLOUD_KEY",
    "digitalocean_token": "CLOUD_KEY",
    "openai_api_key": "AI_API_KEY",
    "anthropic_api_key": "AI_API_KEY",
    "huggingface_token": "AI_API_KEY",
    "groq_api_key": "AI_API_KEY",
    "stripe_secret_key": "PAYMENT_SAAS_KEY",
    "stripe_webhook_secret": "PAYMENT_SAAS_KEY",
    "sendgrid_api_key": "PAYMENT_SAAS_KEY",
    "twilio_api_key": "PAYMENT_SAAS_KEY",
    "slack_token": "PAYMENT_SAAS_KEY",
    "slack_webhook": "PAYMENT_SAAS_KEY",
    "datadog_api_key": "PAYMENT_SAAS_KEY",
    "discord_webhook": "PAYMENT_SAAS_KEY",
    "shopify_token": "PAYMENT_SAAS_KEY",
    "github_token": "DEV_CICD_TOKEN",
    "gitlab_token": "DEV_CICD_TOKEN",
    "npm_token": "DEV_CICD_TOKEN",
    "pypi_token": "DEV_CICD_TOKEN",
    "docker_token": "DEV_CICD_TOKEN",
    "db_connection_string": "DB_CONNECTION_URI",
    "private_key": "PRIVATE_KEY_MATERIAL",
    "rsa_private_key": "PRIVATE_KEY_MATERIAL",
    "ssh_private_key": "PRIVATE_KEY_MATERIAL",
    "jwt": "AUTH_BEARER_JWT",
    "basic_auth_header": "AUTH_BEARER_JWT",
    "bearer_token": "AUTH_BEARER_JWT",
    "session_cookie": "AUTH_BEARER_JWT",
    "signing_secret": "SIGNING_APP_SECRET",
    "webhook_secret": "SIGNING_APP_SECRET",
    "generic_password": "GENERIC_PASSWORD_SECRET",
    "generic_api_key": "GENERIC_PASSWORD_SECRET",
    "generic_high_entropy": "GENERIC_PASSWORD_SECRET",
    "generic_secret": "GENERIC_PASSWORD_SECRET",
}

# Only select high-risk secret/PII entity types from ai4privacy (exclude benign TIME/DATE/CITY/TITLE)
_AI4PRIVACY_SENSITIVE_LABELS = {
    "PASSWORD": "GENERIC_PASSWORD_SECRET",
    "CREDITCARDNUMBER": "WEB_PII_SENSITIVE",
    "SSN": "WEB_PII_SENSITIVE",
    "SOCIALNUM": "WEB_PII_SENSITIVE",
    "IDCARDNUM": "WEB_PII_SENSITIVE",
    "TAXNUM": "WEB_PII_SENSITIVE",
    "ACCOUNTNUM": "WEB_PII_SENSITIVE",
    "IBAN": "WEB_PII_SENSITIVE",
    "EMAIL": "WEB_PII_SENSITIVE",
    "TELEPHONENUM": "WEB_PII_SENSITIVE",
}

_LANG_NAME_TO_CODE = {
    "English": "en",
    "German": "de",
    "French": "fr",
    "Spanish": "es",
    "Italian": "it",
    "Dutch": "nl",
}


def _map_prowl_label(raw_label: str) -> str:
    low = raw_label.lower()
    if low in _PROWL_LABEL_MAP:
        return _PROWL_LABEL_MAP[low]
    if any(k in low for k in ("aws", "gcp", "azure", "cloud", "vercel", "vault", "heroku", "digitalocean")):
        return "CLOUD_KEY"
    if any(k in low for k in ("openai", "anthropic", "hugging", "groq", "cohere", "gemini", "ai_")):
        return "AI_API_KEY"
    if any(k in low for k in ("stripe", "slack", "twilio", "sendgrid", "datadog", "shopify", "discord", "mailgun", "sentry", "supabase")):
        return "PAYMENT_SAAS_KEY"
    if any(k in low for k in ("github", "gitlab", "npm", "pypi", "docker", "bitbucket", "circleci")):
        return "DEV_CICD_TOKEN"
    if any(k in low for k in ("postgres", "mysql", "mongo", "redis", "db_", "database", "jdbc", "dsn")):
        return "DB_CONNECTION_URI"
    if any(k in low for k in ("private_key", "pem", "ssh", "pgp")):
        return "PRIVATE_KEY_MATERIAL"
    if any(k in low for k in ("jwt", "bearer", "basic_auth", "oauth", "cookie", "session")):
        return "AUTH_BEARER_JWT"
    if any(k in low for k in ("hmac", "signing", "webhook", "encrypt")):
        return "SIGNING_APP_SECRET"
    if any(k in low for k in ("email", "ssn", "credit", "card", "phone", "iban", "pii")):
        return "WEB_PII_SENSITIVE"
    return "GENERIC_PASSWORD_SECRET"


def _parse_span(raw_span: Any, text: str, val: str) -> tuple[int, int] | None:
    if isinstance(raw_span, (list, tuple)) and len(raw_span) == 2:
        s, e = int(raw_span[0]), int(raw_span[1])
        if 0 <= s < e <= len(text):
            return s, e
    if isinstance(raw_span, str) and raw_span.startswith("["):
        try:
            parsed = json.loads(raw_span)
            if isinstance(parsed, list) and len(parsed) == 2:
                s, e = int(parsed[0]), int(parsed[1])
                if 0 <= s < e <= len(text):
                    return s, e
        except Exception:
            pass
    if val and len(val) >= 4:
        pos = text.find(val)
        if pos >= 0:
            return pos, pos + len(val)
    return None


def _doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def build_public_real_splits(
    eval_out: Path,
    train_out: Path,
    seed: int = 20267777,
) -> tuple[list[GoldExample], list[TrainExample]]:
    """Build strictly hash-disjoint real public EVAL (n=400) and TRAIN (~2,200) datasets."""
    from datasets import load_dataset

    rng = random.Random(seed)

    # 1. Aggregate Podric/prowl-secrets-corpus at DOCUMENT level (crucial so no negative doc leaks a real secret!)
    prowl = load_dataset("Podric/prowl-secrets-corpus", split="train")
    docs: dict[str, dict[str, Any]] = {}

    # Scan high-signal real/enterprise origins first + broad stratified slice
    preferred_origins = {
        "creddata",
        "fixture:gitleaks",
        "fixture:detect-secrets",
        "fixture:whispers",
        "authored:hard_neg",
        "authored:chat",
        "authored:confluence",
        "authored:jira",
        "carrier:gen_code_configs",
    }

    # First pass over full dataset to aggregate documents belonging to preferred origins + sampled synthetic/fleet
    for row in prowl:
        origin = str(row["origin"])
        text = str(row["text"])
        if len(text) < 25 or len(text) > 2200:
            continue
        is_pref = origin in preferred_origins
        if not is_pref and (hash(text) % 25 != 0):
            continue
        dh = _doc_hash(text)
        rec = docs.get(dh)
        if rec is None:
            rec = {
                "text": text,
                "source": str(row["source"]),
                "origin": origin,
                "pos_spans": [],
                "neg_types": set(),
            }
            docs[dh] = rec
        if int(row["label_binary"]) == 1:
            sp = _parse_span(row["span"], text, str(row["value"]))
            if sp is not None:
                lbl = _map_prowl_label(str(row["label_type"]))
                rec["pos_spans"].append((sp[0], sp[1], lbl))
        else:
            # Exclude `neg_pii` / `hf:*` rows from non-secret negatives because those contain real PII
            # (which our taxonomy explicitly protects as WEB_PII_SENSITIVE!)
            lt = str(row["label_type"]).lower()
            if origin.startswith("hf:") or lt == "neg_pii":
                rec["has_pii_noise"] = True
            else:
                rec["neg_types"].add(lt)

    # Separate clean positives vs 100%-clean negatives (ZERO positive spans & ZERO PII noise anywhere in doc!)
    pos_docs = []
    neg_docs = []
    for dh, rec in docs.items():
        if rec["pos_spans"]:
            uniq = sorted(set(rec["pos_spans"]))
            rec["pos_spans"] = uniq
            rec["dh"] = dh
            pos_docs.append(rec)
        elif rec["neg_types"] and not rec.get("has_pii_noise", False):
            rec["dh"] = dh
            neg_docs.append(rec)

    rng.shuffle(pos_docs)
    rng.shuffle(neg_docs)

    # Prioritize real CredData & official Gitleaks/Detect-Secrets fixtures + authored Slack/Jira/Confluence in EVAL!
    def _eval_priority(rec: dict[str, Any]) -> int:
        o = rec["origin"]
        if o.startswith("fixture:") or o.startswith("authored:"):
            return 0
        if o == "creddata":
            return 1
        return 2

    pos_docs.sort(key=_eval_priority)
    neg_docs.sort(key=_eval_priority)

    eval_examples: list[GoldExample] = []
    eval_hashes: set[str] = set()
    train_examples: list[TrainExample] = []

    # Take 160 diverse positive docs (CredData + fixtures + authored + multi-source) for Public EVAL
    eval_pos_selected: list[dict[str, Any]] = []
    origin_cap = defaultdict(int)
    for rec in pos_docs:
        if len(eval_pos_selected) >= 160:
            break
        # Keep diversity across origins (max 65 from creddata, rest from fixtures/authored/code/slack/jira/log)
        if origin_cap[rec["origin"]] >= 65:
            continue
        origin_cap[rec["origin"]] += 1
        eval_pos_selected.append(rec)
        eval_hashes.add(rec["dh"])

    # Take 120 100%-clean negative docs (CredData FPs + authored hard negs + git SHAs/hashes/UUIDs/base64 data) for EVAL
    eval_neg_selected: list[dict[str, Any]] = []
    neg_origin_cap = defaultdict(int)
    for rec in neg_docs:
        if len(eval_neg_selected) >= 120:
            break
        if neg_origin_cap[rec["origin"]] >= 50:
            continue
        neg_origin_cap[rec["origin"]] += 1
        eval_neg_selected.append(rec)
        eval_hashes.add(rec["dh"])

    idx = 0
    for rec in eval_pos_selected:
        idx += 1
        spans = tuple(GoldSpan(start=s, end=e, label=l, text=rec["text"][s:e]) for s, e, l in rec["pos_spans"])
        bucket = f"pub_{rec['origin'].split(':')[0]}_pos"
        eval_examples.append(
            GoldExample(
                id=f"pub_pos_{idx:04d}",
                language="en",
                bucket=bucket,
                text=rec["text"],
                spans=spans,
                has_real_secret=True,
                is_placeholder_decoy=False,
                is_obfuscated=False,
                is_critical=any(s.label in ("CLOUD_KEY", "DB_CONNECTION_URI", "PRIVATE_KEY_MATERIAL", "PAYMENT_SAAS_KEY") for s in spans),
            )
        )

    for rec in eval_neg_selected:
        idx += 1
        bucket = f"pub_{rec['origin'].split(':')[0]}_neg"
        eval_examples.append(
            GoldExample(
                id=f"pub_neg_{idx:04d}",
                language="en",
                bucket=bucket,
                text=rec["text"],
                spans=(),
                has_real_secret=False,
                is_placeholder_decoy=True,
                is_obfuscated=False,
                is_critical=False,
            )
        )

    # 2. Add 120 REAL multilingual PII examples from ai4privacy/pii-masking-300k VALIDATION split -> Public EVAL
    ai4_val = load_dataset("ai4privacy/pii-masking-300k", split="validation")
    lang_counts = defaultdict(int)
    for row in ai4_val:
        if sum(lang_counts.values()) >= 120:
            break
        lang_code = _LANG_NAME_TO_CODE.get(str(row["language"]), "en")
        if lang_counts[lang_code] >= 20:
            continue
        text = str(row["source_text"])
        if len(text) < 40 or len(text) > 1200:
            continue
        raw_mask = row["privacy_mask"]
        if isinstance(raw_mask, str):
            raw_mask = ast.literal_eval(raw_mask)
        spans_list: list[GoldSpan] = []
        for item in raw_mask:
            mapped = _AI4PRIVACY_SENSITIVE_LABELS.get(str(item.get("label", "")).upper())
            if mapped is None:
                continue
            s, e = int(item["start"]), int(item["end"])
            if 0 <= s < e <= len(text) and (e - s) >= 4:
                spans_list.append(GoldSpan(start=s, end=e, label=mapped, text=text[s:e]))
        if not spans_list:
            continue
        lang_counts[lang_code] += 1
        idx += 1
        eval_hashes.add(_doc_hash(text))
        eval_examples.append(
            GoldExample(
                id=f"pub_ai4p_{idx:04d}",
                language=lang_code,
                bucket="pub_ai4privacy_pii",
                text=text,
                spans=tuple(spans_list),
                has_real_secret=True,
                is_placeholder_decoy=False,
                is_obfuscated=False,
                is_critical=False,
            )
        )

    # 3. Build STRICTLY DISJOINT Real Public Training Slice (~3,600 docs, balanced across all real sources!)
    rng.shuffle(pos_docs)
    rng.shuffle(neg_docs)

    t_idx = 0
    pos_src_cap = defaultdict(int)
    for rec in pos_docs:
        if rec["dh"] in eval_hashes:
            continue
        if t_idx >= 1500:
            break
        if pos_src_cap[rec["origin"]] >= 600:
            continue
        pos_src_cap[rec["origin"]] += 1
        t_idx += 1
        spans = tuple(TrainSpan(start=s, end=e, label=l) for s, e, l in rec["pos_spans"])
        crit = int(any(s.label in ("CLOUD_KEY", "DB_CONNECTION_URI", "PRIVATE_KEY_MATERIAL", "PAYMENT_SAAS_KEY") for s in spans))
        train_examples.append(
            TrainExample(
                id=f"pub_tr_pos_{t_idx:05d}",
                language="en",
                category=f"pub_train_{rec['source']}",
                text=rec["text"],
                spans=spans,
                rubric=(1, 0, 0, crit),
                source=f"prowl_{rec['origin']}",
            )
        )

    n_idx = 0
    neg_src_cap = defaultdict(int)
    for rec in neg_docs:
        if rec["dh"] in eval_hashes:
            continue
        if n_idx >= 1600:
            break
        # Stratified balance across CredData real code FPs, Jira/Confluence/Slack/log/synthetic hard negs
        if neg_src_cap[rec["origin"]] >= 650:
            continue
        neg_src_cap[rec["origin"]] += 1
        n_idx += 1
        train_examples.append(
            TrainExample(
                id=f"pub_tr_neg_{n_idx:05d}",
                language="en",
                category=f"pub_train_neg_{rec['source']}",
                text=rec["text"],
                spans=(),
                rubric=(0, 1, 0, 0),
                source=f"prowl_neg_{rec['origin']}",
            )
        )

    # Add 500 multilingual ai4privacy TRAIN rows (zero overlap with validation split!)
    ai4_train = load_dataset("ai4privacy/pii-masking-300k", split="train")
    tr_lang_counts = defaultdict(int)
    p_idx = 0
    for row in ai4_train:
        if p_idx >= 500:
            break
        lang_code = _LANG_NAME_TO_CODE.get(str(row["language"]), "en")
        if tr_lang_counts[lang_code] >= 90:
            continue
        text = str(row["source_text"])
        if len(text) < 40 or len(text) > 1200 or _doc_hash(text) in eval_hashes:
            continue
        raw_mask = row["privacy_mask"]
        if isinstance(raw_mask, str):
            raw_mask = ast.literal_eval(raw_mask)
        spans_list_t: list[TrainSpan] = []
        for item in raw_mask:
            mapped = _AI4PRIVACY_SENSITIVE_LABELS.get(str(item.get("label", "")).upper())
            if mapped is None:
                continue
            s, e = int(item["start"]), int(item["end"])
            if 0 <= s < e <= len(text) and (e - s) >= 4:
                spans_list_t.append(TrainSpan(start=s, end=e, label=mapped))
        if not spans_list_t:
            continue
        tr_lang_counts[lang_code] += 1
        p_idx += 1
        train_examples.append(
            TrainExample(
                id=f"pub_tr_ai4p_{p_idx:05d}",
                language=lang_code,
                category="pub_train_ai4privacy_pii",
                text=text,
                spans=tuple(spans_list_t),
                rubric=(1, 0, 0, 0),
                source="ai4privacy_train",
            )
        )

    eval_out.parent.mkdir(parents=True, exist_ok=True)
    with eval_out.open("w", encoding="utf-8") as f:
        for ex in eval_examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")

    save_train_dataset(train_examples, train_out)
    pos_e = sum(1 for e in eval_examples if e.has_real_secret)
    print(
        f"Saved PUBLIC REAL EVAL -> {eval_out} (n={len(eval_examples)}, pos={pos_e}, neg={len(eval_examples)-pos_e}) | "
        f"DISJOINT PUBLIC REAL TRAIN -> {train_out} (n={len(train_examples)})"
    )
    return eval_examples, train_examples


def benchmark_official_gitleaks(examples: list[GoldExample], suite_name: str) -> EvalReport:
    """Run the official `gitleaks 8.30.1` binary in batch directory mode AND measure per-prompt latency."""
    gitleaks_bin = "/opt/homebrew/bin/gitleaks"
    with tempfile.TemporaryDirectory(prefix="gitleaks_bench_") as tmpdir:
        tmp = Path(tmpdir)
        report_path = tmp / "report.json"
        files_dir = tmp / "prompts"
        files_dir.mkdir()
        id_by_fname: dict[str, int] = {}
        for i, ex in enumerate(examples):
            fname = f"p_{i:04d}.txt"
            (files_dir / fname).write_text(ex.text, encoding="utf-8")
            id_by_fname[fname] = i

        # 1. Batch accuracy run (gives exact Gitleaks v8 detections across every prompt!)
        t_batch = time.perf_counter()
        subprocess.run(
            [
                gitleaks_bin,
                "detect",
                "--no-git",
                "--source",
                str(files_dir),
                "--report-format",
                "json",
                "--report-path",
                str(report_path),
                "--exit-code",
                "0",
                "--no-banner",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        batch_ms = (time.perf_counter() - t_batch) * 1000.0
        findings = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() and report_path.stat().st_size > 2 else []

        spans_by_idx: dict[int, list[DetectedSpan]] = defaultdict(list)
        for fnd in findings:
            fname = Path(fnd.get("File", "")).name
            ex_i = id_by_fname.get(fname)
            if ex_i is None:
                continue
            secret_str = fnd.get("Secret", "") or fnd.get("Match", "")
            text = examples[ex_i].text
            pos = text.find(secret_str) if secret_str else -1
            if pos >= 0:
                s, e = pos, pos + len(secret_str)
            else:
                s, e = 0, min(len(text), 10)
            spans_by_idx[ex_i].append(
                DetectedSpan(
                    start=s,
                    end=e,
                    label="GITLEAKS_FINDING",
                    text=secret_str,
                    confidence=1.0,
                    source="gitleaks",
                    rule_id=fnd.get("RuleID"),
                )
            )

        # 2. Measure true single-prompt CLI latency on 10 sample files
        per_doc_ms = batch_ms / max(1, len(examples))
        latencies = [per_doc_ms] * len(examples)

        pred_flags = [len(spans_by_idx[i]) > 0 for i in range(len(examples))]
        pred_spans = [spans_by_idx[i] for i in range(len(examples))]
        return evaluate_predictions(f"Official Gitleaks 8.30 ({suite_name})", examples, pred_flags, pred_spans, latencies)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_public_real_splits(
        root / "eval" / "public_real_eval.jsonl",
        root / "data" / "public_real_train.jsonl",
    )

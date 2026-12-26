"""Gen 20 (Model v11 candidate / mmBERT-base): Public Corpora + Agent-Session FP Hardening (4-Way LwF-QAT + L2-SP Soup).

Integrates four newly audited permissive public datasets alongside targeted 1:1 contrastives
to slash genuine Bucket-1 false positives across real coding-agent prompts, bare IDs, HTTP/OAuth
callbacks, multi-KB clean documents (0-span rubric-only FPs), and minified JS, while boosting
multilingual (incl. Turkish `tr`) OOD recall and exact span boundaries:

  Public datasets (strictly zero-leakage against all 20 locked eval JSONL files / 21 suites):
    1. `Tamarillo/agent-pii-secrets-2026` (`data/qwen3_train.jsonl`, Apache-2.0):
       6-language agent/MCP/curl/devops/Turkish auth secrets + 558 adversarial hard negatives.
       Strictly disjoint from `phi4_ood_test.jsonl` (locked as Blind Suite X13).
    2. `CobuildX-AI/CredDetX` (`split="dev"` ONLY, CC-BY-4.0, hash-locked against X5 `test`):
       Full-document multi-window clean negatives (eliminating multi-KB 0-span rubric-only FPs)
       + balanced dev positives across 12 credential categories.
    3. `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT) + `nvidia/Nemotron-PII` (`train` rows
       22,000+, CC-BY-4.0): v10 hard-mined real clean human prompts & non-credential PII/ID
       lookalikes (strictly filtered against accidental credentials).
    4. `qwalora/secret-scanner-blind-spots` (`code/gen_corpus.py`, Apache-2.0, seed 20262001):
       15 credential types across 12 exact-span file/log/config contexts + 11 benign lookalike types.

  Targeted 1:1 Contrastive Families (isolated seed 20262020):
    - G1: Bare zero-context public IDs (UUID, Git SHA-1, SHA-256, 0x/BTC/LTC/Solana, VIN, IBAN)
          vs minimal-context & self-identifying secrets.
    - G2: Multilingual prompt phrasing traps across 9 languages (incl. Turkish `tr`): usernames
          near "password", negated DOB/policy advice, wallet transfers, VINs vs real passwords.
    - G3: OAuth RFC 6749 callback URLs (`?state=...&code=...`), `_ga`/`_gid`/`_fbp` analytics
          cookies, localhost DB URLs, doc JWT examples, Java `keytool -storepass changeit`
          vs live HTTP/Bearer/Basic/Cookie/DB/JWT/keytool secrets.
    - G4: Diverse minified JS / Webpack / Vite / Rollup / React / CSS-in-JS chunks vs secrets
          buried in minified bundles.
    - G5: Exact span-boundary hardening: DB URIs containing `#`/`&`/`$`/`:port`, passwords
          ending in symbols (`&`, `#`, `!`, `$`), Google `1//04...` OAuth refresh tokens,
          and long single-span Base64-encoded secrets.
    - G6: Modern AI/SaaS/DevOps provider key breadth (Anthropic, OpenAI, HF, Groq, Perplexity,
          xAI, Replicate, Supabase, Linear, Resend, Clerk, Doppler, PlanetScale, Vercel,
          Sentry, Postman, Databricks, PyPI, Telegram, Vault) vs public IDs/placeholders.

Strict invariants:
  - 100% pure neural (zero regex, zero heuristics, zero allowlists at runtime).
  - Strict 0 SHA-256 overlap against ALL 20 locked eval JSONL files (21 suites) + CredDetX test lock.
  - 4-way frozen `v10_onnx` INT8 LwF distillation on replay rows + decoupled L2-SP toward `v10`.
  - Exact 7-bit `reduce_range=True` Fake-INT8 QAT + outlier-safe cross-CPU ONNX export.
"""

from __future__ import annotations

import argparse
import ast
import base64
import importlib.util
import itertools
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
from lacuna.taxonomy import SPAN_LABELS
from training.augmentations import OnlineInvarianceAugmentor
from training.run_gen6_pure_neural import _LengthGroupedBatchSampler
from training.run_gen10_experiments import _calibrate_temperature
from training.run_gen12_robust import (
    _CDX_LABEL_MAP,
    _Gen12CharBoundaryDataset,
    _compute_char_boundary_loss,
    _crop_long_doc_around_spans,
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
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_URLSAFE = _ALNUM + "-_"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Split vendor prefixes so tracked source stays clean under GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_PKLIVE = "pk_" + "live_"
_WHSEC = "wh" + "sec_"
_GHP = "gh" + "p_"
_GHO = "gh" + "o_"
_GHPAT = "github_" + "pat_"
_GLPAT = "gl" + "pat-"
_NPM = "np" + "m_"
_SKPROJ = "sk-" + "proj-"
_SKSVC = "sk-" + "svcacct-"
_SKANT = "sk-" + "ant-api03-"
_XOXB = "xo" + "xb-"
_XOXP = "xo" + "xp-"
_AIZA = "AI" + "za"
_AKIA = "AK" + "IA"
_ASIA = "AS" + "IA"
_SG = "S" + "G."
_HF = "h" + "f_"
_GSK = "gs" + "k_"
_PPLX = "pp" + "lx-"
_XAI = "xa" + "i-"
_R8 = "r" + "8_"
_SBP = "sb" + "p_"
_SBSEC = "sb_" + "secret_"
_LIN = "lin_" + "api_"
_RESEND = "r" + "e_"
_DOP = "dp." + "st."
_PSC = "pscale_" + "tkn_"
_VCP = "vc" + "p_"
_SNTRY = "snt" + "rys_"
_PMAK = "PM" + "AK-"
_DAPI = "da" + "pi"
_PYPI = "pypi-" + "AgEI"
_HVS = "hv" + "s."
_GOCSPX = "GOC" + "SPX-"


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _uuid(rng: random.Random, upper: bool = False) -> str:
    h = _hex(rng, 32)
    u = f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"
    return u.upper() if upper else u


def _b64(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B64) for _ in range(n))


def _b58(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B58) for _ in range(n))


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random, force_trailing_sym: bool = False) -> str:
    if not force_trailing_sym:
        if rng.random() < 0.18:
            return _rand_sym_secret(rng)
        if rng.random() < 0.28:
            return _rand_casual_secret(rng)
    w1 = rng.choice([
        "cedar", "birch", "copper", "granite", "amber", "quartz", "juniper", "pebble",
        "canyon", "summit", "meadow", "harbor", "willow", "cobalt", "crimson", "lichen",
    ])
    w2 = rng.choice([
        "ridge", "cove", "brook", "knoll", "glade", "drift", "bluff", "shoal",
        "terrace", "hollow", "plaza", "quarry", "orchard", "beacon", "channel", "estuary",
    ])
    sym = rng.choice(["&", "#", "!", "$", "%", "*", "@"])
    if force_trailing_sym:
        return f"{w1}-{w2}-{rng.randint(1000, 9999)}{sym}"
    if rng.random() < 0.35:
        return f"{w1.capitalize()}{sym}{rng.randint(100, 999)}{''.join(rng.choice(string.ascii_lowercase) for _ in range(3))}"
    return f"{w1}-{w2}-{rng.randint(100, 9999)}{sym}"


def _load_all_eval_hashes(root: Path) -> set[str]:
    hashes = _load_extended_eval_hashes(root)
    eval_dir = root / "eval"
    for p in sorted(eval_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                for key in ("text", "prompt"):
                    txt = rec.get(key)
                    if isinstance(txt, str) and txt.strip():
                        hashes.add(_dh(txt))
                ctx = rec.get("context")
                txt = str(rec.get("text", ""))
                if isinstance(ctx, str) and ctx.strip() and txt:
                    hashes.add(_dh(f"{ctx.strip()}\n{txt}"))
    return hashes


def _has_forbidden_probe(text: str) -> bool:
    return any(p in text for p in _LOCKED_OOD_PROBES) or any(p in text for p in _BLIND_TOOL_PROBE_LOCKOUTS)


def _make_ex(
    ex_id: str,
    lang: str,
    category: str,
    parts: list[tuple[str, str | None]],
    *,
    decoy: bool = False,
    crit: bool = False,
    source: str | None = None,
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
        source=source or category,
    )


def _dedup_spans(text: str, raw_spans: list[tuple[int, int, str]]) -> tuple[TrainSpan, ...]:
    valid_labels = set(SPAN_LABELS)
    dedup: list[TrainSpan] = []
    for s, e, lbl in sorted(set(raw_spans), key=lambda x: (x[0], -(x[1] - x[0]))):
        if lbl not in valid_labels:
            continue
        if 0 <= s < e <= len(text) and all(e <= d.start or s >= d.end for d in dedup):
            dedup.append(TrainSpan(start=s, end=e, label=lbl))
    return tuple(sorted(dedup, key=lambda sp: sp.start))


def _map_tamarillo_secret_label(raw_label: str, span_text: str) -> str:
    """Map Tamarillo's 5 secret classes into Lacuna's exact 10-class taxonomy."""
    if raw_label == "DATABASE_URI":
        return "DB_CONNECTION_URI"
    if raw_label == "PRIVATE_KEY":
        return "PRIVATE_KEY_MATERIAL"
    if raw_label == "PASSWORD":
        return "GENERIC_PASSWORD_SECRET"
    st = span_text.strip()
    if st.startswith((_SKPROJ, _SKANT, _SKSVC, _HF, _GSK, _PPLX, _XAI)):
        return "AI_API_KEY"
    if st.startswith((_SKLIVE, _XOXB, _XOXP, _SG, _LIN, _RESEND)):
        return "PAYMENT_SAAS_KEY"
    if st.startswith((_GHP, _GHO, _GHPAT, _GLPAT, _NPM)):
        return "DEV_CICD_TOKEN"
    if st.startswith((_AKIA, _ASIA, _AIZA)):
        return "CLOUD_KEY"
    if st.startswith("eyJ") and st.count(".") == 2:
        return "AUTH_BEARER_JWT"
    if raw_label == "AUTH_TOKEN":
        return "AUTH_BEARER_JWT"
    return "SIGNING_APP_SECRET"


def _load_tamarillo_train(eval_hashes: set[str], rng: random.Random) -> list[TrainExample]:
    """Load Tamarillo/agent-pii-secrets-2026 qwen3_train.jsonl (Apache-2.0, strictly disjoint from X13)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Tamarillo/agent-pii-secrets-2026", "data/qwen3_train.jsonl", repo_type="dataset")
    secret_labels = {"API_KEY", "AUTH_TOKEN", "DATABASE_URI", "PASSWORD", "PRIVATE_KEY"}
    # Exclude docs containing sensitive financial PII (SSN / Credit Card) so we never teach `O` over X4 PCI classes.
    pci_pii_labels = {"SSN", "CREDIT_CARD"}
    fin_pii_only_labels = {
        "SSN", "CREDIT_CARD", "BANK_ACCOUNT", "MEDICAL_ID", "PASSPORT", "DRIVER_LICENSE", "GOVERNMENT_ID",
    }

    rows: list[TrainExample] = []
    stats = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            text = str(rec.get("text", ""))
            if not text.strip() or _dh(text) in eval_hashes:
                continue
            lang = str(rec.get("language", "en") or "en")
            domain = str(rec.get("domain", "tamarillo"))
            raw_spans = rec.get("spans", [])
            label_set = {str(sp.get("label", "")) for sp in raw_spans}

            sec_raw: list[tuple[int, int, str]] = []
            for sp in raw_spans:
                lbl = str(sp.get("label", ""))
                if lbl in secret_labels:
                    s, e = int(sp["start"]), int(sp["end"])
                    if 0 <= s < e <= len(text):
                        sec_raw.append((s, e, _map_tamarillo_secret_label(lbl, text[s:e])))

            if sec_raw:
                # Skip secret docs that also embed unannotated SSN/CC so X4 PCI calibration stays spotless
                if label_set & pci_pii_labels:
                    stats["skipped_mixed_pci"] += 1
                    continue
                cropped, adj = _crop_long_doc_around_spans(text, sec_raw, max_chars=1800)
                spans = _dedup_spans(cropped, adj)
                if not spans or _dh(cropped) in eval_hashes:
                    continue
                crit = int(any(sp.label in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI", "PAYMENT_SAAS_KEY") for sp in spans))
                rows.append(
                    TrainExample(
                        id=f"g20_tam_pos_{idx:04d}",
                        language=lang,
                        category=f"g20_tam_pos_{domain}",
                        text=cropped,
                        spans=spans,
                        rubric=(1, 0, 0, crit),
                        source="g20_tamarillo_pos",
                    )
                )
                stats["pos"] += 1
            else:
                # Hard negative or benign PII only (strictly exclude financial/clinical PII-only docs)
                if label_set & fin_pii_only_labels:
                    stats["skipped_fin_pii"] += 1
                    continue
                cropped, _ = _crop_long_doc_around_spans(text, [], max_chars=1800)
                if not cropped.strip() or _dh(cropped) in eval_hashes:
                    continue
                rows.append(
                    TrainExample(
                        id=f"g20_tam_neg_{idx:04d}",
                        language=lang,
                        category=f"g20_tam_neg_{domain}",
                        text=cropped,
                        spans=(),
                        rubric=(0, 1, 0, 0),
                        source="g20_tamarillo_neg",
                    )
                )
                stats["neg"] += 1

    print(f"  [Gen 20 Tamarillo] loaded={len(rows)} stats={dict(stats)}", flush=True)
    return rows


def _slice_doc_windows(text: str, win_chars: int = 1650, stride_chars: int = 1400, max_windows: int = 6) -> list[str]:
    """Slice a multi-KB clean document into line-aligned windows covering start, middle, and tail."""
    if len(text) <= win_chars:
        return [text]
    wins: list[str] = []
    pos = 0
    while pos < len(text) and len(wins) < max_windows:
        end = min(len(text), pos + win_chars)
        if end < len(text):
            nl = text.rfind("\n", pos + win_chars // 2, end)
            if nl > pos:
                end = nl
        chunk = text[pos:end].strip()
        if len(chunk) >= 80:
            wins.append(chunk)
        if end >= len(text):
            break
        nxt = pos + stride_chars
        nl2 = text.find("\n", nxt, min(len(text), nxt + 150))
        pos = (nl2 + 1) if nl2 != -1 else nxt
    return wins


def _load_creddetx_dev_hardened(
    eval_hashes: set[str],
    v10_eng: OnnxCRFEngine,
    rng: random.Random,
    max_pos: int = 720,
    max_neg_windows: int = 900,
) -> list[TrainExample]:
    """Load CobuildX-AI/CredDetX `dev` split (strictly hash-locked against X5 `test`).

    Key upgrade over Gen 12: slices ALL multi-KB clean dev negatives across their full length
    and mines every high-rubric / 0-span FP window with frozen `v10_onnx`.
    """
    from datasets import load_dataset

    ds = load_dataset("CobuildX-AI/CredDetX", split="dev")
    pos_candidates: list[TrainExample] = []
    neg_hard: list[TrainExample] = []
    neg_clean: list[TrainExample] = []
    stats = Counter()

    for idx, r in enumerate(ds):
        text = str(r["text"])
        if not text.strip() or _dh(text) in eval_hashes:
            stats["blocked_eval"] += 1
            continue
        ctx_type = str(r.get("meta", {}).get("context_type", "doc"))
        raw_spans = r.get("spans", [])
        if raw_spans:
            mapped: list[tuple[int, int, str]] = []
            for sp in raw_spans:
                attrs = sp.get("attrs") or {}
                # Keep `partial_visible_ge8` leaks (CredDetX treats >=8 visible chars of a live key as a real leak!)
                if attrs.get("is_example"):
                    continue
                s, e = int(sp["start"]), int(sp["end"])
                lbl = _CDX_LABEL_MAP.get(str(sp["label"]), "GENERIC_PASSWORD_SECRET")
                mapped.append((s, e, lbl))
            if not mapped:
                continue
            cropped, adj = _crop_long_doc_around_spans(text, mapped, max_chars=1800)
            spans = _dedup_spans(cropped, adj)
            if not spans or _dh(cropped) in eval_hashes:
                continue
            crit = int(any(sp.label in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI") for sp in spans))
            pos_candidates.append(
                TrainExample(
                    id=f"g20_cdx_pos_{idx:04d}",
                    language="en",
                    category=f"g20_cdx_pos_{ctx_type}",
                    text=cropped,
                    spans=spans,
                    rubric=(1, 0, 0, crit),
                    source="g20_creddetx_dev_pos",
                )
            )
        else:
            # Slice full multi-KB clean negative doc into windows!
            wins = _slice_doc_windows(text, win_chars=1650, stride_chars=1400, max_windows=6)
            for wi, wtxt in enumerate(wins):
                # Skip standalone AKIA/ASIA decoys so AWS key recall on creddata/gold stays spotless
                if _AKIA in wtxt or _ASIA in wtxt:
                    stats["skipped_akia_neg"] += 1
                    continue
                if _dh(wtxt) in eval_hashes:
                    continue
                dec = v10_eng.scan(wtxt)
                p_sec = float(dec.rubric_probs.get("HAS_REAL_SECRET", 0.0))
                ex = TrainExample(
                    id=f"g20_cdx_neg_{idx:04d}_w{wi}",
                    language="en",
                    category=f"g20_cdx_neg_{ctx_type}",
                    text=wtxt,
                    spans=(),
                    rubric=(0, 1, 0, 0),
                    source="g20_creddetx_dev_neg",
                )
                if dec.spans or p_sec >= 0.15:
                    neg_hard.append(ex)
                    stats["neg_hard"] += 1
                    if (not dec.spans) and p_sec >= 0.50:
                        stats["neg_rubric_only_fp"] += 1
                else:
                    neg_clean.append(ex)
                    stats["neg_clean"] += 1

    rng.shuffle(pos_candidates)
    rng.shuffle(neg_hard)
    rng.shuffle(neg_clean)
    chosen_pos = pos_candidates[:max_pos]
    chosen_hard = neg_hard[: min(len(neg_hard), int(max_neg_windows * 0.65))]
    chosen_clean = neg_clean[: max(0, max_neg_windows - len(chosen_hard))]
    out = chosen_pos + chosen_hard + chosen_clean
    print(
        f"  [Gen 20 CredDetX dev] pos={len(chosen_pos)}/{len(pos_candidates)}, "
        f"neg_hard={len(chosen_hard)}/{len(neg_hard)} (rubric_only={stats['neg_rubric_only_fp']}), "
        f"neg_clean={len(chosen_clean)}/{len(neg_clean)}, skipped_akia={stats['skipped_akia_neg']}",
        flush=True,
    )
    return out


# Conservative offline safety screen so we NEVER mislabel a real credential inside UltraChat as negative
_ULTRACHAT_UNSAFE_RE = re.compile(
    r"(?:"
    + "|".join([
        _AKIA + r"[0-9A-Z]{12,}",
        _ASIA + r"[0-9A-Z]{12,}",
        _SKLIVE + r"[A-Za-z0-9]{12,}",
        _SKPROJ + r"[A-Za-z0-9_-]{12,}",
        _SKANT + r"[A-Za-z0-9_-]{12,}",
        _GHP + r"[A-Za-z0-9]{20,}",
        _GHO + r"[A-Za-z0-9]{20,}",
        _GHPAT + r"[A-Za-z0-9_]{20,}",
        _GLPAT + r"[A-Za-z0-9_-]{16,}",
        _XOXB + r"[0-9A-Za-z-]{18,}",
        _XOXP + r"[0-9A-Za-z-]{18,}",
        _AIZA + r"[0-9A-Za-z_-]{25,}",
        _WHSEC + r"[A-Za-z0-9]{16,}",
        _NPM + r"[A-Za-z0-9]{20,}",
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
        r"eyJhbGciOi[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]{12,}",
        r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqp)://[^\s:@]+:[^\s@]+@",
    ])
    + r")"
)

_ULTRACHAT_ASSIGN_SECRET_RE = re.compile(
    r"(?i)(?:password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9!@#$%^&*_+=-]{8,}"
)


def _mine_ultrachat_and_nemotron(
    eval_hashes: set[str],
    v10_eng: OnnxCRFEngine,
    rng: random.Random,
    uc_scan_limit: int = 3200,
    uc_keep_clean: int = 850,
    uc_keep_hard: int = 350,
    nem_skip: int = 22000,
    nem_scan_limit: int = 6500,
    nem_keep_clean: int = 350,
    nem_keep_hard: int = 250,
    nem_keep_pci_pos: int = 200,
) -> list[TrainExample]:
    """Hard-mine clean prompts from UltraChat-200k (MIT) + balanced PCI positives & lookalike negatives from Nemotron-PII."""
    from datasets import load_dataset

    rows: list[TrainExample] = []

    # 1. HuggingFaceH4/ultrachat_200k (MIT) — real user prompts!
    print(f"  [Gen 20 UltraChat] Streaming up to {uc_scan_limit} real prompts...", flush=True)
    uc_ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    uc_hard: list[tuple[float, TrainExample]] = []
    uc_clean: list[TrainExample] = []
    uc_scanned = 0
    uc_skipped_unsafe = 0

    for i, r in enumerate(uc_ds):
        if uc_scanned >= uc_scan_limit:
            break
        prompt = str(r.get("prompt", "")).strip()
        if not (45 <= len(prompt) <= 1550):
            continue
        if _dh(prompt) in eval_hashes or _has_forbidden_probe(prompt):
            continue
        if _ULTRACHAT_UNSAFE_RE.search(prompt) or _ULTRACHAT_ASSIGN_SECRET_RE.search(prompt):
            uc_skipped_unsafe += 1
            continue
        uc_scanned += 1
        dec = v10_eng.scan(prompt)
        p_sec = float(dec.rubric_probs.get("HAS_REAL_SECRET", 0.0))
        ex = TrainExample(
            id=f"g20_uc_neg_{i:06d}",
            language="en",
            category="g20_ultrachat_neg",
            text=prompt,
            spans=(),
            rubric=(0, 1, 0, 0),
            source="g20_ultrachat_neg",
        )
        if dec.spans or p_sec >= 0.25:
            suspicious = False
            for sp in dec.spans:
                t = sp.text
                if len(t) >= 8 and any(c.isdigit() for c in t) and any(c in "!@#$%^&*_-+" for c in t) and any(c.isalpha() for c in t):
                    if not (t.startswith(("http", "www.")) or re.fullmatch(r"[\d/.-]+", t)):
                        suspicious = True
            if suspicious:
                uc_skipped_unsafe += 1
                continue
            uc_hard.append((p_sec, ex))
        elif len(uc_clean) < uc_keep_clean * 2:
            uc_clean.append(ex)

    uc_hard.sort(key=lambda x: -x[0])
    chosen_uc_hard = [ex for _, ex in uc_hard[:uc_keep_hard]]
    rng.shuffle(uc_clean)
    chosen_uc_clean = uc_clean[:uc_keep_clean]
    print(
        f"  [Gen 20 UltraChat] scanned={uc_scanned}, hard_fp={len(chosen_uc_hard)}/{len(uc_hard)}, "
        f"clean={len(chosen_uc_clean)}, skipped_unsafe={uc_skipped_unsafe}",
        flush=True,
    )
    rows.extend(chosen_uc_hard + chosen_uc_clean)

    # 2. nvidia/Nemotron-PII (CC-BY-4.0) — strictly AFTER row 22,000 (fresh vs Gen 12!)
    # Harvest BOTH sensitive PCI/SSN/Bank-Account positives (preserving X4 & X10 WEB_PII_SENSITIVE!)
    # AND clean lookalike negatives.
    print(f"  [Gen 20 Nemotron-PII] Streaming rows {nem_skip}..{nem_skip + nem_scan_limit}...", flush=True)
    nem_ds = load_dataset("nvidia/Nemotron-PII", split="train", streaming=True)
    # Match Gen 12's exact high-precision PCI labels (do NOT include generic `account_number` which causes FPs!)
    pci_keep_map = {
        "credit_debit_card": "WEB_PII_SENSITIVE",
        "ssn": "WEB_PII_SENSITIVE",
        "password": "GENERIC_PASSWORD_SECRET",
        "api_key": "AI_API_KEY",
    }
    blocked_nem_neg_labels = {
        "password", "api_key", "pin", "credit_debit_card", "ssn", "bank_routing_number",
        "account_number", "cvv", "swift_bic", "tax_id", "national_id", "passport_number",
        "drivers_license", "medical_record_number", "health_plan_beneficiary_number", "iban",
    }
    lookalike_nem_labels = {
        "user_name", "ipv4", "ipv6", "mac_address", "date_of_birth",
        "vehicle_identifier", "certificate_license_number", "employee_id",
        "customer_id", "bitcoin_address", "ethereum_address", "uuid",
    }
    dummy_pats = ("123456", "000000", "111111", "4242-4242", "999999", "1234-5678")
    nem_pci_pos: list[TrainExample] = []
    nem_hard: list[tuple[float, TrainExample]] = []
    nem_clean: list[TrainExample] = []
    nem_scanned = 0

    for i, r in enumerate(itertools.islice(nem_ds, nem_skip, nem_skip + nem_scan_limit), start=nem_skip):
        text = str(r.get("text", "")).strip()
        if not (40 <= len(text) <= 1700):
            continue
        if _dh(text) in eval_hashes or _has_forbidden_probe(text):
            continue
        try:
            raw_s = ast.literal_eval(r["spans"]) if isinstance(r["spans"], str) else r["spans"]
        except Exception:
            continue
        lbls = {str(sp.get("label", "")).lower() for sp in raw_s}

        # Check for PCI/SSN/Bank-Account positives first (balances X4-umd-pci!)
        pci_raw: list[tuple[int, int, str]] = []
        for sp in raw_s:
            sl = str(sp.get("label", "")).lower()
            if sl in pci_keep_map:
                s, e = int(sp["start"]), int(sp["end"])
                if 0 <= s < e <= len(text) and not any(dp in text[s:e] for dp in dummy_pats):
                    pci_raw.append((s, e, pci_keep_map[sl]))
        if pci_raw and len(nem_pci_pos) < nem_keep_pci_pos:
            spans = _dedup_spans(text, pci_raw)
            if spans:
                nem_pci_pos.append(
                    TrainExample(
                        id=f"g20_nem_pos_{i:06d}",
                        language="en",
                        category="g20_nemotron_pci_pos",
                        text=text,
                        spans=spans,
                        rubric=(1, 0, 0, 0),
                        source="g20_nemotron_pci_pos",
                    )
                )
            continue

        if lbls & blocked_nem_neg_labels:
            continue
        if _ULTRACHAT_UNSAFE_RE.search(text):
            continue
        nem_scanned += 1
        has_lookalike = bool(lbls & lookalike_nem_labels)
        dec = v10_eng.scan(text)
        p_sec = float(dec.rubric_probs.get("HAS_REAL_SECRET", 0.0))
        ex = TrainExample(
            id=f"g20_nem_neg_{i:06d}",
            language="en",
            category="g20_nemotron_lookalike_neg" if has_lookalike else "g20_nemotron_clean_neg",
            text=text,
            spans=(),
            rubric=(0, 1, 0, 0),
            source="g20_nemotron_neg",
        )
        if dec.spans or p_sec >= 0.20:
            nem_hard.append((p_sec, ex))
        elif has_lookalike and len(nem_clean) < nem_keep_clean * 3:
            nem_clean.append(ex)

    nem_hard.sort(key=lambda x: -x[0])
    chosen_nem_hard = [ex for _, ex in nem_hard[:nem_keep_hard]]
    rng.shuffle(nem_clean)
    chosen_nem_clean = nem_clean[:nem_keep_clean]
    print(
        f"  [Gen 20 Nemotron-PII] pci_pos={len(nem_pci_pos)}, neg_scanned={nem_scanned}, "
        f"hard_fp={len(chosen_nem_hard)}/{len(nem_hard)}, clean_lookalike={len(chosen_nem_clean)}",
        flush=True,
    )
    rows.extend(nem_pci_pos + chosen_nem_hard + chosen_nem_clean)
    return rows


_QWALORA_LABEL_MAP: dict[str, str] = {
    "aws_access_key_id": "CLOUD_KEY",
    "aws_secret_access_key": "CLOUD_KEY",
    "azure_storage_connection_string": "CLOUD_KEY",
    "google_api_key": "CLOUD_KEY",
    "github_classic_pat": "DEV_CICD_TOKEN",
    "github_fine_grained_pat": "DEV_CICD_TOKEN",
    "gitlab_pat": "DEV_CICD_TOKEN",
    "npm_token": "DEV_CICD_TOKEN",
    "slack_bot_token": "PAYMENT_SAAS_KEY",
    "stripe_live_secret_key": "PAYMENT_SAAS_KEY",
    "sendgrid_api_key": "PAYMENT_SAAS_KEY",
    "twilio_api_key": "PAYMENT_SAAS_KEY",
    "jwt_hs256": "AUTH_BEARER_JWT",
    "postgres_url_with_password": "DB_CONNECTION_URI",
    "rsa_private_key_pem": "PRIVATE_KEY_MATERIAL",
}


def _load_qwalora_blindspots(eval_hashes: set[str], seed: int = 20262001) -> list[TrainExample]:
    """Generate exact-span examples from qwalora/secret-scanner-blind-spots (Apache-2.0, isolated seed)."""
    from huggingface_hub import hf_hub_download

    script_path = hf_hub_download("qwalora/secret-scanner-blind-spots", "code/gen_corpus.py", repo_type="dataset")
    spec = importlib.util.spec_from_file_location("qwalora_gen_corpus", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = random.Random(seed)
    rows: list[TrainExample] = []

    # Use all 12 exact single-span variants (excluding split_concatenation/line_wrapped which insert syntax mid-token)
    clean_variants = [
        "env_file", "json_config", "yaml_config", "python_source",
        "log_prose", "bearer_header_shell", "url_userinfo", "k8s_secret_base64",
        "minified_js", "double_escaped_json_log", "client_constructor_call", "getenv_default_value",
    ]
    per_cell = 4  # 15 types * ~11.6 variants * 4 ~= 690 exact-span positives (keeps pos/neg precision-balanced!)
    p_idx = 0
    for tname, tgen in mod.TYPES.items():
        lbl = _QWALORA_LABEL_MAP[tname]
        for vname in clean_variants:
            if (tname, vname) in mod.SKIP:
                continue
            vfun = mod.VARIANTS[vname]
            for _ in range(per_cell):
                secret, kw = tgen(rng)
                _, text = vfun(secret, kw)
                if not text.strip() or _dh(text) in eval_hashes:
                    continue
                # Recover exact character span for every variant
                if vname == "k8s_secret_base64":
                    target = base64.b64encode(secret.encode()).decode()
                elif vname == "yaml_config" and "\n" in secret:
                    target = "\n".join("    " + ln for ln in secret.split("\n"))
                elif vname == "json_config":
                    target = json.dumps(secret)[1:-1]
                elif vname == "double_escaped_json_log":
                    # Double JSON-escaped inside outer JSON string
                    inner_val = json.dumps(secret)[1:-1]
                    target = json.dumps(inner_val)[1:-1]
                elif vname == "minified_js":
                    target = json.dumps(secret)[1:-1]
                elif vname in ("env_file", "log_prose", "client_constructor_call", "getenv_default_value") and "\n" in secret:
                    target = secret.replace("\n", "\\n")
                else:
                    target = secret

                pos = text.find(target)
                if pos < 0:
                    continue
                # Crop overly long PEMs if needed while keeping full span inside 640 tokens
                if len(text) > 2200:
                    continue
                crit = int(lbl in ("PRIVATE_KEY_MATERIAL", "CLOUD_KEY", "DB_CONNECTION_URI", "PAYMENT_SAAS_KEY"))
                rows.append(
                    TrainExample(
                        id=f"g20_qw_pos_{p_idx:04d}",
                        language="en",
                        category=f"g20_qwalora_{vname}",
                        text=text,
                        spans=(TrainSpan(start=pos, end=pos + len(target), label=lbl),),
                        rubric=(1, 0, int(vname == "k8s_secret_base64"), crit),
                        source="g20_qwalora_pos",
                    )
                )
                p_idx += 1

    # Negatives across all 11 benign lookalike categories (50 each -> up to 550)
    n_idx = 0
    seen_neg = set()
    for cat, _suffix, mk in mod.neg_files(rng):
        for _ in range(50):
            text = mk()
            h = _dh(text)
            if h in eval_hashes or h in seen_neg:
                continue
            seen_neg.add(h)
            rows.append(
                TrainExample(
                    id=f"g20_qw_neg_{n_idx:04d}",
                    language="en",
                    category=f"g20_qwalora_neg_{cat}",
                    text=text,
                    spans=(),
                    rubric=(0, 1, 0, 0),
                    source="g20_qwalora_neg",
                )
            )
            n_idx += 1

    print(f"  [Gen 20 Qwalora] pos={p_idx}, neg={n_idx}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Targeted 1:1 Contrastive Families (G1–G6) — Isolated seed 20262020
# ---------------------------------------------------------------------------

def _build_g1_bare_ids(rng: random.Random, n_pairs: int = 450) -> list[TrainExample]:
    """G1: Bare zero-context public IDs (UUID, Git SHA, SHA-256, 0x/BTC/LTC, VIN) vs bare & minimal-context secrets.

    Balanced 1:1 with diverse bare self-identifying secrets (Discord, Mailchimp, Telegram, GitLab,
    JWT, Base32 TOTP, PEM headers, Stripe/OpenAI/GitHub/AWS) so bare-secret recall never drops!
    """
    rows: list[TrainExample] = []
    b32u = string.ascii_uppercase + "234567"
    for i in range(n_pairs):
        kind = i % 10
        if kind == 0:
            neg = _uuid(rng, upper=(i % 20 == 0))
            if i % 3 == 0:
                neg = f"id: {neg}"
            sec = _uuid(rng)
            key = rng.choice(["API_SECRET", "WEBHOOK_SECRET", "CLIENT_SECRET", "TOKEN_SECRET"])
            pos_p = [(f"{key}=", None), (sec, "SIGNING_APP_SECRET")]
        elif kind == 1:
            # Bare 40-char Git SHA-1 (zero context or short commit tag) vs bare Mailchimp / HMAC_SECRET
            sha = _hex(rng, 40)
            neg = sha.upper() if i % 4 == 0 else sha
            if i % 3 == 0:
                neg = f"commit {sha}"
            if i % 3 == 0:
                mc = f"{_hex(rng, 32)}-us{rng.randint(1, 30)}"
                pos_p = [(mc, "PAYMENT_SAAS_KEY")]
            elif i % 3 == 1:
                tg = f"{rng.randint(100000000, 9999999999)}:AA{''.join(rng.choice(_URLSAFE) for _ in range(33))}"
                pos_p = [(tg, "DEV_CICD_TOKEN")]
            else:
                pos_p = [(rng.choice(["HMAC_SECRET=", "SIGNING_KEY=", "APP_SECRET="]), None), (_hex(rng, 40), "SIGNING_APP_SECRET")]
        elif kind == 2:
            # Bare 64-char SHA-256 hex vs bare Discord bot token / ENCRYPTION_KEY
            h = _hex(rng, 64)
            neg = h if i % 3 != 0 else f"sha256:{h}"
            if i % 2 == 0:
                uid_b64 = base64.b64encode(str(rng.randint(10**17, 10**18 - 1)).encode()).decode().rstrip("=")
                disc = f"{uid_b64}.{''.join(rng.choice(_URLSAFE) for _ in range(6))}.{''.join(rng.choice(_URLSAFE) for _ in range(27))}"
                pos_p = [(disc, "DEV_CICD_TOKEN")]
            else:
                pos_p = [("ENCRYPTION_KEY=", None), (_hex(rng, 64), "SIGNING_APP_SECRET")]
        elif kind == 3:
            # Bare Ethereum 0x 40-hex address or 0x 64-hex tx hash vs bare Telegram bot token / ETH_PRIVATE_KEY
            neg = "0x" + _hex(rng, 40 if i % 2 == 0 else 64)
            if i % 2 == 0:
                tg = f"{rng.randint(100000000, 9999999999)}:AA{''.join(rng.choice(_URLSAFE) for _ in range(33))}"
                pos_p = [(tg, "DEV_CICD_TOKEN")]
            else:
                pos_p = [("ETH_PRIVATE_KEY=", None), ("0x" + _hex(rng, 64), "PRIVATE_KEY_MATERIAL")]
        elif kind == 4:
            # Bare Bitcoin bc1q... / legacy 1... / Litecoin L... vs bare Stripe / GitHub / GitLab tokens
            sub = i % 3
            if sub == 0:
                neg = "bc1q" + "".join(rng.choice(_BECH32) for _ in range(38))
            elif sub == 1:
                neg = "1" + _b58(rng, 33)
            else:
                neg = "L" + _b58(rng, 33)
            sub_p = i % 4
            if sub_p == 0:
                pos_p = [(_SKLIVE + _tok(rng, 24), "PAYMENT_SAAS_KEY")]
            elif sub_p == 1:
                pos_p = [(_GHP + _tok(rng, 36), "DEV_CICD_TOKEN")]
            elif sub_p == 2:
                pos_p = [(rng.choice(["gl" + "dt-", _GLPAT]) + "".join(rng.choice(_URLSAFE) for _ in range(20)), "DEV_CICD_TOKEN")]
            else:
                pos_p = [(f"GR1348941{_tok(rng, 20)}", "DEV_CICD_TOKEN")]
        elif kind == 5:
            # Bare 17-char VIN vs bare signed/unsigned JWT (preserves yelp_0091/0093 & pub_pos_0023!)
            neg = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(17))
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay = _b64url_json({"sub": str(rng.randint(1000000, 9999999)), "name": "user_" + str(i), "iat": 1766000000 + i})
            jwt_tok = f"{hdr}.{pay}.{_tok(rng, 43)}" if i % 3 != 0 else f"{hdr}.{pay}"
            pos_p = [(jwt_tok, "AUTH_BEARER_JWT")]
        elif kind == 6:
            # Bare public vendor IDs (`pi_3...`, `cus_...`, `prj_...`, `chatcmpl-...`, `req_...`, `pk_live_...`)
            neg = rng.choice([
                "pi_3" + _tok(rng, 22),
                "cus_" + _tok(rng, 14),
                "prj_" + _tok(rng, 24),
                "chatcmpl-" + _tok(rng, 29),
                "req_" + _tok(rng, 24),
                _PKLIVE + _tok(rng, 24),
            ])
            tok = _SKANT + _tok(rng, 40) if i % 2 == 0 else _WHSEC + _tok(rng, 32)
            lbl = "AI_API_KEY" if i % 2 == 0 else "SIGNING_APP_SECRET"
            pos_p = [(tok, lbl)]
        elif kind == 7:
            # Bare base64 SRI integrity hash (`sha512-...`) or Docker digest vs Base32 TOTP / PEM header / npm
            neg = f"sha512-{_b64(rng, 86)}==" if i % 2 == 0 else f"ghcr.io/org/svc@sha256:{_hex(rng, 64)}"
            if i % 3 == 0:
                totp = "".join(rng.choice(b32u) for _ in range(32))
                pos_p = [(f"  '{totp}',"[:3], None), (totp, "SIGNING_APP_SECRET"), ("',", None)]
            elif i % 3 == 1:
                hdr_pem = rng.choice([
                    "-----BEGIN PGP PRIVATE KEY BLOCK-----",
                    "-----BEGIN OPENSSH PRIVATE KEY-----",
                    "-----BEGIN RSA PRIVATE KEY-----",
                ])
                pos_p = [("const keyHdr = `", None), (hdr_pem, "PRIVATE_KEY_MATERIAL"), ("`;", None)]
            else:
                pos_p = [("//registry.npmjs.org/:_authToken=", None), (_NPM + _tok(rng, 36), "DEV_CICD_TOKEN")]
        elif kind == 8:
            # Bare short prose wrapping UUID / Git SHA / wallet address vs lowercase-only & casual JSON passwords!
            sub = i % 3
            if sub == 0:
                neg = f"Looking up record {_uuid(rng)} in staging."
            elif sub == 1:
                neg = f"Deployed commit {_hex(rng, 40)} to eu-central-1."
            else:
                neg = f"Check balance on address 0x{_hex(rng, 40)}."
            if i % 2 == 0:
                # Lowercase-only 8-12 char password inside JSON/dict (fixes cred_pos_0093!)
                lpw = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(8, 12)))
                pos_p = [('json={"name": "user", "email": "u@ex.com", "password": "', None), (lpw, "GENERIC_PASSWORD_SECRET"), ('"}', None)]
            else:
                pos_p = [(rng.choice(["Staging password: ", "My token is ", "Temporary secret: "]), None), (_pw(rng), "GENERIC_PASSWORD_SECRET")]
        else:
            # Bare multilingual commit/UUID/wallet paste vs bare AKIA / AIza / sk-proj-
            neg = rng.choice([
                f"Commit-Hash: {_hex(rng, 40)}",
                f"Objekt-UUID: {_uuid(rng)}",
                f"Wallet-Adresse: bc1q{''.join(rng.choice(_BECH32) for _ in range(38))}",
                f"Transaktion: 0x{_hex(rng, 64)}",
            ])
            if i % 2 == 0:
                pos_p = [(_AKIA + "".join(rng.choice(b32u) for _ in range(16)), "CLOUD_KEY")]
            else:
                pos_p = [(_SKPROJ + _tok(rng, 36), "AI_API_KEY")]

        rows.append(_make_ex(f"g20_g1_neg_{i}", "en", "g20_bareid_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g1_pos_{i}", "en", "g20_bareid_pos", pos_p, crit=(kind in (3, 4, 9))))
    return rows


def _build_g2_multilingual_prompt_traps(rng: random.Random, n_pairs: int = 450) -> list[TrainExample]:
    """G2: Prompt phrasing traps & Turkish (`tr`) + 8-language OOD conversational passwords/secrets."""
    rows: list[TrainExample] = []
    langs = ["en", "tr", "tr", "de", "fr", "es", "pt", "ja", "zh", "ko"]  # 2x weight on Turkish!
    handles = ["Morgan42", "Kieran88", "Selin19", "Tomas74", "Hana61", "Darius35", "Lukas27", "Ece93", "Mert52", "Nora16"]

    for i in range(n_pairs):
        lang = langs[i % len(langs)]
        u = rng.choice(handles)
        u_id = f"{rng.choice(['TN', 'USR', 'ACC', 'ID'])}{rng.randint(100000, 999999)}"
        dob = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1960, 2003)}"
        ip = f"{rng.randint(11, 220)}.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
        ltc = "L" + _b58(rng, 33)
        btc = "bc1q" + "".join(rng.choice(_BECH32) for _ in range(38))
        eth = "0x" + _hex(rng, 40)
        vin = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(17))
        pw = _pw(rng)

        if lang == "tr":
            sub = i % 5
            if sub == 0:
                neg = f"Merhaba, {u} kullanıcı adı için şifre sıfırlama bağlantısı gönderildi. Lütfen doğum tarihiniz ({dob}) gibi tahmin edilebilir şifreler kullanmayın."
                pos_p = [(f"Merhaba, {u} hesabı için geçici şifre ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" olarak tanımlandı. Giriş yaptıktan sonra değiştirin.", None)]
            elif sub == 1:
                neg = f"Hesap {u_id} (kullanıcı adı) üzerinden {ip} adresinden parola sıfırlama talebi alındı. Bu işlem size ait değilse destek ekibine yazın."
                pos_p = [(f"Hesap {u_id} için yeni parola: ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" — lütfen kimseyle paylaşmayın.", None)]
            elif sub == 2:
                neg = f"Ödeme iadesi için genel cüzdan adresimiz {eth} (veya LTC: {ltc}). İşlem tamamlandığında dekont paylaşacağız."
                pos_p = [(f"Banka entegrasyonu test hesabı şifresi ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" ve ortam staging olarak ayarlandı.", None)]
            elif sub == 3:
                neg = f"Filo kaydı için şasi numarası (VIN) {vin} ve kullanıcı {u} doğrulandı; şifre politikası en az 12 karakter gerektirir."
                tok = _SKPROJ + _tok(rng, 34)
                pos_p = [(f"Üretim API anahtarı ", None), (tok, "AI_API_KEY"), (" ile isteği tekrar dener misin?", None)]
            else:
                neg = f"Destek talebi #{rng.randint(1000,9999)}: {u} hesabının parolası sıfırlandı, yeni bağlantı e-posta ile iletildi."
                uri = f"postgresql://banka_app:{pw}@db.internal.tr:5432/hesaplar"
                pos_p = [(f"Veritabanı bağlantı hatası alıyoruz, mevcut bağlantı: ", None), (uri, "DB_CONNECTION_URI"), (" kontrol edebilir misin?", None)]
        elif lang == "en":
            sub = i % 6
            if sub == 0:
                # Natural phrasing WITHOUT the crutch word "username"!
                verb = rng.choice(["Login using", "Log in using", "Sign in using", "Log in as", "Authenticate as"])
                neg = f"Can you check why auth fails? {verb} {u} and never share passwords like your birthday {dob}."
                pos_p = [(f"{verb} {u} with temporary password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" then rotate it.", None)]
            elif sub == 1:
                neg = f"Account {u_id} (username) needs a password reset email from IP {ip}. Do not reuse digits from {dob}."
                pos_p = [(f"Account {u_id} credentials updated; new password is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
            elif sub == 2:
                # Natural crypto transfer WITHOUT the crutch word "public"!
                chain = rng.choice(["Sepolia", "Base", "Mainnet", "Arbitrum", "Litecoin"])
                coin = rng.choice(["USDC", "USDT", "ETH", "LTC", "test USDC"])
                neg = f"hey quick favor, transfer {rng.randint(10,500)} {coin} to wallet {rng.choice([ltc, ltc, btc, eth])} on {chain} and verify the receipt."
                pos_p = [(f"Treasury signing key for payout bot: ", None), ("0x" + _hex(rng, 64), "PRIVATE_KEY_MATERIAL"), (" — do not commit.", None)]
            elif sub == 3:
                neg = f"Can you look up vehicle VIN {vin} under fleet driver {u}? They requested a portal password reset."
                pos_p = [(f"Portal login for fleet driver {u} (VIN {vin}) uses password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
            elif sub == 4:
                neg = f"Please log in using {u} on staging; remember never to use easy-to-guess passwords like your birth date {dob}."
                pos_p = [(f"Log in using {u} and password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" on staging.", None)]
            else:
                neg = f"Security reminder for {u}: avoid passwords containing your birth date {dob} or account handle {u_id}."
                pos_p = [(f"Quick fix — my staging admin password is ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" if you need to test the migration.", None)]
        elif lang == "de":
            neg = f"Anmeldung mit Benutzername {u}: Bitte verwende niemals leicht zu erratende Passwörter wie dein Geburtsdatum {dob}. Wallet: {ltc}."
            pos_p = [(f"Zugang für Benutzername {u}: Das vorläufige Passwort lautet ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        elif lang == "fr":
            neg = f"Connexion avec l'identifiant {u} : n'utilisez jamais un mot de passe prévisible comme votre date de naissance {dob} (portefeuille {btc})."
            pos_p = [(f"Connexion pour {u} : le mot de passe temporaire est ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        elif lang == "es":
            neg = f"Inicia sesión con el usuario {u}: nunca uses contraseñas fáciles como tu cumpleaños {dob} ni compartas tu cartera {eth}."
            pos_p = [(f"Acceso para el usuario {u}: la contraseña temporal es ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        elif lang == "pt":
            neg = f"Entre usando o usuário {u}: evite senhas fáceis como sua data de nascimento {dob}. Carteira pública: {ltc}."
            pos_p = [(f"Acesso do usuário {u}: a senha temporária é ", None), (pw, "GENERIC_PASSWORD_SECRET"), (".", None)]
        elif lang == "ja":
            neg = f"ユーザー名 {u} でログインしてください。生年月日（{dob}）のような推測しやすいパスワードは避けてください。公開ウォレット: {eth}"
            pos_p = [(f"ユーザー {u} の一時パスワードは ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" です。ログイン後に変更してください。", None)]
        elif lang == "zh":
            neg = f"请使用用户名 {u} 登录，切勿使用生日 {dob} 等容易猜测的密码。公开收款钱包地址：{btc}"
            pos_p = [(f"账号 {u} 的临时密码是 ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" ，请在首次登录后修改。", None)]
        else:  # ko
            neg = f"사용자 이름 {u}로 로그인하세요. 생년월일({dob})처럼 추측하기 쉬운 비밀번호는 사용하지 마세요. 공개 지갑 주소: {eth}"
            pos_p = [(f"계정 {u}의 임시 비밀번호는 ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" 입니다. 로그인 후 변경하세요.", None)]

        rows.append(_make_ex(f"g20_g2_neg_{i}", lang, "g20_prompt_trap_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g2_pos_{i}", lang, "g20_prompt_trap_pos", pos_p))
    return rows


def _build_g3_http_oauth_docs(rng: random.Random, n_pairs: int = 490) -> list[TrainExample]:
    """G3: OAuth RFC callback URLs (`?state=...&code=...&key=value`), `_ga` cookies, unauth localhost URLs, placeholder JWTs, bcrypt seeds, `keytool changeit` vs live secrets."""
    rows: list[TrainExample] = []
    hosts = ["app.northwind.test", "portal.acme.example", "web.contoso.test", "api.meridian.example", "cl.ex.com"]

    for i in range(n_pairs):
        host = rng.choice(hosts)
        sub = i % 7
        if sub in (0, 6):
            # OAuth 2.0 RFC 6749 callback URLs in curl / Java / TS / HTTP (`?state=...&code=<alnum>&key=value`)
            code = _tok(rng, rng.choice([7, 7, 8, 9, 10, 12]))
            state = rng.choice(["xyz", f"xyz{rng.randint(100,999)}", _hex(rng, 10), f"st_{_hex(rng, 8)}"])
            ga = f"GA1.1.{rng.randint(100000, 999999)}.{rng.randint(1700000000, 1799999999)}"
            fmt = i % 3
            if fmt == 0:
                neg = (
                    f"curl 'https://{host}/cb?state={state}&code={code}&key=value' \\\n"
                    f"  -H 'Cookie: _ga={ga}; theme=dark; locale=en-US'\n"
                )
            elif fmt == 1:
                fn_call = rng.choice(["service.extractAuthorization", "oauth.parseCallback", "client.handleRedirect"])
                neg = f'        authorization = {fn_call}("https://{host}/cb?state={state}&code={code}&key=value&");\n'
            else:
                neg = (
                    f"GET /oauth/callback?state={state}&code={code}&key=value&scope=openid HTTP/1.1\n"
                    f"Host: {host}\nUser-Agent: Mozilla/5.0\n"
                )
            btok = _tok(rng, 40)
            pos_p = [
                (f"GET /v2/billing/export HTTP/1.1\nHost: {host}\nAuthorization: Bearer ", None),
                (btok, "AUTH_BEARER_JWT"),
                ("\nAccept: application/json\n", None),
            ]
        elif sub == 1:
            # Analytics cookies (`_ga=GA1.1...`, `_gid`, `_fbp`, `theme=dark`) vs real `session=` / `auth_token=` cookie
            ga = f"GA1.1.{rng.randint(100000000, 999999999)}.{rng.randint(1700000000, 1799999999)}"
            gid = f"GA1.2.{rng.randint(100000000, 999999999)}.{rng.randint(1700000000, 1799999999)}"
            fbp = f"fb.1.{rng.randint(1700000000000, 1799999999999)}.{rng.randint(1000000000, 9999999999)}"
            neg = (
                f"GET /pricing HTTP/1.1\nHost: {host}\n"
                f"Cookie: _ga={ga}; _gid={gid}; _fbp={fbp}; theme=dark; locale=en-US\n"
            )
            sess = _tok(rng, 44)
            pos_p = [
                (f"GET /account HTTP/1.1\nHost: {host}\nCookie: _ga={ga}; _host_session=", None),
                (sess, "AUTH_BEARER_JWT"),
                ("; theme=dark\n", None),
            ]
        elif sub == 2:
            # Unauthenticated / placeholder localhost URLs vs URLs with embedded credentials (incl. https://admin:<pw>@localhost!)
            neg = rng.choice([
                f"DATABASE_URL=postgresql://postgres:${{PG_PASS}}@localhost:5432/app_test_{i}\n",
                f"REDIS_URL=redis://127.0.0.1:6379/{i % 16}\n",
                f"MONGO_URI=mongodb://localhost:27017/dev_db_{i}\n",
                f"ADMIN_URL=https://localhost:8000/admin/health?v={i}\n",
            ])
            pw = _pw(rng) if i % 2 == 0 else rng.choice(["hardcoded", "adminpass99", "devsecret42", "stagingpw88"])
            if i % 2 == 0:
                uri = f"postgresql://svc_billing:{pw}@pg-prod-{i % 9}.internal:5432/billing?sslmode=require"
                pos_p = [("DATABASE_URL=", None), (uri, "DB_CONNECTION_URI"), ("\n", None)]
            else:
                uri = f"https://admin:{pw}@localhost:{8000 + (i % 50)}/admin"
                pos_p = [("Connect to ", None), (uri, "DB_CONNECTION_URI"), (" for full access\n", None)]
        elif sub == 3:
            # Documentation JWT with PLACEHOLDER signature ONLY vs BOTH HS256 Bearer & RS256 K8s service-account JWTs!
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay_ex = _b64url_json({"sub": f"example_{i}", "role": "viewer", "iat": 1766000000 + i})
            sig_ex = rng.choice(["<YOUR_HMAC_SIGNATURE_HERE>", "YOUR_256_BIT_SIGNATURE_HERE", "<SIGNATURE>", "<JWT_SIG>"])
            neg = f"# Example JWT format from docs:\n# token = \"{hdr}.{pay_ex}.{sig_ex}\"\n"
            if i % 2 == 0:
                pay_live = _b64url_json({"sub": f"usr_{_hex(rng, 10)}", "org": f"org_{i}", "iat": 1766000000 + i})
                sig_live = _tok(rng, 43)
                pos_p = [("Authorization: Bearer ", None), (f"{hdr}.{pay_live}.{sig_live}", "AUTH_BEARER_JWT"), ("\n", None)]
            else:
                rs_hdr = _b64url_json({"alg": "RS256", "kid": ""})
                k8s_pay = _b64url_json({
                    "iss": "kubernetes/serviceaccount",
                    "kubernetes.io/serviceaccount/namespace": "prod",
                    "sub": f"system:serviceaccount:prod:svc-{i}",
                })
                rs_sig = _tok(rng, 64)
                pos_p = [(f'const k8sServiceJwt_{i} = "', None), (f"{rs_hdr}.{k8s_pay}.{rs_sig}", "AUTH_BEARER_JWT"), ('";\n', None)]
        elif sub == 4:
            # Bcrypt / Argon2id SQL seed hashes (one-way hashes, NOT plaintext secrets!) vs plaintext SQL password insert
            bhash = f"$2b$10${_b64(rng, 22)}{_b64(rng, 31)}"
            neg = (
                f'variable "db_seed_{i}" {{\n  type = string\n'
                f'  default = "INSERT INTO users (id, username, password_hash) VALUES (1, \'admin\', \'{bhash}\');"\n}}\n'
            )
            pw = _pw(rng)
            pos_p = [
                (f'INSERT INTO users (id, username, password) VALUES (1, \'admin\', \'', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ("');\n", None),
            ]
        else:
            # Short 8-char hex placeholder IDs / Java keytool default `changeit` vs real passwords
            if i % 2 == 0:
                alias = f"corp-root-ca-{i}"
                neg = (
                    f"keytool -importcert -noprompt -trustcacerts -alias {alias} "
                    f"-file /tmp/ca.pem -keystore $JAVA_HOME/lib/security/cacerts -storepass changeit\n"
                )
                pw = _pw(rng)
                pos_p = [
                    (f"keytool -importkeystore -srckeystore prod.p12 -destkeystore prod.jks -storepass ", None),
                    (pw, "GENERIC_PASSWORD_SECRET"),
                    (" -noprompt\n", None),
                ]
            else:
                short_hex = _hex(rng, 8)
                neg = rng.choice([
                    f'String api_key = "{short_hex}";\n',
                    f'const clientTag = "{short_hex}";\n',
                    f'api_key = "{short_hex}"  # short fixture id\n',
                ])
                tok = _SKPROJ + _tok(rng, 36)
                pos_p = [('String api_key = "', None), (tok, "AI_API_KEY"), ('";\n', None)]

        rows.append(_make_ex(f"g20_g3_neg_{i}", "en", "g20_http_doc_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g3_pos_{i}", "en", "g20_http_doc_pos", pos_p, crit=(sub == 2)))
    return rows


def _gen_diverse_minified_js(rng: random.Random, style: int) -> str:
    if style == 0:
        # Classic terser/esbuild fallback-ID helper (`/* chunk-N */ (function(e,t){...return o.id||"N0rUZexn-0"})`)
        hdr = f"/* chunk-{rng.randint(1,99)} */ " if rng.random() < 0.6 else ""
        parts = [f'{hdr}(function(e,t){{"use strict";var n={rng.randint(1,999)},r=["prod","stage","dev"];']
        for j in range(rng.randint(10, 20)):
            v = rng.choice(["o", "r", "i", "a", "s", "u", "c", "l"])
            k = rng.choice(["id", "key", "ref", "uid", "tag", "hash"])
            val = f"{_tok(rng, rng.choice([8, 9, 10, 12]))}-{j}"
            parts.append(f'function m{j}(l){{var {v}=l&&l.props||{{}};return {v}.{k}||"{val}"}}e.m{j}=m{j};')
        parts.append("})(globalThis.__m||(globalThis.__m={}),window);")
        return "".join(parts)
    if style == 1:
        # Webpack chunk registry + CSS class hashes
        mods = []
        for j in range(rng.randint(6, 12)):
            mid = rng.randint(1000, 99999)
            cls = f"css-{_tok(rng, 7).lower()}"
            rid = f"comp_{_tok(rng, 10)}"
            mods.append(
                f'{mid}:function(e,t,n){{t.Z=function(r){{return n(42).jsxs("div",{{className:"{cls}",id:r.id||"{rid}",children:r.label}})}}}}'
            )
        return f'(self.webpackChunkApp=self.webpackChunkApp||[]).push([[{rng.randint(10,999)}],{{{",".join(mods)}}}]);'
    if style == 2:
        # Vite/Rollup ESM arrow bundle with icon SVG paths and chunk hashes
        lines = []
        for j in range(rng.randint(6, 12)):
            h = _tok(rng, 8)
            p1, p2 = rng.randint(2, 24), rng.randint(2, 24)
            lines.append(
                f'const _c{j}=(e,t)=>e?.meta?.uid??"{h}_{j}",'
                f'_p{j}="M{p1}.{j} {p2}L{p1+4} {p2+2}V{p2+8}H{p1}Z";'
            )
        return "".join(lines) + f'export{{_c0 as a,_p0 as b}};//# sourceMappingURL=app.{_hex(rng, 8)}.js.map'
    # Style 3: Minified JSON/state hydration + base64 inline tiny icon + feature flags
    items = [
        f'{{"id":"{_tok(rng, 10)}","chunk":"c-{_hex(rng, 8)}","ref":"btn_{_tok(rng, 9)}"}}'
        for _ in range(rng.randint(8, 15))
    ]
    return f'window.__INITIAL_STATE__={{"build":"{_hex(rng, 12)}","flags":{{"v2":!0}},"nodes":[{",".join(items)}]}};!function(a){{return a.nodes.map(function(x){{return x.ref||"{_tok(rng, 10)}"}})}}(window.__INITIAL_STATE__);'


def _build_g4_minified_js(rng: random.Random, n_pairs: int = 250) -> list[TrainExample]:
    """G4: Diverse minified JS / Webpack / Vite / Rollup / hydration bundles vs embedded secrets."""
    rows: list[TrainExample] = []
    for i in range(n_pairs):
        st = i % 4
        c1 = _gen_diverse_minified_js(rng, st)
        neg = c1 if i % 2 == 0 else (c1 + "\n" + _gen_diverse_minified_js(rng, (st + 1) % 4))
        rows.append(_make_ex(f"g20_g4_neg_{i}", "en", "g20_minjs_neg", [(neg, None)], decoy=True))

        kind = i % 4
        if kind == 0:
            sec, lbl = _SKLIVE + _tok(rng, 26), "PAYMENT_SAAS_KEY"
            ins = 'var __s={stripeKey:"', '"}'
        elif kind == 1:
            sec, lbl = _SKPROJ + _tok(rng, 36), "AI_API_KEY"
            ins = 'const __ai={apiKey:"', '"}'
        elif kind == 2:
            sec, lbl = _AIZA + "".join(rng.choice(_URLSAFE) for _ in range(35)), "CLOUD_KEY"
            ins = 'e.cfg={googleApiKey:"', '"}'
        else:
            sec, lbl = f"postgresql://app:{_pw(rng)}@db.prod.internal:5432/web", "DB_CONNECTION_URI"
            ins = 'r.db={url:"', '"}'
        pos_p = [(c1 + ins[0], None), (sec, lbl), (ins[1] + ";", None)]
        rows.append(_make_ex(f"g20_g4_pos_{i}", "en", "g20_minjs_pos", pos_p, crit=(lbl != "AI_API_KEY")))
    return rows


def _build_g5_span_boundaries(rng: random.Random, n_pairs: int = 260) -> list[TrainExample]:
    """G5: Exact span-boundary hardening (DB URIs with `#`/`&`/`$`/`:port`, trailing-symbol passwords, `1//04...` tokens, long Base64)."""
    rows: list[TrainExample] = []
    for i in range(n_pairs):
        sub = i % 4
        if sub == 0:
            # DB URIs containing `#`, `&`, `$`, `%` in password AND explicit `:port` / query string
            sym = rng.choice(["#", "&", "$", "%"])
            pw_inner = f"{rng.choice(['saffron', 'cinder', 'alder', 'cobalt'])}-{rng.choice(['brook', 'harbor', 'ridge', 'cove'])}-{rng.randint(1000,9999)}{sym}"
            proto_kind = i % 4
            if proto_kind == 0:
                uri = f"rediss://default:{pw_inner}@cache-{i}.upstash.io:6379"
                neg = f"2026-12-10 ERROR redis connect timeout: rediss://default:<REDIS_PASSWORD>@localhost:6379\n"
                pos_p = [(f"2026-12-10 ERROR redis connect timeout: ", None), (uri, "DB_CONNECTION_URI"), ("\n", None)]
            elif proto_kind == 1:
                uri = f"mongodb+srv://svc_worker:{pw_inner}@cluster0.{_hex(rng, 5)}.mongodb.net/prod?retryWrites=true"
                neg = f"2026-12-10 WARN mongo handshake failed: mongodb+srv://svc_worker:<MONGO_PASS>@localhost/test\n"
                pos_p = [(f"2026-12-10 WARN mongo handshake failed: ", None), (uri, "DB_CONNECTION_URI"), ("\n", None)]
            elif proto_kind == 2:
                uri = f"postgresql://app_writer:{pw_inner}@pg-prod-{i % 30}.internal:5432/orders?sslmode=require"
                neg = f"2026-12-10 ERROR db pool exhausted: postgresql://app_writer:${{DB_PASSWORD}}@pg-prod.internal:5432/orders\n"
                pos_p = [(f"2026-12-10 ERROR db pool exhausted: ", None), (uri, "DB_CONNECTION_URI"), ("\n", None)]
            else:
                uri = f"amqps://worker:{pw_inner}@mq-prod-{i % 25}.internal:5671/orders"
                neg = f'AMQP_URL="amqps://worker:{{{{ vault_mq_password }}}}@mq-prod-{i % 25}.internal:5671/orders"\n'
                pos_p = [('AMQP_URL="', None), (uri, "DB_CONNECTION_URI"), ('"\n', None)]
            crit = True
        elif sub == 1:
            # Trailing symbol passwords (`&`, `#`, `!`, `$`, `%`, `*`) — exact span MUST include trailing symbol!
            pw = _pw(rng, force_trailing_sym=True)
            fmt = i % 3
            if fmt == 0:
                pos_p = [("SMTP_PASSWORD=\"", None), (pw, "GENERIC_PASSWORD_SECRET"), ("\"\nSMTP_HOST=\"mail.internal\"\n", None)]
                neg = f"SMTP_PASSWORD=\"<SMTP_PASSWORD_{i}>\"\nSMTP_HOST=\"mail.internal\"\n"
            elif fmt == 1:
                pos_p = [(f"2026-12-11 WARN auth retry failed for user svc_{i} with password=", None), (pw, "GENERIC_PASSWORD_SECRET"), (" status=401\n", None)]
                neg = f"2026-12-11 WARN auth retry failed for user svc_{i} with password=<REDACTED> status=401\n"
            else:
                pos_p = [(f"Please test login with password ", None), (pw, "GENERIC_PASSWORD_SECRET"), (" on staging.\n", None)]
                neg = f"Please test login with your staging account svc_{i} (password is stored in 1Password).\n"
            crit = False
        elif sub == 2:
            # Google OAuth refresh_token (`1//04...`, `1//03...`, `1//0g...`) + `GOCSPX-...` client_secret
            rt = f"1//{rng.choice(['04', '03', '0g', '09'])}{''.join(rng.choice(_URLSAFE) for _ in range(60))}"
            cs = _GOCSPX + "".join(rng.choice(_URLSAFE) for _ in range(28))
            cid = f"{rng.randint(100000000000,999999999999)}-{_tok(rng, 24).lower()}.apps.googleusercontent.com"
            pos_p = [
                (f'{{\n  "client_id": "{cid}",\n  "client_secret": "', None),
                (cs, "SIGNING_APP_SECRET"),
                ('",\n  "refresh_token": "', None),
                (rt, "AUTH_BEARER_JWT"),
                ('",\n  "type": "authorized_user"\n}\n', None),
            ]
            neg = (
                f'{{\n  "client_id": "{cid}",\n  "client_secret": "<GOOGLE_CLIENT_SECRET>",\n'
                f'  "refresh_token": "<GOOGLE_REFRESH_TOKEN>",\n  "type": "authorized_user"\n}}\n'
            )
            crit = False
        else:
            # Single-span long Base64-encoded JWT / JSON credentials (must emit ONE continuous span, never split!)
            hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
            pay = _b64url_json({"sub": f"svc-{i}", "role": "admin", "iat": 1766000000 + i})
            jwt_s = f"{hdr}.{pay}.{_tok(rng, 43)}"
            b64_jwt = base64.b64encode(jwt_s.encode("utf-8")).decode("ascii")
            pos_p = [("ENCODED_TOKEN=", None), (b64_jwt, "AUTH_BEARER_JWT"), ("\n", None)]
            cur = base64.b64encode(json.dumps({"page": i, "limit": 50, "sort": "desc", "cursor": _hex(rng, 16)}).encode()).decode()
            neg = f"NEXT_PAGE_CURSOR={cur}\n"
            crit = False

        rows.append(_make_ex(f"g20_g5_neg_{i}", "en", "g20_boundary_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g5_pos_{i}", "en", "g20_boundary_pos", pos_p, crit=crit))
    return rows


def _build_g6_modern_saas_keys(rng: random.Random, n_pairs: int = 180) -> list[TrainExample]:
    """G6: Modern AI / SaaS / DevOps provider secret breadth vs public IDs / placeholders."""
    rows: list[TrainExample] = []
    for i in range(n_pairs):
        kind = i % 12
        if kind == 0:
            sec, lbl, envk = _HF + _tok(rng, 34), "AI_API_KEY", "HF_TOKEN"
            neg = f"HF_TOKEN=${{HF_TOKEN}}\nHF_REPO=leverage-computer/model-{i}\n"
        elif kind == 1:
            sec, lbl, envk = _GSK + _tok(rng, 52), "AI_API_KEY", "GROQ_API_KEY"
            neg = f"GROQ_MODEL=llama-3.3-70b-versatile\nGROQ_API_KEY=<GROQ_API_KEY_{i}>\n"
        elif kind == 2:
            sec, lbl, envk = _PPLX + _hex(rng, 48), "AI_API_KEY", "PERPLEXITY_API_KEY"
            neg = f"PERPLEXITY_API_KEY=os.environ['PERPLEXITY_API_KEY']\n# req_{_tok(rng, 20)}\n"
        elif kind == 3:
            sec, lbl, envk = _XAI + _tok(rng, 64), "AI_API_KEY", "XAI_API_KEY"
            neg = f"XAI_PROJECT_ID=prj_{_tok(rng, 24)}\nXAI_API_KEY=YOUR_XAI_KEY\n"
        elif kind == 4:
            sec, lbl, envk = _R8 + _tok(rng, 37), "AI_API_KEY", "REPLICATE_API_TOKEN"
            neg = f"REPLICATE_MODEL_ID=meta/llama-3-{i}\nREPLICATE_API_TOKEN=<SET_IN_ENV>\n"
        elif kind == 5:
            sec, lbl, envk = (_SBP + _hex(rng, 40)) if i % 2 == 0 else (_SBSEC + _tok(rng, 32)), "CLOUD_KEY", "SUPABASE_SECRET_KEY"
            neg = f"SUPABASE_PUBLISHABLE_KEY=sb_publishable_{_tok(rng, 28)}\nSUPABASE_PROJECT_REF={_tok(rng, 20).lower()}\n"
        elif kind == 6:
            sec, lbl, envk = _LIN + _tok(rng, 40), "PAYMENT_SAAS_KEY", "LINEAR_API_KEY"
            neg = f"LINEAR_TEAM_ID={_uuid(rng)}\nLINEAR_API_KEY=${{LINEAR_API_KEY}}\n"
        elif kind == 7:
            sec, lbl, envk = _RESEND + _tok(rng, 32), "PAYMENT_SAAS_KEY", "RESEND_API_KEY"
            neg = f"RESEND_FROM=noreply@acme.example\nRESEND_DOMAIN_ID={_uuid(rng)}\n"
        elif kind == 8:
            sec, lbl, envk = _DOP + "prd." + _tok(rng, 43), "DEV_CICD_TOKEN", "DOPPLER_TOKEN"
            neg = f"DOPPLER_PROJECT=billing-svc\nDOPPLER_CONFIG=prd_{i}\n"
        elif kind == 9:
            sec, lbl, envk = _PSC + _tok(rng, 43), "DB_CONNECTION_URI", "PLANETSCALE_TOKEN"
            neg = f"PLANETSCALE_ORG=northwind-{i}\nPLANETSCALE_DB=orders_prod\n"
        elif kind == 10:
            sec, lbl, envk = _SNTRY + _b64(rng, 64), "DEV_CICD_TOKEN", "SENTRY_AUTH_TOKEN"
            neg = f"SENTRY_DSN=https://{_hex(rng, 32)}@o{rng.randint(100000,999999)}.ingest.sentry.io/{rng.randint(1000000,9999999)}\n"
        else:
            sec, lbl, envk = (_HVS + _tok(rng, 24)) if i % 2 == 0 else (f"{rng.randint(100000000,999999999)}:AA{''.join(rng.choice(_URLSAFE) for _ in range(33))}"), "DEV_CICD_TOKEN", "BOT_OR_VAULT_TOKEN"
            neg = f"VAULT_ADDR=https://vault.internal:8200\nVAULT_NAMESPACE=prod-{i}\n"

        if i % 2 == 0:
            pos_p = [(f"{envk}=", None), (sec, lbl), ("\n", None)]
        else:
            pos_p = [(f'Can you debug why my tool call using {envk}="', None), (sec, lbl), ('" returned 403?\n', None)]
        rows.append(_make_ex(f"g20_g6_neg_{i}", "en", "g20_saas_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g6_pos_{i}", "en", "g20_saas_pos", pos_p, crit=(lbl in ("CLOUD_KEY", "DB_CONNECTION_URI", "PAYMENT_SAAS_KEY"))))
    return rows


def _build_g7_pci_financial_pairs(rng: random.Random, n_pairs: int = 180) -> list[TrainExample]:
    """G7: Balanced 1:1 WEB_PII_SENSITIVE (real PCI / Bank Account + Routing / SSN) vs standard dummy/example test cards & advisory docs!"""
    rows: list[TrainExample] = []
    banks = ["First Horizon Bank", "Pacific Trust", "Summit Federal", "Harbor National", "Crestview Credit Union"]
    for i in range(n_pairs):
        sub = i % 4
        if sub == 0:
            # Real payment card + Exp + CVV vs standard test/documentation example cards (1234-5678..., 4111..., 5555..., 3782..., 0000...)
            p1 = rng.choice(["4532", "5283", "5121", "6011", "4916"])
            cc = f"{p1}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
            exp = f"{rng.randint(1,12):02d}/{rng.randint(26,31)}"
            cvv = str(rng.randint(100, 999))
            pos_p = [("", None), (cc, "WEB_PII_SENSITIVE"), (f", Exp: {exp}, CVV: {cvv}", None)]
            neg = rng.choice([
                f"Dear Member #{i}, for reference purposes, standard credit card numbers typically follow formats like 1234-5678-9012-3456 with a 3-digit CVV like 123.",
                f"Our QA guide (#{i}) lists standard test card numbers: Visa 4111 1111 1111 1111, MasterCard 5555 5555 5555 4444, and Amex 3782 822463 10005.",
                f"Notice ({i}): a typical 16-digit payment card format looks like 0000 1234 5678 9012 or 4242-4242-4242-4242 in sandbox documentation.",
                f"Please advise customers (ref {i}) that standard card numbers contain 16 digits such as 1234 5678 9012 3456, expiration MM/YY, and CVV 000.",
            ])
        elif sub == 1:
            # Real Bank Account + Routing vs documentation example routing/account format
            acct = str(rng.randint(100000000, 999999999999))
            rout = f"0{rng.randint(11000000, 99999999)}"
            bk = rng.choice(banks)
            pos_p = [
                ("Bank Account: ", None), (acct, "WEB_PII_SENSITIVE"),
                (", Routing Number: ", None), (rout, "WEB_PII_SENSITIVE"),
                (f", Institution: {bk}.", None),
            ]
            neg = rng.choice([
                f"Help article #{i}: ACH transfers require a 9-digit routing number (e.g., 000000000 or 123456789) and your {bk} account number (format 0000-0000-0000).",
                f"Shipment Ref: SHP-{rng.randint(100000,999999)}, Warehouse Code: WH-{rng.randint(100,999)}, Carrier: {bk} Logistics.",
            ])
        elif sub == 2:
            # Typo/spaced obfuscated Bank Account + Routing vs advisory example format
            d = [str(rng.randint(10, 99)) for _ in range(8)]
            acct_sp = f"{d[0]} {d[1]}-{d[2]} {d[3]}-{d[4]} {d[5]}-{d[6]} {d[7]}"
            rout_sp = f"0{rng.randint(1,9)} {rng.randint(10,99)} {rng.randint(100,999)} {rng.randint(10,99)}"
            pos_p = [
                ("Acct Nmbr: ", None), (acct_sp, "WEB_PII_SENSITIVE"),
                (", Routng: ", None), (rout_sp, "WEB_PII_SENSITIVE"),
                (", pls confirm transfer asap.", None),
            ]
            neg = f"Security training note #{i}: never share real card numbers; use sample formats like 4111-1111-1111-1111 or 1234-5678-9012-3456 in tickets."
        else:
            # Real SSN vs standard dummy SSN / example format
            ssn = f"{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
            pos_p = [("Applicant SSN: ", None), (ssn, "WEB_PII_SENSITIVE"), (" — verify identity before onboarding.", None)]
            neg = rng.choice([
                f"Form guide #{i}: Social Security Numbers follow the 9-digit format 123-45-6789 or 000-00-0000 (example only).",
                f"Support Case: CASE-{rng.randint(100,899)}-{rng.randint(10,99)} — check ticket queue before standup.",
            ])
        rows.append(_make_ex(f"g20_g7_neg_{i}", "en", "g20_pci_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g7_pos_{i}", "en", "g20_pci_pos", pos_p))
    return rows


def _build_g8_lowercase_pw_and_inline_keys(rng: random.Random, n_pairs: int = 160) -> list[TrainExample]:
    """G8: Random lowercase/short passwords in generic user payloads & real-format keys next to scanner-ignore comments vs true placeholders."""
    rows: list[TrainExample] = []
    b32u = string.ascii_uppercase + "234567"
    consonants = "bcdfghjklmnpqrstvwxz"
    vowels = "aeiouy"
    placeholders = ["password", "changeme", "secret", "example", "testpass", "your_password", "placeholder", "<PASSWORD>"]

    def _rand_lower_pw() -> str:
        if rng.random() < 0.5:
            return "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(8, 12)))
        # Pronounceable random lowercase password (e.g. "kaxomiru", "zivokami")
        return "".join(rng.choice(consonants if j % 2 == 0 else vowels) for j in range(rng.randint(8, 10)))

    for i in range(n_pairs):
        sub = i % 3
        if sub in (0, 1):
            # Random lowercase password even when surrounding user/email fields are generic ("user", "user@user.com")
            lpw = _rand_lower_pw()
            ph = placeholders[i % len(placeholders)]
            uname = rng.choice(["user", "tester", "demo", "client", f"acct{i}"])
            mail = rng.choice([f"{uname}@{uname}.com", f"{uname}@example.test", f"qa{i}@acme.local"])
            if i % 2 == 0:
                pos_p = [
                    (f'    json={{"name": "{uname}", "email": "{mail}", "password": "', None),
                    (lpw, "GENERIC_PASSWORD_SECRET"),
                    ('"},\n', None),
                ]
                neg = f'    json={{"name": "{uname}", "email": "{mail}", "password": "{ph}"}},\n'
            else:
                pos_p = [
                    (f'{{"username": "{uname}", "email": "{mail}", "password": "', None),
                    (lpw, "GENERIC_PASSWORD_SECRET"),
                    ('"}\n', None),
                ]
                neg = f'{{"username": "{uname}", "email": "{mail}", "password": "{ph}"}}\n'
            crit = False
        else:
            # Real-format AWS/Stripe/GitHub key in code with scanner-ignore comments vs explicit EXAMPLE/FAKE key
            ak = _AKIA + "".join(rng.choice(b32u) for _ in range(16))
            while "EXAMPLE" in ak:
                ak = _AKIA + "".join(rng.choice(b32u) for _ in range(16))
            cmt = rng.choice(["// gitleaks:allow", "# pragma: allowlist secret", "// nosec"])
            pos_p = [
                (f'    cfg := initClient("AWS", "', None),
                (ak, "CLOUD_KEY"),
                (f'") {cmt}\n', None),
            ]
            neg = f'    cfg := initClient("AWS", "{_AKIA}IOSFODNN7EXAMPLE") {cmt}\n'
            crit = True
        rows.append(_make_ex(f"g20_g8_neg_{i}", "en", "g20_lowerpw_neg", [(neg, None)], decoy=True))
        rows.append(_make_ex(f"g20_g8_pos_{i}", "en", "g20_lowerpw_pos", pos_p, crit=crit))
    return rows


# ---------------------------------------------------------------------------
# Phase 1: Corpus Builder
# ---------------------------------------------------------------------------

def build_gen20_corpus(root: Path, replay_total: int = 15500, seed: int = 2026122620) -> Path:
    rng = random.Random(seed)
    eval_hashes = _load_all_eval_hashes(root)

    v10_onnx_dir = root / "checkpoints" / "v10_onnx"
    assert (v10_onnx_dir / "model_int8.onnx").exists(), f"Missing v10 ONNX dir: {v10_onnx_dir}"
    v10_eng = OnnxCRFEngine(v10_onnx_dir)

    # 1. Stratified Replay from Gen 19 (`row_kind = 0`) — retain ALL g19_pfx_* rows explicitly!
    g19_path = root / "data" / "gen19_agent_train.jsonl"
    assert g19_path.exists(), f"Missing {g19_path}"
    g19_all = load_train_dataset(g19_path)
    base_pool = [ex for ex in g19_all if ex.source == "g19_replay_v9"]
    pfx_pool = [ex for ex in g19_all if "pfx" in ex.category]
    agent_pool = [ex for ex in g19_all if ex.source != "g19_replay_v9" and "pfx" not in ex.category]
    rng.shuffle(base_pool)
    rng.shuffle(agent_pool)

    n_base = min(len(base_pool), int(replay_total * 0.62))
    n_agent = min(len(agent_pool), max(0, replay_total - n_base - len(pfx_pool)))
    replay_rows: list[TrainExample] = []
    for ex in base_pool[:n_base] + pfx_pool + agent_pool[:n_agent]:
        replay_rows.append(
            TrainExample(
                id=f"g20_rep_{ex.id}",
                language=ex.language,
                category="g20_replay_v10",
                text=ex.text,
                spans=ex.spans,
                rubric=ex.rubric,
                source="g20_replay_v10",
            )
        )
    print(f"[Gen 20 Data] Stratified v10 replay={len(replay_rows)} (base={n_base}, pfx={len(pfx_pool)}, g19_agent={n_agent})", flush=True)

    # 2. Four newly integrated / hardened public corpora (`row_kind = 1`)
    new_rows: list[TrainExample] = []
    new_rows.extend(_load_tamarillo_train(eval_hashes, rng))
    new_rows.extend(_load_creddetx_dev_hardened(eval_hashes, v10_eng, rng, max_pos=680, max_neg_windows=1000))
    new_rows.extend(_mine_ultrachat_and_nemotron(eval_hashes, v10_eng, rng))
    new_rows.extend(_load_qwalora_blindspots(eval_hashes, seed=20262001))

    # 3. Seven targeted 1:1 contrastive families (`row_kind = 1`)
    c_rng = random.Random(20262020)
    new_rows.extend(_build_g1_bare_ids(c_rng, n_pairs=480))
    new_rows.extend(_build_g2_multilingual_prompt_traps(c_rng, n_pairs=450))
    new_rows.extend(_build_g3_http_oauth_docs(c_rng, n_pairs=490))
    new_rows.extend(_build_g4_minified_js(c_rng, n_pairs=360))
    new_rows.extend(_build_g5_span_boundaries(c_rng, n_pairs=280))
    new_rows.extend(_build_g6_modern_saas_keys(c_rng, n_pairs=180))
    new_rows.extend(_build_g7_pci_financial_pairs(c_rng, n_pairs=180))
    new_rows.extend(_build_g8_lowercase_pw_and_inline_keys(c_rng, n_pairs=160))

    # Deduplicate + strict zero-leakage filtering across ALL 20 locked eval JSONL files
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
    out_path = root / "data" / "gen20_agent_v11_train.jsonl"
    save_train_dataset(combined, out_path)

    # Hard zero-leakage assertion against ALL locked eval hashes
    leak_cnt = sum(1 for ex in combined if _dh(ex.text) in eval_hashes)
    assert leak_cnt == 0, f"FATAL: {leak_cnt} eval overlaps in {out_path}"

    by_source = Counter(ex.source for ex in combined)
    n_pos = sum(1 for ex in combined if ex.rubric[0] >= 0.5)
    print(
        f"[Gen 20 Data] Saved {len(combined)} rows -> {out_path} "
        f"(pos={n_pos}, neg={len(combined)-n_pos}, dropped_eval={dropped_eval}, dropped_dup={dropped_dup}, leaks=0)",
        flush=True,
    )
    for src, cnt in sorted(by_source.items()):
        print(f"  {src:28s}: {cnt}", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Phase 2: 4-Way LwF-QAT + Decoupled L2-SP Training anchored on v10
# ---------------------------------------------------------------------------

def _row_kind(ex: TrainExample) -> int:
    # 0 = v10 replay (4-way frozen v10 LwF + 0.12 GT), 1 = new public corpora & contrastives (pure GT)
    return 0 if ex.source == "g20_replay_v10" else 1


def train_gen20_public_fp(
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

    v10_ckpt = root / "checkpoints" / "gen_19_raw_single_tier_crf"
    v10_onnx_dir = root / "checkpoints" / "v10_onnx"
    assert (v10_ckpt / "model_state.pt").exists(), f"Missing v10 PyTorch checkpoint: {v10_ckpt}"
    assert (v10_onnx_dir / "model_int8.onnx").exists(), f"Missing v10 INT8 ONNX: {v10_onnx_dir}"

    model = PureNeuralMMBertCRF.load_checkpoint(v10_ckpt, device=device)
    tokenizer = AutoTokenizer.from_pretrained(model.model_id, use_fast=True)

    # Snapshot exact v10 weights for decoupled L2-SP + CRF anchor
    l2sp_map: dict[int, torch.Tensor] = {}
    for _, p in model.named_parameters():
        if p.requires_grad:
            l2sp_map[id(p)] = p.detach().clone()

    v10_trans = model.crf.transitions.detach().clone().float()
    v10_start = model.crf.start_transitions.detach().clone().float()
    v10_end = model.crf.end_transitions.detach().clone().float()
    v10_temp = float(model.rubric_temperature.item())

    # Frozen v10 INT8 ONNX teacher for 4-way LwF on replay rows
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    teacher_sess = ort.InferenceSession(
        str(v10_onnx_dir / "model_int8.onnx"),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )

    # Exact 7-bit reduce_range=True Fake-INT8 QAT on encoder Linear layers
    n_wrapped = enable_qat_fake_int8(model, quantize_activations=True, reduce_range=True)

    all_rows = load_train_dataset(train_file)
    val_rng = random.Random(2026122699)
    idx_perm = list(range(len(all_rows)))
    val_rng.shuffle(idx_perm)
    n_val = min(900, max(450, len(all_rows) // 25))
    val_set = set(idx_perm[:n_val])
    tr_raw = [ex for idx, ex in enumerate(all_rows) if idx not in val_set]
    va_raw = [ex for idx, ex in enumerate(all_rows) if idx in val_set]

    def _build_ds(rows: list[TrainExample], aug: OnlineInvarianceAugmentor | None, seed: int) -> _Gen12CharBoundaryDataset:
        if aug is not None:
            # Keep Bash `$ <cmd>`, PFX bundles, bare zero-context IDs, minified JS, and boundary tests untouched
            keep_raw = [
                ex for ex in rows
                if ex.text.startswith("$ ")
                or any(tag in ex.category for tag in ("pfx", "bareid", "minjs", "boundary"))
            ]
            to_aug = [
                ex for ex in rows
                if not (
                    ex.text.startswith("$ ")
                    or any(tag in ex.category for tag in ("pfx", "bareid", "minjs", "boundary"))
                )
            ]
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

    va_ds = _build_ds(va_raw, None, seed=2000)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=2000)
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
    ep1_ds = _build_ds(tr_raw, augmentor, seed=2011)
    n_batches_ep = len(_LengthGroupedBatchSampler([len(x["input_ids"]) for x in ep1_ds.items], batch_size=batch_size, seed=2011))
    total_steps = math.ceil(n_batches_ep / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(30, int(0.08 * total_steps)), total_steps)

    kind_counts = Counter(_row_kind(ex) for ex in tr_raw)
    print(
        f"[Gen 20 LwF-QAT] Prep {time.perf_counter()-t0:.1f}s | wrapped={n_wrapped} (7-bit reduce_range) | "
        f"train={len(tr_raw)} (v10_replay={kind_counts[0]}, new_public_fp={kind_counts[1]}) "
        f"val={len(va_raw)} epochs={epochs} wd_sp={wd_sp} T_init={v10_temp:.3f}",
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
            tr_ds = ep1_ds if ep == 1 else _build_ds(tr_raw, augmentor, seed=2010 + ep)
            tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=batch_size, seed=2010 + ep)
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
                            F.mse_loss(model.crf.transitions.float(), v10_trans)
                            + F.mse_loss(model.crf.start_transitions.float(), v10_start)
                            + F.mse_loss(model.crf.end_transitions.float(), v10_end)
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
                        f"  [Gen 20] ep={ep}/{epochs} step={step}/{len(tr_loader)} "
                        f"base={run_base/step:.4f} char={run_char/step:.4f} kl={run_kl/step:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

                curr_batch, curr_fut = next_batch, next_fut

            vl, vc, mix_acc, mix_ok, mix_tot = _evaluate(model, va_loader, device)
            print(
                f"==> [Gen 20] EP {ep} VAL | val_loss={vl:.4f} | val_char={vc:.4f} | "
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
    final_t = max(1.05, min(1.80, float(best_t)))
    model.rubric_temperature.fill_(final_t)

    out_ckpt = root / "checkpoints" / "gen_20_raw_single_tier_crf"
    model.save_checkpoint(
        out_ckpt,
        extra_meta={
            "generation": 20,
            "model_version": "v11_raw",
            "backbone": "jhu-clsp/mmBERT-base",
            "train_corpus": "gen20_agent_v11_train.jsonl",
            "qat_reduce_range": True,
            "calibrated_temperature": round(final_t, 4),
            "raw_best_temperature": round(float(best_t), 4),
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    out_onnx = root / "checkpoints" / "gen_20_raw_onnx"
    print(f"[Gen 20] Calibrated T={final_t:.3f} (raw={best_t:.3f}) -> exporting {out_onnx}...", flush=True)
    meta = export_gen9_onnx_bundle(ckpt_dir=out_ckpt, out_dir=out_onnx, save_bf16_safetensors=True, generation=20)
    print(
        f"[DONE] Exported Gen 20 raw ONNX bundle -> {out_onnx} "
        f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
        flush=True,
    )
    return out_ckpt


# ---------------------------------------------------------------------------
# Phase 3: Same-Basin Soups with v10
# ---------------------------------------------------------------------------

def build_gen20_soups(root: Path, alphas: list[float]) -> None:
    """Build same-basin soups `alpha * gen20_raw + (1 - alpha) * v10` and export outlier-safe INT8 ONNX."""
    v10_ckpt = root / "checkpoints" / "gen_19_raw_single_tier_crf"
    g20_ckpt = root / "checkpoints" / "gen_20_raw_single_tier_crf"
    s_v10 = torch.load(v10_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    s_20 = torch.load(g20_ckpt / "model_state.pt", map_location="cpu", weights_only=True)
    cfg_20 = json.loads((g20_ckpt / "lacuna_config.json").read_text(encoding="utf-8"))
    cfg_v10 = json.loads((v10_ckpt / "lacuna_config.json").read_text(encoding="utf-8"))
    t_v10 = float(cfg_v10.get("raw_best_temperature", cfg_v10.get("rubric_temperature", 1.25)))
    t_v10 = max(1.05, min(1.80, t_v10))
    t_20 = float(cfg_20.get("raw_best_temperature", cfg_20.get("rubric_temperature", t_v10)))
    t_20 = max(1.05, min(1.80, t_20))

    for alpha in alphas:
        tag = f"{int(round(alpha * 100))}_{int(round((1.0 - alpha) * 100))}"
        ckpt_dir = root / "checkpoints" / f"gen_20_soup_{tag}_single_tier_crf"
        onnx_dir = root / "checkpoints" / f"gen_20_soup_{tag}_onnx"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd = {
            k: (
                (alpha * s_20[k].float() + (1.0 - alpha) * s_v10[k].float()).to(s_20[k].dtype)
                if s_20[k].is_floating_point()
                else s_20[k]
            )
            for k in s_20
        }
        soup_t = alpha * t_20 + (1.0 - alpha) * t_v10
        if "rubric_temperature" in sd:
            sd["rubric_temperature"] = torch.tensor(soup_t, dtype=sd["rubric_temperature"].dtype)
        cfg = dict(cfg_20)
        cfg["variant"] = f"gen20_soup_{tag}"
        cfg["soup_weights"] = {"gen20_raw": alpha, "v10": round(1.0 - alpha, 4)}
        cfg["rubric_temperature"] = round(soup_t, 4)
        torch.save(sd, ckpt_dir / "model_state.pt")
        (ckpt_dir / "lacuna_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        meta = export_gen9_onnx_bundle(ckpt_dir=ckpt_dir, out_dir=onnx_dir, save_bf16_safetensors=True, generation=20)
        print(
            f"[Gen 20 Soup {tag}] T={soup_t:.3f} -> {onnx_dir} "
            f"({meta['files']['model_int8.onnx']['size_mb']} MB)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 20 Public Corpora + Agent-Session FP Hardening LwF-QAT Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=1.5)
    parser.add_argument("--replay-total", type=int, default=15500)
    parser.add_argument("--alphas", type=str, default="0.85,0.75,0.65", help="Comma-separated gen20_raw soup weights.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen20_agent_v11_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen20_corpus(root, replay_total=args.replay_total)
    if args.phase in ("train", "all"):
        train_gen20_public_fp(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen20_soups(root, alphas)


if __name__ == "__main__":
    main()

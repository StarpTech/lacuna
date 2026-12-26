"""Shared training, zero-leakage, byte-boundary, and LwF-QAT utilities for Lacuna.

Core data/hash/language utilities have zero PyTorch imports so CLI and benchmark tools
can import them in zero-PyTorch environments. PyTorch-dependent helpers import `torch`
lazily inside their call sites.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import string
from collections import Counter
from pathlib import Path
from typing import Any

from lacuna.taxonomy import BIO_LABEL2ID, PolicyConfig
from training.synthetic_webdev import TrainExample, TrainSpan

_ALNUM = string.ascii_letters + string.digits

# Recommended minimum non-English share across a training corpus to prevent English-heavy
# negative additions from shifting mmBERT-base's shared cross-lingual decision boundary.
MIN_RECOMMENDED_NON_EN_RATIO = 0.25

# CredDetX upstream label -> Lacuna 10-class taxonomy map
CDX_LABEL_MAP: dict[str, str] = {
    "PASSWORD": "GENERIC_PASSWORD_SECRET",
    "ACCESS_TOKEN": "DEV_CICD_TOKEN",
    "API_KEY": "AI_API_KEY",
    "PRIVATE_KEY": "PRIVATE_KEY_MATERIAL",
    "DATABASE_CREDENTIAL": "DB_CONNECTION_URI",
    "GENERIC_SECRET": "GENERIC_PASSWORD_SECRET",
    "JWT_TOKEN": "AUTH_BEARER_JWT",
    "WEBHOOK_SECRET": "SIGNING_APP_SECRET",
    "ENCRYPTION_KEY": "SIGNING_APP_SECRET",
    "CERTIFICATE_SECRET": "PRIVATE_KEY_MATERIAL",
    "SESSION_SECRET": "SIGNING_APP_SECRET",
    "CLOUD_CREDENTIAL": "CLOUD_KEY",
}

# Exact unseen OOD probes locked out of training so post-training OOD evaluation stays 100% blind.
LOCKED_OOD_PROBES: tuple[str, ...] = (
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

# Blind shell/tool-matrix probe literals locked out of training so tool evaluation stays 100% unseen.
BLIND_TOOL_PROBE_LOCKOUTS: tuple[str, ...] = (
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


def doc_hash(text: str) -> str:
    """Canonical SHA-256 hash of trimmed text used for strict zero-leakage filtering."""
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def load_all_eval_hashes(root: Path) -> set[str]:
    """Load SHA-256 hashes from every `eval/*.jsonl` (including context-prefixed rows) + CredDetX test lock."""
    hashes: set[str] = set()
    eval_dir = root / "eval"
    if eval_dir.exists():
        for p in sorted(eval_dir.glob("*.jsonl")):
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    for key in ("text", "prompt"):
                        txt = rec.get(key)
                        if isinstance(txt, str) and txt.strip():
                            hashes.add(doc_hash(txt))
                    ctx = rec.get("context")
                    txt = str(rec.get("text", ""))
                    if isinstance(ctx, str) and ctx.strip() and txt:
                        hashes.add(doc_hash(f"{ctx.strip()}\n{txt}"))
        cdx_lock = eval_dir / "creddetx_test_lock_hashes.txt"
        if cdx_lock.exists():
            hashes |= {ln.strip() for ln in cdx_lock.read_text(encoding="utf-8").splitlines() if ln.strip()}
    return hashes


def has_forbidden_probe(text: str) -> bool:
    """Return True if `text` contains any locked blind OOD or tool-matrix probe literal."""
    return any(p in text for p in LOCKED_OOD_PROBES) or any(p in text for p in BLIND_TOOL_PROBE_LOCKOUTS)


def summarize_corpus_languages(
    train_file: Path,
    min_non_en_ratio: float = MIN_RECOMMENDED_NON_EN_RATIO,
) -> dict[str, Any]:
    """Summarize English vs. non-English balance across a JSONL training corpus."""
    counts: Counter[str] = Counter()
    total = 0
    with train_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            lang = str(rec.get("language") or "unknown").strip().lower() or "unknown"
            counts[lang] += 1
            total += 1
    en_count = counts.get("en", 0)
    non_en_count = sum(v for k, v in counts.items() if k not in ("en", "unknown"))
    non_en_ratio = (non_en_count / total) if total > 0 else 0.0
    return {
        "total": total,
        "en_count": en_count,
        "non_en_count": non_en_count,
        "non_en_ratio": non_en_ratio,
        "below_recommended_floor": total > 0 and non_en_ratio < min_non_en_ratio,
        "min_non_en_ratio": min_non_en_ratio,
        "by_lang": dict(counts.most_common()),
    }


def audit_corpus_stats(
    train_file: Path,
    min_non_en_ratio: float = MIN_RECOMMENDED_NON_EN_RATIO,
) -> dict[str, Any]:
    """Audit polarity, language mix, length distribution, multi-KB share, and 10-class span balance."""
    lang_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    length_buckets: Counter[str] = Counter()
    lengths: list[int] = []
    pos_count = 0
    neg_count = 0
    multi_window_count = 0

    with train_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = str(rec.get("text", ""))
            n_ch = len(txt)
            lengths.append(n_ch)
            if n_ch < 256:
                length_buckets["<256"] += 1
            elif n_ch < 1024:
                length_buckets["256-1023"] += 1
            elif n_ch < 4096:
                length_buckets["1024-4095"] += 1
            else:
                length_buckets["4096+"] += 1
            if n_ch >= 1500:
                multi_window_count += 1

            lang = str(rec.get("language") or "unknown").strip().lower() or "unknown"
            lang_counts[lang] += 1

            src = str(rec.get("source") or rec.get("category") or "unknown").split(":")[0]
            source_counts[src] += 1

            spans = rec.get("spans") or []
            rub = rec.get("rubric") or []
            is_pos = bool(spans) or (len(rub) > 0 and int(rub[0]) == 1)
            if is_pos:
                pos_count += 1
            else:
                neg_count += 1
            for sp in spans:
                lbl = str(sp.get("label") or "UNKNOWN")
                label_counts[lbl] += 1

    total = pos_count + neg_count
    lengths.sort()
    p50 = lengths[len(lengths) // 2] if lengths else 0
    p90 = lengths[int(0.90 * (len(lengths) - 1))] if lengths else 0
    max_len = lengths[-1] if lengths else 0

    en_count = lang_counts.get("en", 0)
    non_en_count = sum(v for k, v in lang_counts.items() if k not in ("en", "unknown"))
    non_en_ratio = (non_en_count / total) if total > 0 else 0.0

    return {
        "total": total,
        "pos_count": pos_count,
        "neg_count": neg_count,
        "pos_ratio": (pos_count / total) if total > 0 else 0.0,
        "en_count": en_count,
        "non_en_count": non_en_count,
        "non_en_ratio": non_en_ratio,
        "below_recommended_floor": total > 0 and non_en_ratio < min_non_en_ratio,
        "min_non_en_ratio": min_non_en_ratio,
        "by_lang": dict(lang_counts.most_common()),
        "length_chars": {
            "p50": p50,
            "p90": p90,
            "max": max_len,
            "multi_window_count": multi_window_count,
            "multi_window_ratio": (multi_window_count / total) if total > 0 else 0.0,
            "buckets": {
                "<256": length_buckets["<256"],
                "256-1023": length_buckets["256-1023"],
                "1024-4095": length_buckets["1024-4095"],
                "4096+": length_buckets["4096+"],
            },
        },
        "span_labels": dict(label_counts.most_common()),
        "top_sources": dict(source_counts.most_common(15)),
    }


def crop_long_doc_around_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    max_chars: int = 1800,
) -> tuple[str, list[tuple[int, int, str]]]:
    """Crop multi-KB docs cleanly on line boundaries so all secret spans fit inside training length."""
    if len(text) <= max_chars:
        return text, spans
    if not spans:
        cut = text.rfind("\n", max_chars // 2, max_chars)
        end = cut if cut > 0 else max_chars
        return text[:end], []

    first_s = min(s for s, _, _ in spans)
    last_e = max(e for _, e, _ in spans)
    if last_e - first_s <= max_chars - 200:
        pad = (max_chars - (last_e - first_s)) // 2
        w_start = max(0, first_s - pad)
        w_end = min(len(text), w_start + max_chars)
        w_start = max(0, w_end - max_chars)
    else:
        w_start = max(0, first_s - 180)
        w_end = min(len(text), w_start + max_chars)

    if w_start > 0:
        nl = text.find("\n", w_start, min(first_s, w_start + 120))
        if nl != -1 and nl + 1 <= first_s:
            w_start = nl + 1
    if w_end < len(text):
        nl = text.rfind("\n", max(w_start + 200, w_end - 120), w_end)
        if nl != -1 and nl >= min(last_e, w_end):
            w_end = nl

    cropped = text[w_start:w_end]
    shifted = [
        (s - w_start, e - w_start, lbl)
        for s, e, lbl in spans
        if w_start <= s < e <= w_end
    ]
    return cropped, shifted


def rand_sym_secret(rng: random.Random) -> str:
    """Generate diverse symbol-leading & punctuation-rich synthetic secrets (with and without digits)."""
    lead = rng.choice(["!", "@", "#", "$", "%", "^", "&", "*", "~", "+", "?"])
    kind = rng.random()
    if kind < 0.35:
        p1 = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(2, 4)))
        op = rng.choice(["&&", "||", "!#", "&$", "%%", "@@"])
        chunk = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 5)))
        tail = (
            chunk + chunk[: rng.randint(2, len(chunk))]
            if rng.random() < 0.5
            else "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(5, 8)))
        )
        return f"{lead}{p1}{op}{tail}"
    if kind < 0.70:
        mid_sym = rng.choice(["&&", "!$", "#@", "%&", "*", "$", "!"])
        a = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(3, 6)))
        b = "".join(rng.choice(_ALNUM) for _ in range(rng.randint(4, 8)))
        return f"{lead}{a}{mid_sym}{b}"
    body = "".join(rng.choice(_ALNUM + "!@#$%&*") for _ in range(rng.randint(8, 16)))
    return f"{lead}{body}"


def rand_casual_secret(rng: random.Random) -> str:
    """Generate realistic human-chosen synthetic passwords/passphrases for contrastive training."""
    r = rng.random()
    if r < 0.32:
        return rand_sym_secret(rng)
    if r < 0.48:
        words = (
            "muffin", "walnut", "pebble", "cinder", "clover", "cobalt",
            "badger", "velvet", "quartz", "timber", "lantern", "zephyr",
        )
        return f"{rng.choice(words)}{rng.randint(2, 999)}"
    if r < 0.74:
        w1 = rng.choice((
            "velvet", "quartz", "copper", "falcon", "canyon", "harbor", "glacier", "orbit",
            "timber", "nebula", "cedar", "badger", "pebble", "summit", "lantern", "zephyr",
        ))
        w2 = rng.choice((
            "river", "spark", "ridge", "meadow", "storm",
            "anchor", "beacon", "prism", "spire", "brook",
        ))
        sep = rng.choice(["-", "_", "."])
        num = str(rng.randint(100, 9999))
        sym = rng.choice(["!", "#", "$", "@", "&", "&&"])
        return f"{w1}{sep}{w2}{sep}{num}{sym}"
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


class LengthGroupedBatchSampler:
    """Group similar-length prompts into mini-batches (then shuffle batch order) for 3-4x faster training."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.randint(-12, 12))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def build_token_char_targets(
    text: str,
    offsets: list[tuple[int, int]],
    spans: tuple[TrainSpan, ...],
    max_chars: int = 16,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute exact per-byte ground-truth binary targets & valid-byte masks matching `build_token_char_ids`."""
    n_txt = len(text)
    char_to_byte = [0] * (n_txt + 1)
    b_pos = 0
    for ci, ch in enumerate(text):
        b_pos += len(ch.encode("utf-8", errors="replace"))
        char_to_byte[ci + 1] = b_pos

    span_bytes = [
        (char_to_byte[sp.start], char_to_byte[sp.end])
        for sp in spans
        if 0 <= sp.start < sp.end <= n_txt
    ]

    half = max_chars // 2
    tail_n = max_chars - half
    targets: list[list[float]] = []
    masks: list[list[float]] = []

    for s, e in offsets:
        t_row = [0.0] * max_chars
        m_row = [0.0] * max_chars
        if e > s and 0 <= s < n_txt:
            ee = min(e, n_txt)
            tb_s = char_to_byte[s]
            tb_e = char_to_byte[ee]
            nb = tb_e - tb_s
            if nb <= max_chars:
                for j in range(nb):
                    doc_b = tb_s + j
                    m_row[j] = 1.0
                    if span_bytes and any(sb <= doc_b < se for sb, se in span_bytes):
                        t_row[j] = 1.0
            else:
                for j in range(half):
                    doc_b = tb_s + j
                    m_row[j] = 1.0
                    if span_bytes and any(sb <= doc_b < se for sb, se in span_bytes):
                        t_row[j] = 1.0
                tail_start = tb_e - tail_n
                for j in range(tail_n):
                    doc_b = tail_start + j
                    m_row[half + j] = 1.0
                    if span_bytes and any(sb <= doc_b < se for sb, se in span_bytes):
                        t_row[half + j] = 1.0
        targets.append(t_row)
        masks.append(m_row)
    return targets, masks


class CharBoundaryDataset:
    """Map-style dataset yielding BIO, rubric, and exact UTF-8 per-byte boundary training targets."""

    def __init__(
        self,
        examples: list[TrainExample],
        tokenizer: Any,
        max_length: int = 768,
        max_chars: int = 16,
    ) -> None:
        from lacuna.crf_model import build_token_char_ids

        self.items: list[dict[str, Any]] = []
        for ex in examples:
            enc = tokenizer(
                ex.text,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
                add_special_tokens=True,
            )
            offsets = enc["offset_mapping"]
            bio = [-100] * len(offsets)
            for idx_t, (s, e) in enumerate(offsets):
                if s == e:
                    continue
                bio[idx_t] = BIO_LABEL2ID["O"]
                for sp in ex.spans:
                    if e > sp.start and s < sp.end:
                        is_begin = s <= sp.start or (
                            idx_t > 0
                            and bio[idx_t - 1]
                            not in (BIO_LABEL2ID[f"B-{sp.label}"], BIO_LABEL2ID[f"I-{sp.label}"])
                        )
                        bio[idx_t] = BIO_LABEL2ID[f"B-{sp.label}" if is_begin else f"I-{sp.label}"]
                        break
            c_ids = build_token_char_ids(ex.text, offsets, max_chars=max_chars)
            c_tgt, c_msk = build_token_char_targets(ex.text, offsets, ex.spans, max_chars=max_chars)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "bio_targets": bio,
                    "rubric_targets": list(ex.rubric),
                    "char_ids": c_ids,
                    "char_targets": c_tgt,
                    "char_masks": c_msk,
                    "is_new": ex.source.startswith("gen12_"),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_char_boundary_collate(pad_id: int, max_chars: int = 16):
    """Build a dynamic-padding collate function for `CharBoundaryDataset`."""
    import torch

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        b_size = len(batch)
        ids = torch.full((b_size, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((b_size, max_len), dtype=torch.long)
        bio = torch.full((b_size, max_len), -100, dtype=torch.long)
        rub = torch.zeros((b_size, 4), dtype=torch.float32)
        cids = torch.full((b_size, max_len, max_chars), 256, dtype=torch.long)
        ctgt = torch.zeros((b_size, max_len, max_chars), dtype=torch.float32)
        cmsk = torch.zeros((b_size, max_len, max_chars), dtype=torch.float32)
        is_new = torch.zeros((b_size,), dtype=torch.bool)
        for i, item in enumerate(batch):
            ln = len(item["input_ids"])
            ids[i, :ln] = torch.tensor(item["input_ids"], dtype=torch.long)
            mask[i, :ln] = torch.tensor(item["attention_mask"], dtype=torch.long)
            bio[i, :ln] = torch.tensor(item["bio_targets"], dtype=torch.long)
            rub[i] = torch.tensor(item["rubric_targets"], dtype=torch.float32)
            cids[i, :ln] = torch.tensor(item["char_ids"], dtype=torch.long)
            ctgt[i, :ln] = torch.tensor(item["char_targets"], dtype=torch.float32)
            cmsk[i, :ln] = torch.tensor(item["char_masks"], dtype=torch.float32)
            is_new[i] = bool(item["is_new"])
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "bio_targets": bio,
            "rubric_targets": rub,
            "char_ids": cids,
            "char_targets": ctgt,
            "char_masks": cmsk,
            "is_new": is_new,
        }

    return collate


def compute_char_boundary_loss(
    char_logits: Any,
    char_targets: Any,
    char_masks: Any,
    bio_targets: Any,
) -> Any:
    """Boundary-focused per-byte BCE loss weighting fused BPE edge tokens (`8x`) and adjacent delimiters (`4x`)."""
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(char_logits.float(), char_targets.float(), reduction="none")
    valid_cnt = char_masks.sum(dim=-1)
    pos_cnt = (char_targets * char_masks).sum(dim=-1)
    is_mixed = (pos_cnt > 0.5) & (pos_cnt < (valid_cnt - 0.5))

    is_sec = bio_targets > 0
    left_sec = F.pad(is_sec[:, :-1], (1, 0), value=False)
    right_sec = F.pad(is_sec[:, 1:], (0, 1), value=False)
    is_adj_delim = (bio_targets == 0) & (left_sec | right_sec)

    tok_w = torch.full_like(valid_cnt, 0.5)
    tok_w = torch.where(is_sec, torch.full_like(tok_w, 2.0), tok_w)
    tok_w = torch.where(is_adj_delim, torch.full_like(tok_w, 4.0), tok_w)
    tok_w = torch.where(is_mixed, torch.full_like(tok_w, 8.0), tok_w)

    weights = char_masks * tok_w.unsqueeze(-1)
    denom = weights.sum().clamp(min=1.0)
    return (bce * weights).sum() / denom


def calibrate_temperature(logits: Any, targets: Any) -> float:
    """Grid-search scalar rubric temperature `T in [0.5, 3.0]` minimizing validation binary cross-entropy."""
    import torch.nn.functional as F

    best_t, best_nll = 1.0, float("inf")
    for ts in range(5, 31):
        tv = ts / 10.0
        nll = F.binary_cross_entropy_with_logits(logits / tv, targets).item()
        if nll < best_nll:
            best_nll, best_t = nll, tv
    return best_t


def split_microbatches(batch: dict[str, Any], max_tok_budget: int = 4096) -> list[dict[str, Any]]:
    """Split a padded mini-batch into micro-batches bounded by `max_tok_budget` tokens."""
    b_size, seq_len = batch["input_ids"].shape
    if b_size * seq_len <= max_tok_budget or b_size <= 2:
        return [batch]
    chunks: list[dict[str, Any]] = []
    step = max(2, max_tok_budget // max(1, seq_len))
    for i in range(0, b_size, step):
        chunks.append({k: (v[i : i + step] if v is not None else None) for k, v in batch.items()})
    return chunks


def evaluate_char_boundary_model(
    model: Any,
    va_loader: Any,
    device: Any,
) -> tuple[float, float, float, int, int]:
    """Evaluate CRF + rubric loss, byte-boundary loss, and mixed-token byte accuracy on a validation loader."""
    import torch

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
            vc = compute_char_boundary_loss(c_logits, c_tgt, c_msk, bio_y)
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


def eval_pure_engine(engine: Any, examples: list[Any], name: str) -> tuple[Any, float]:
    """Benchmark a PyTorch `PureNeuralCascadeEngine` on a list of `GoldExample` items."""
    from eval.metrics import evaluate_predictions

    engine.total_scans = 0
    engine.tier2_escalations = 0
    policy = PolicyConfig()
    for ex in examples[:3]:
        _ = engine.scan(ex.text, policy)
    engine.total_scans = 0
    engine.tier2_escalations = 0

    pred_flags, pred_spans, lats = [], [], []
    for ex in examples:
        dec = engine.scan(ex.text, policy)
        pred_flags.append(dec.action != "allow")
        pred_spans.append(dec.spans)
        lats.append(dec.latency_ms)
    return evaluate_predictions(name, examples, pred_flags, pred_spans, lats), engine.escalation_rate

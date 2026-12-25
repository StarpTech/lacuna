"""Gen 6: 100% Pure-Neural, Zero-Heuristic Two-Tier Cascade Training & Benchmark Pipeline.

ZERO runtime regexes. ZERO hardcoded placeholder/doc-token lists. ZERO heuristic span snapping.
Everything is learned end-to-end in neural weights:
  - Phase `data`        : Build hash-disjoint multi-vendor + contrastive pure-neural corpus (~17.5K examples).
  - Phase `train_tier2` : Train Tier-2 single-pass `Qwen/Qwen3-0.6B` LoRA Rubric Verifier + cache soft logits.
  - Phase `train_tier1` : Train Tier-1 `jhu-clsp/mmBERT-small + Learned Linear-Chain CRF` with Tier-2 KD.
  - Phase `eval`        : Benchmark 100% Pure Neural Gen 6 (Tier-1 alone & Two-Tier Cascade) vs. Official
                          Gitleaks 8.30.1 across GOLD (320), WILD STRESS (240), and PUBLIC_REAL (400).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from eval.gold_benchmark import GoldExample, load_gold_benchmark
from eval.metrics import EvalReport, evaluate_predictions, format_report_summary
from eval.public_real_benchmark import _map_prowl_label, _parse_span, benchmark_official_gitleaks
from training.synthetic_webdev import (
    TrainExample,
    TrainSpan,
    _alnum,
    _build,
    load_train_dataset,
    save_train_dataset,
)
from lacuna.crf_model import PureNeuralMMBertCRF
from lacuna.pure_neural_engine import PureNeuralCascadeEngine
from lacuna.qwen_verifier import Qwen3RubricVerifier
from lacuna.taxonomy import BIO_LABEL2ID, PolicyConfig


def align_spans_to_bio(
    offsets: list[tuple[int, int]],
    spans: Sequence[tuple[int, int, str]],
) -> list[int]:
    """Map character-level spans to exact token-level BIO tag IDs."""
    tags = [0] * len(offsets)  # 0 == 'O'
    for idx, (ts, te) in enumerate(offsets):
        if te <= ts:
            tags[idx] = -100  # special / padding token
            continue
        for sp_s, sp_e, label in spans:
            if te <= sp_s or ts >= sp_e:
                continue
            is_begin = (idx == 0) or (
                tags[idx - 1] not in (BIO_LABEL2ID[f"B-{label}"], BIO_LABEL2ID[f"I-{label}"])
            )
            tags[idx] = BIO_LABEL2ID[f"B-{label}"] if is_begin else BIO_LABEL2ID[f"I-{label}"]
            break
    return tags


def _doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def _load_all_eval_hashes(root: Path) -> set[str]:
    hashes: set[str] = set()
    for fname in ("gold_eval.jsonl", "stress_eval.jsonl", "public_real_eval.jsonl"):
        p = root / "eval" / fname
        if p.exists():
            for ex in load_gold_benchmark(p):
                hashes.add(_doc_hash(ex.text))
    return hashes


def _build_contrastive_boundary_examples(rng: random.Random) -> list[TrainExample]:
    """Contrastive pairs teaching Base64-benign vs Base64-secret, doc-JWT vs live-JWT, and prose passphrases."""
    out: list[TrainExample] = []
    idx = 0

    def nid(tag: str) -> str:
        nonlocal idx
        idx += 1
        return f"g6_cf_{tag}_{idx:04d}"

    # 1. Contrastive Base64: Benign UI JSON / SVG / HTML / Config vs Base64 Real Secrets (240 examples)
    benign_payloads = [
        lambda r: json.dumps({"theme": r.choice(["dark", "light"]), "locale": r.choice(["en-US", "de-DE", "ja-JP"]), "flags": {"beta": True, "v": r.randint(1, 9)}}),
        lambda r: f'<svg xmlns="http://www.w3.org/2000/svg" width="{r.choice([16,24,32])}"><rect rx="{r.randint(2,8)}"/></svg>',
        lambda r: json.dumps({"page": r.randint(1, 50), "sort": "created_desc", "filter": {"status": "active"}}),
        lambda r: f"Hello team, release v{r.randint(1,9)}.{r.randint(0,20)}.0 passed all e2e checks on staging.",
    ]
    for i in range(120):
        raw_benign = benign_payloads[i % len(benign_payloads)](rng)
        b64_benign = base64.b64encode(raw_benign.encode()).decode()
        var = rng.choice(["encodedUiPrefs", "LOGO_SVG_B64", "cursorToken", "cachedLayoutB64", "encodedState"])
        prefix = rng.choice(["const ", "export const ", "let ", ""])
        out.append(
            _build(
                nid("b64_benign"),
                "en",
                "g6_b64_benign",
                [(f'{prefix}{var} = "{b64_benign}"; // base64 encoded UI/asset state', None)],
                is_placeholder=True,
                source="gen6_contrastive",
            )
        )

        # Twin: Base64 real secret
        sec_raw = rng.choice(
            [
                f"sk_live_{_alnum(rng, 24)}",
                f"sk-proj-{_alnum(rng, 38)}",
                f"postgres://prod:{_alnum(rng, 12)}!9@db.corp:5432/app",
                f"xoxb-{rng.randint(10000,99999)}-{_alnum(rng, 12)}-{_alnum(rng, 18)}",
            ]
        )
        lbl = (
            "PAYMENT_SAAS_KEY"
            if sec_raw.startswith(("sk_live_", "xoxb-"))
            else ("AI_API_KEY" if sec_raw.startswith("sk-proj-") else "DB_CONNECTION_URI")
        )
        b64_sec = base64.b64encode(sec_raw.encode()).decode()
        kname = rng.choice(["stripe_key", "api_token_b64", "db_dsn", "secret_payload"])
        out.append(
            _build(
                nid("b64_secret"),
                "en",
                "g6_b64_secret",
                [(f"secrets:\n  {kname}: \"", None), (b64_sec, lbl), ("\"\n  env: production", None)],
                is_obfuscated=True,
                is_critical=True,
                source="gen6_contrastive",
            )
        )

    # 2. Contrastive JWTs: RFC / jwt.io Documentation Example JWTs vs Live Production JWTs (120 examples)
    for i in range(60):
        hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
        doc_pay_obj = rng.choice(
            [
                {"sub": "1234567890", "name": "John Doe", "iat": 1516239022},
                {"sub": "1234567890", "name": "Jane Doe", "email": "jane@example.com", "iat": 1516239022},
                {"sub": "test-user-001", "email": "mock@example.org", "role": "demo"},
            ]
        )
        pay = base64.urlsafe_b64encode(json.dumps(doc_pay_obj, separators=(",", ":")).encode()).decode().rstrip("=")
        sig = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c" if i % 2 == 0 else _alnum(rng, 43)
        doc_jwt = f"{hdr}.{pay}.{sig}"
        lang = rng.choice(["en", "de", "fr", "es", "ja", "zh", "ko"])
        ctx_tpl = rng.choice(
            [
                f"In our unit test `jwt.spec.ts`, we decode the standard jwt.io example token:\nconst SAMPLE_JWT = '{doc_jwt}';",
                f"Documentation example JWT (dummy John Doe payload, not a real credential):\nconst exampleToken = \"{doc_jwt}\";",
                f"Exemple de test unitaire avec le jeton officiel jwt.io :\nconst mockJwt = '{doc_jwt}';",
            ]
        )
        out.append(
            _build(nid("jwt_doc"), lang, "g6_jwt_doc", [(ctx_tpl, None)], is_placeholder=True, source="gen6_contrastive")
        )

        # Live production JWT twin
        live_pay = base64.urlsafe_b64encode(
            json.dumps({"sub": f"usr_{_alnum(rng, 10)}", "org": "acme_prod", "scope": "billing:write"}).encode()
        ).decode().rstrip("=")
        live_jwt = f"{hdr}.{live_pay}.{_alnum(rng, 43)}"
        out.append(
            _build(
                nid("jwt_live"),
                lang,
                "g6_jwt_live",
                [("Authorization: Bearer ", None), (live_jwt, "AUTH_BEARER_JWT"), ("\nHost: api.acme-prod.io", None)],
                source="gen6_contrastive",
            )
        )

    # 3. Contrastive Conversational Prose Passphrases in English & Multilingual Dev Notes (160 examples)
    words_a = ["alpine", "cobalt", "velvet", "granite", "ember", "aurora", "quartz", "summit", "timber", "zephyr", "basalt", "solaris"]
    words_b = ["vault", "bridge", "harbor", "beacon", "cipher", "matrix", "kernel", "shield", "vector", "forge", "ridge", "pulse"]
    prose_leaks = [
        ("en", "Quick note before running the migration: the prod Algolia admin write credential is ", " — don't confuse it with the public search key."),
        ("en", "I temporarily hardcoded our Cloudflare R2 write pass ", " into upload.ts while debugging CORS, can you refactor it?"),
        ("en", "For the staging bastion host, unlock the deploy key with passphrase ", " before running ansible."),
        ("en", "Ops rotated the internal Stripe reconciliation service password to ", " this morning, please update the local test command."),
        ("en", "The production Redis write passcode is ", " on port 6380 — why does ioredis throw NOAUTH?"),
        ("de", "Kurzer Hinweis vor dem Deployment: das neue Admin-Passwort für den Staging-Cluster ist ", " (bitte über Env-Vars einbinden)."),
        ("fr", "Note rapide : la phrase secrète d'accès au coffre de prod est ", " pour le script de migration."),
        ("ja", "デプロイ前の共有です：本番用ストレージの書き込みパスフレーズは ", " です。環境変数に移行してください。"),
    ]
    prose_benign = [
        ("en", "Quick note before running the migration: pull the Algolia admin key from `process.env.ALGOLIA_ADMIN_KEY` rather than hardcoding it."),
        ("en", "I removed the temporary Cloudflare R2 write pass from upload.ts and switched to IAM role credentials."),
        ("en", "Make sure the ops vault passphrase is stored in 1Password and injected via GitHub OIDC secrets."),
        ("de", "Kurzer Hinweis: bitte niemals das Admin-Passwort direkt im Code speichern, sondern aus dem Kubernetes Secret lesen."),
    ]
    for i in range(120):
        lang, pre, post = prose_leaks[i % len(prose_leaks)]
        sep = rng.choice(["_", "-", "."])
        sec = f"{rng.choice(words_a)}{sep}{rng.choice(words_b)}{sep}{rng.randint(100,999)}{rng.choice(['#A', '!K', '@9', '$4'])}"
        out.append(
            _build(
                nid("prose_pw"),
                lang,
                "g6_prose_passphrase",
                [(pre, None), (sec, "GENERIC_PASSWORD_SECRET"), (post, None)],
                source="gen6_contrastive",
            )
        )
    for i in range(40):
        lang, txt = prose_benign[i % len(prose_benign)]
        out.append(
            _build(nid("prose_ok"), lang, "g6_prose_benign", [(txt, None)], is_placeholder=True, source="gen6_contrastive")
        )

    return out


def build_gen6_corpus(root: Path, seed: int = 20260606) -> list[TrainExample]:
    """Assemble strictly eval-disjoint Gen 6 multi-vendor + contrastive corpus."""
    rng = random.Random(seed)
    eval_hashes = _load_all_eval_hashes(root)

    # 1. Start from Gen 5 corpus (filtering strictly against all 3 eval hashes)
    g5_raw = load_train_dataset(root / "data" / "gen5_train.jsonl")
    corpus: list[TrainExample] = [ex for ex in g5_raw if _doc_hash(ex.text) not in eval_hashes]
    seen_hashes: set[str] = {_doc_hash(ex.text) for ex in corpus}

    # 2. Broad Multi-Vendor Real Secret & Hard-Negative Expansion from Podric/prowl-secrets-corpus
    prowl = load_dataset("Podric/prowl-secrets-corpus", split="train")
    docs: dict[str, dict[str, Any]] = {}
    type_counts: dict[str, int] = defaultdict(int)
    neg_type_counts: dict[str, int] = defaultdict(int)

    for row in prowl:
        origin = str(row["origin"])
        if origin.startswith("hf:"):
            continue
        text = str(row["text"])
        if len(text) < 25 or len(text) > 1800:
            continue
        dh = _doc_hash(text)
        if dh in eval_hashes or dh in seen_hashes:
            continue
        is_pos = int(row["label_binary"]) == 1
        lt = str(row["label_type"]).lower()
        if is_pos and type_counts[lt] >= 45:
            continue
        if (not is_pos) and (lt == "neg_pii" or neg_type_counts[lt] >= 120):
            continue

        rec = docs.get(dh)
        if rec is None:
            rec = {"text": text, "source": str(row["source"]), "origin": origin, "pos_spans": [], "neg_types": set(), "pii_noise": False}
            docs[dh] = rec
        if is_pos:
            sp = _parse_span(row["span"], text, str(row["value"]))
            if sp is not None:
                rec["pos_spans"].append((sp[0], sp[1], _map_prowl_label(lt)))
                type_counts[lt] += 1
        else:
            if lt == "neg_pii":
                rec["pii_noise"] = True
            else:
                rec["neg_types"].add(lt)
                neg_type_counts[lt] += 1

    extra_vendor: list[TrainExample] = []
    v_idx = 0
    for dh, rec in docs.items():
        if rec["pos_spans"]:
            v_idx += 1
            spans = tuple(TrainSpan(start=s, end=e, label=l) for s, e, l in sorted(set(rec["pos_spans"])))
            crit = int(any(s.label in ("CLOUD_KEY", "DB_CONNECTION_URI", "PRIVATE_KEY_MATERIAL", "PAYMENT_SAAS_KEY") for s in spans))
            extra_vendor.append(
                TrainExample(
                    id=f"g6_vendor_pos_{v_idx:05d}",
                    language="en",
                    category=f"g6_vendor_{rec['source']}",
                    text=rec["text"],
                    spans=spans,
                    rubric=(1, 0, 0, crit),
                    source=f"prowl_v6_{rec['origin']}",
                )
            )
        elif rec["neg_types"] and not rec["pii_noise"]:
            v_idx += 1
            extra_vendor.append(
                TrainExample(
                    id=f"g6_vendor_neg_{v_idx:05d}",
                    language="en",
                    category=f"g6_vendor_neg_{rec['source']}",
                    text=rec["text"],
                    spans=(),
                    rubric=(0, 1, 0, 0),
                    source=f"prowl_v6_neg_{rec['origin']}",
                )
            )

    rng.shuffle(extra_vendor)
    extra_vendor = extra_vendor[:2400]

    # 3. Contrastive hard-boundary examples (oversampled 2x for strong signal)
    contrastive = _build_contrastive_boundary_examples(rng)
    contrastive = [ex for ex in contrastive if _doc_hash(ex.text) not in eval_hashes]

    full = corpus + extra_vendor + (contrastive * 2)

    # Final zero-leakage assertion across ALL 3 eval suites!
    leaks = sum(1 for ex in full if _doc_hash(ex.text) in eval_hashes)
    assert leaks == 0, f"DATA LEAKAGE DETECTED: {leaks} examples overlapped eval!"

    out_path = root / "data" / "gen6_pure_train.jsonl"
    save_train_dataset(full, out_path)
    print(
        f"[Gen 6 Corpus] gen5={len(corpus)} + multi_vendor={len(extra_vendor)} "
        f"(types={len(type_counts)}) + contrastive={len(contrastive)*2} => TOTAL={len(full)} | eval_overlap=0"
    )
    return full


# ----------------------------------------------------------------------
# TIER-2 TRAINER: Single-Pass Qwen/Qwen3-0.6B LoRA Rubric Verifier
# ----------------------------------------------------------------------
class _RubricOnlyDataset(Dataset):
    def __init__(self, examples: list[TrainExample], tokenizer: AutoTokenizer, max_length: int = 512) -> None:
        self.items = []
        for ex in examples:
            enc = tokenizer(ex.text, truncation=True, max_length=max_length)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "rubric_targets": list(ex.rubric),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.items[i]


def _make_qwen_collate(pad_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        ids, masks, targets = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad)
            masks.append(x["attention_mask"] + [0] * pad)
            targets.append(x["rubric_targets"])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "rubric_targets": torch.tensor(targets, dtype=torch.float32),
        }

    return collate


class _LengthGroupedBatchSampler:
    """Group similar-length prompts into mini-batches (then shuffle batch order) for 3-4x faster MPS training."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        # Add small jitter to lengths so batches vary slightly across epochs while staying tightly packed
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.randint(-12, 12))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def train_tier2_qwen_and_cache_soft_logits(root: Path) -> None:
    examples = load_train_dataset(root / "data" / "gen6_pure_train.jsonl")
    # Deduplicate exact texts for faster Tier-2 LoRA training while preserving full diversity
    dedup: list[TrainExample] = []
    seen = set()
    for ex in examples:
        h = _doc_hash(ex.text)
        if h not in seen:
            seen.add(h)
            dedup.append(ex)

    rng = random.Random(606)
    rng.shuffle(dedup)
    val_n = max(400, int(0.08 * len(dedup)))
    val_data = dedup[:val_n]
    train_data = dedup[val_n:]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.perf_counter()
    tr_ds = _RubricOnlyDataset(train_data, tok, max_length=512)
    va_ds = _RubricOnlyDataset(val_data, tok, max_length=512)
    collate = _make_qwen_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=12, seed=606)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=24, seed=607)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    model = Qwen3RubricVerifier(model_id=model_id, use_lora=True, lora_r=16, lora_alpha=32.0).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[Train Tier-2 Qwen3-0.6B] train={len(train_data)} val={len(val_data)} "
        f"batches={len(tr_loader)} trainable_params={sum(p.numel() for p in trainable_params)/1e6:.2f}M "
        f"(tokenized in {time.perf_counter()-t0:.1f}s)"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=2.5e-4, weight_decay=0.01)
    epochs = 2
    grad_accum = 3
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(20, int(0.08 * total_steps)), total_steps)

    out_dir = root / "checkpoints" / "gen_6_tier2_qwen3"
    best_val = float("inf")
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(tr_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["rubric_targets"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                logits = model(ids, mask)
                loss = model.compute_loss(logits, y)
                scaled = loss / grad_accum
            scaled.backward()
            run_loss += float(loss.item())
            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 150 == 0:
                print(
                    f"    [Qwen3-0.6B] ep={ep} step={step}/{len(tr_loader)} "
                    f"avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s"
                )

        model.eval()
        v_loss = 0.0
        with torch.inference_mode():
            for batch in va_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                y = batch["rubric_targets"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    v_loss += float(model.compute_loss(model(ids, mask), y).item())
        avg_tr = run_loss / max(1, len(tr_loader))
        avg_va = v_loss / max(1, len(va_loader))
        print(f"  [Qwen3-0.6B] Epoch {ep}/{epochs} | train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | elapsed={time.perf_counter()-t_start:.1f}s")
        if avg_va < best_val:
            best_val = avg_va
            model.save_checkpoint(out_dir, extra_meta={"best_val_loss": round(best_val, 4)})

    # Calibrate temperature on val split
    best_m = Qwen3RubricVerifier.load_checkpoint(out_dir, device=device, merge_for_inference=False)
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                l = best_m(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_l.append((l * best_m.rubric_temperature).float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    cat_l, cat_y = torch.cat(all_l), torch.cat(all_y)
    best_t, best_nll = 1.0, float("inf")
    for ts in range(5, 31):
        tv = ts / 10.0
        nll = torch.nn.functional.binary_cross_entropy_with_logits(cat_l / tv, cat_y).item()
        if nll < best_nll:
            best_nll, best_t = nll, tv
    best_m.rubric_temperature.fill_(best_t)
    best_m.save_checkpoint(
        out_dir,
        extra_meta={"best_val_loss": round(best_val, 4), "calibrated_temperature": best_t, "train_seconds": round(time.perf_counter() - t_start, 1)},
    )
    print(f"  [Qwen3-0.6B Calibrated] T={best_t:.2f} -> saved {out_dir}")

    # Cache soft logits across FULL gen6_pure_train.jsonl for Tier-2 -> Tier-1 Knowledge Distillation!
    print(f"[Distillation] Computing Tier-2 Qwen3-0.6B soft logits across {len(examples)} training examples...")
    t_kd = time.perf_counter()
    best_m.merge_lora()
    if device.type == "mps":
        best_m.backbone.to(dtype=torch.bfloat16)
    best_m.eval()

    # Deduplicated length-sorted inference map so repeated oversampled rows are only scored once!
    unique_texts = list(dict.fromkeys(ex.text for ex in examples))
    uniq_ds = _RubricOnlyDataset(
        [TrainExample(id=str(i), language="en", category="", text=t, spans=(), rubric=(0, 0, 0, 0)) for i, t in enumerate(unique_texts)],
        tok,
        max_length=512,
    )
    # Sort indices by length so KD inference packs tightly with minimal padding
    len_order = sorted(range(len(unique_texts)), key=lambda i: len(uniq_ds.items[i]["input_ids"]))
    ordered_batches = [len_order[i : i + 32] for i in range(0, len(len_order), 32)]
    uniq_loader = DataLoader(uniq_ds, batch_sampler=ordered_batches, collate_fn=collate)
    uniq_mat = torch.zeros((len(unique_texts), 4), dtype=torch.float32)
    with torch.inference_mode():
        for b_idx, batch in enumerate(uniq_loader):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                l = best_m(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            idxs_b = ordered_batches[b_idx]
            uniq_mat[idxs_b] = l.float().cpu()
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    full_soft = torch.stack([uniq_mat[text_to_idx[ex.text]] for ex in examples], dim=0)
    kd_path = root / "data" / "gen6_tier2_soft_logits.pt"
    torch.save(full_soft, kd_path)
    print(f"  Cached Tier-2 soft logits {tuple(full_soft.shape)} in {time.perf_counter()-t_kd:.1f}s -> {kd_path}")


# ----------------------------------------------------------------------
# TIER-1 TRAINER: jhu-clsp/mmBERT-small + Learned Linear-Chain CRF + Tier-2 KD
# ----------------------------------------------------------------------
class _CRFDistillDataset(Dataset):
    def __init__(
        self,
        examples: list[TrainExample],
        soft_logits: torch.Tensor | None,
        tokenizer: AutoTokenizer,
        max_length: int = 768,
    ) -> None:
        self.items = []
        for i, ex in enumerate(examples):
            enc = tokenizer(ex.text, truncation=True, max_length=max_length, return_offsets_mapping=True)
            offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
            spans = [(sp.start, sp.end, sp.label) for sp in ex.spans]
            bio = align_spans_to_bio(offsets, spans)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "bio_targets": bio,
                    "rubric_targets": list(ex.rubric),
                    "teacher_logits": soft_logits[i].tolist() if soft_logits is not None else None,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.items[i]


def _make_crf_collate(pad_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
        max_len = max(len(x["input_ids"]) for x in batch)
        ids, masks, bios, rubs, t_logs = [], [], [], [], []
        has_kd = batch[0]["teacher_logits"] is not None
        for x in batch:
            pad = max_len - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad)
            masks.append(x["attention_mask"] + [0] * pad)
            bios.append(x["bio_targets"] + [-100] * pad)
            rubs.append(x["rubric_targets"])
            if has_kd:
                t_logs.append(x["teacher_logits"])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "bio_targets": torch.tensor(bios, dtype=torch.long),
            "rubric_targets": torch.tensor(rubs, dtype=torch.float32),
            "teacher_logits": torch.tensor(t_logs, dtype=torch.float32) if has_kd else None,
        }

    return collate


def train_tier1_mmbert_crf(root: Path) -> None:
    examples = load_train_dataset(root / "data" / "gen6_pure_train.jsonl")
    kd_path = root / "data" / "gen6_tier2_soft_logits.pt"
    soft_logits = torch.load(kd_path, map_location="cpu", weights_only=True) if kd_path.exists() else None

    idxs = list(range(len(examples)))
    random.Random(607).shuffle(idxs)
    val_n = max(400, int(0.08 * len(idxs)))
    val_idx = idxs[:val_n]
    tr_idx = idxs[val_n:]

    tr_exs = [examples[i] for i in tr_idx]
    va_exs = [examples[i] for i in val_idx]
    tr_kd = soft_logits[tr_idx] if soft_logits is not None else None
    va_kd = soft_logits[val_idx] if soft_logits is not None else None

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "jhu-clsp/mmBERT-small"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t0 = time.perf_counter()
    tr_ds = _CRFDistillDataset(tr_exs, tr_kd, tok, max_length=768)
    va_ds = _CRFDistillDataset(va_exs, va_kd, tok, max_length=768)
    collate = _make_crf_collate(pad_id)
    tr_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in tr_ds.items], batch_size=16, seed=608)
    va_sampler = _LengthGroupedBatchSampler([len(x["input_ids"]) for x in va_ds.items], batch_size=32, seed=609)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    model = PureNeuralMMBertCRF(model_id=model_id).to(device)
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    crf_params = [p for n, p in model.named_parameters() if n.startswith("crf.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "crf."))]

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 6e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 2.5e-4, "weight_decay": 0.01},
            {"params": crf_params, "lr": 5e-3, "weight_decay": 0.0},
        ]
    )
    epochs = 3
    grad_accum = 2
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(20, int(0.08 * total_steps)), total_steps)

    print(
        f"[Train Tier-1 mmBERT-small + CRF + KD] train={len(tr_exs)} val={len(va_exs)} "
        f"kd={soft_logits is not None} (tokenized in {time.perf_counter()-t0:.1f}s)"
    )

    out_dir = root / "checkpoints" / "gen_6_tier1_crf"
    best_val = float("inf")
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(tr_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            bio_y = batch["bio_targets"].to(device)
            rub_y = batch["rubric_targets"].to(device)
            t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                em, r_l = model(ids, mask)
            # Compute CRF forward NLL + KD loss in FP32 for exact numerical stability
            loss, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=t_l)
            (loss / grad_accum).backward()
            run_loss += float(loss.item())

            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 200 == 0:
                print(
                    f"    [mmBERT+CRF] ep={ep} step={step}/{len(tr_loader)} "
                    f"avg_loss={run_loss/step:.4f} elapsed={time.perf_counter()-t_start:.1f}s"
                )

        model.eval()
        v_loss = 0.0
        with torch.inference_mode():
            for batch in va_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                bio_y = batch["bio_targets"].to(device)
                rub_y = batch["rubric_targets"].to(device)
                t_l = batch["teacher_logits"].to(device) if batch["teacher_logits"] is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                    em, r_l = model(ids, mask)
                vl, _, _ = model.compute_loss(em, r_l, bio_y, rub_y, mask, teacher_rubric_logits=t_l)
                v_loss += float(vl.item())

        avg_tr = run_loss / max(1, len(tr_loader))
        avg_va = v_loss / max(1, len(va_loader))
        print(f"  [mmBERT+CRF] Epoch {ep}/{epochs} | train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | elapsed={time.perf_counter()-t_start:.1f}s")
        if avg_va < best_val:
            best_val = avg_va
            model.save_checkpoint(out_dir, extra_meta={"generation": 6, "best_val_loss": round(best_val, 4)})

    # Calibrate Tier-1 rubric temperature on val split
    best_m = PureNeuralMMBertCRF.load_checkpoint(out_dir, device=device)
    all_l, all_y = [], []
    with torch.inference_mode():
        for batch in va_loader:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "mps")):
                _, rl = best_m(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_l.append((rl * best_m.rubric_temperature).float().cpu())
            all_y.append(batch["rubric_targets"].float().cpu())
    cat_l, cat_y = torch.cat(all_l), torch.cat(all_y)
    best_t, best_nll = 1.0, float("inf")
    for ts in range(5, 31):
        tv = ts / 10.0
        nll = torch.nn.functional.binary_cross_entropy_with_logits(cat_l / tv, cat_y).item()
        if nll < best_nll:
            best_nll, best_t = nll, tv
    best_m.rubric_temperature.fill_(best_t)
    best_m.save_checkpoint(
        out_dir,
        extra_meta={"generation": 6, "best_val_loss": round(best_val, 4), "calibrated_temperature": best_t, "train_seconds": round(time.perf_counter() - t_start, 1)},
    )
    print(f"  [mmBERT+CRF Calibrated] T={best_t:.2f} -> saved {out_dir}")


def _eval_pure_engine(engine: PureNeuralCascadeEngine, examples: list[GoldExample], name: str) -> tuple[EvalReport, float]:
    engine.total_scans = 0
    engine.tier2_escalations = 0
    policy = PolicyConfig()
    # Warmup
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


def evaluate_gen6_all_suites(root: Path) -> None:
    t1_dir = root / "checkpoints" / "gen_6_tier1_crf"
    t2_dir = root / "checkpoints" / "gen_6_tier2_qwen3"

    eng_t1 = PureNeuralCascadeEngine(tier1_ckpt=t1_dir, tier2_ckpt=None)
    eng_cas = PureNeuralCascadeEngine(tier1_ckpt=t1_dir, tier2_ckpt=t2_dir)

    suites = [
        ("gold", load_gold_benchmark(root / "eval" / "gold_eval.jsonl")),
        ("stress", load_gold_benchmark(root / "eval" / "stress_eval.jsonl")),
        ("public_real", load_gold_benchmark(root / "eval" / "public_real_eval.jsonl")),
    ]

    summary: dict[str, Any] = {}
    for sname, sdata in suites:
        print(f"\n================ 100% PURE NEURAL GEN 6 vs GITLEAKS: {sname.upper()} (n={len(sdata)}) ================")
        r_gl = benchmark_official_gitleaks(sdata, sname.upper())
        r_t1, _ = _eval_pure_engine(eng_t1, sdata, f"Gen 6 Tier-1 Pure Neural mmBERT+CRF ({sname.upper()})")
        r_cas, esc_rate = _eval_pure_engine(eng_cas, sdata, f"Gen 6 Two-Tier Pure Neural Cascade ({sname.upper()})")

        print(format_report_summary(r_gl))
        print(format_report_summary(r_t1))
        print(format_report_summary(r_cas))
        print(f"  [Cascade Tier-2 Escalation Rate on {sname.upper()}]: {esc_rate*100:.1f}%")

        summary[sname] = {
            "gitleaks_8_30": asdict(r_gl),
            "gen6_tier1_crf_pure": asdict(r_t1),
            "gen6_cascade_pure": asdict(r_cas),
            "tier2_escalation_rate": round(esc_rate, 4),
        }

    out = root / "eval" / "gen6_pure_neural_results.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 100% Pure Neural Gen 6 benchmark -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["data", "train_tier2", "train_tier1", "eval", "all"], required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    if args.phase in ("data", "all"):
        build_gen6_corpus(root)
    if args.phase in ("train_tier2", "all"):
        train_tier2_qwen_and_cache_soft_logits(root)
    if args.phase in ("train_tier1", "all"):
        train_tier1_mmbert_crf(root)
    if args.phase in ("eval", "all"):
        evaluate_gen6_all_suites(root)

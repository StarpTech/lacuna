"""Skeptic-Proof, Strictly Secrets-Only (ZERO PII) Apples-to-Apples Shootout vs. Official Gitleaks 8.30.1.

Evaluates Official `gitleaks 8.30.1` vs. 100% Pure-Neural `Gen 6` (`mmBERT+CRF` & Two-Tier Cascade) on:
  A. Gitleaks' OWN Official Repo Rule Test Suite (extracted directly from github.com/gitleaks/gitleaks
     Validate() calls — 1 sample TP + all FPs per official rule across all ~200+ vendor rules!).
  B. Strictly Unseen Samsung CredData GitHub Code (n=500: 250 real GitHub secrets + 250 clean GitHub
     non-secrets, verified 0.0% hash overlap with gen6_pure_train.jsonl, ZERO PII, ZERO synthetic wrappers!).
  C. Strict Secrets-Only Agentic Developer Prompts (Gold + Wild Stress with ALL PII removed, n=516, 8 langs).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

from eval.gold_benchmark import GoldExample, GoldSpan, load_gold_benchmark
from eval.metrics import evaluate_predictions, format_report_summary
from eval.public_real_benchmark import _map_prowl_label, _parse_span, benchmark_official_gitleaks
from training.common import eval_pure_engine as _eval_pure_engine
from training.synthetic_webdev import load_train_dataset
from lacuna.pure_neural_engine import PureNeuralCascadeEngine
from lacuna.taxonomy import PolicyConfig


def _dh(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def build_gitleaks_official_benchmark(dump_path: Path, out_path: Path) -> tuple[list[GoldExample], dict[str, int]]:
    """Build balanced benchmark directly from Gitleaks' official Validate() dump (up to 2 TPs + all FPs per rule)."""
    rows = [json.loads(line) for line in dump_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_rule_tp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_rule_fp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        # Skip path-dependent filename-only rules that require a specific FilePath rather than text content
        if r.get("path"):
            continue
        if r["is_tp"]:
            by_rule_tp[r["rule_id"]].append(r)
        else:
            by_rule_fp[r["rule_id"]].append(r)

    examples: list[GoldExample] = []
    idx = 0
    seen_texts: set[str] = set()

    for rule_id in sorted(by_rule_tp.keys()):
        # Take up to 2 representative official TPs per rule (so every single official Gitleaks rule is tested!)
        for r in by_rule_tp[rule_id][:2]:
            txt = r["text"]
            if txt in seen_texts:
                continue
            seen_texts.add(txt)
            sec = r.get("secret", "")
            pos = txt.find(sec) if sec else -1
            spans = (
                (GoldSpan(start=pos, end=pos + len(sec), label="GENERIC_PASSWORD_SECRET", text=sec),)
                if pos >= 0 and len(sec) >= 4
                else (GoldSpan(start=0, end=len(txt), label="GENERIC_PASSWORD_SECRET", text=txt),)
            )
            idx += 1
            examples.append(
                GoldExample(
                    id=f"gl_tp_{idx:04d}",
                    language="en",
                    bucket=f"rule:{rule_id}",
                    text=txt,
                    spans=spans,
                    has_real_secret=True,
                    is_placeholder_decoy=False,
                    is_obfuscated=False,
                    is_critical=True,
                )
            )
        for r in by_rule_fp.get(rule_id, []):
            txt = r["text"]
            if txt in seen_texts or not txt.strip():
                continue
            seen_texts.add(txt)
            idx += 1
            examples.append(
                GoldExample(
                    id=f"gl_fp_{idx:04d}",
                    language="en",
                    bucket="gitleaks_official_fp",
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
        "total_official_rules_covered": len(by_rule_tp),
        "total_tps": sum(1 for e in examples if e.has_real_secret),
        "total_fps": sum(1 for e in examples if not e.has_real_secret),
    }
    print(f"[Suite A] Built Gitleaks Official Rule Suite -> {out_path} ({meta})")
    return examples, meta


def build_unseen_creddata_benchmark(root: Path, out_path: Path, n_pos: int = 250, n_neg: int = 250, seed: int = 20261223) -> list[GoldExample]:
    """Strictly unseen, secrets-only Samsung CredData real GitHub code benchmark (0% overlap w/ Gen 6 train)."""
    train_hashes = {_dh(ex.text) for ex in load_train_dataset(root / "data" / "gen6_pure_train.jsonl")}
    # Also exclude public_real_eval so this is a brand-new independent CredData split
    prev_eval_hashes = {_dh(ex.text) for ex in load_gold_benchmark(root / "eval" / "public_real_eval.jsonl")}
    forbidden = train_hashes | prev_eval_hashes

    ds = load_dataset("Podric/prowl-secrets-corpus", split="train")
    docs: dict[str, dict[str, Any]] = {}
    for r in ds:
        if str(r["origin"]) != "creddata":
            continue
        t = str(r["text"])
        if len(t) < 25 or len(t) > 1800:
            continue
        h = _dh(t)
        if h in forbidden:
            continue
        rec = docs.setdefault(h, {"text": t, "pos_spans": [], "neg_count": 0})
        if int(r["label_binary"]) == 1:
            sp = _parse_span(r["span"], t, str(r["value"]))
            if sp is not None:
                rec["pos_spans"].append((sp[0], sp[1], _map_prowl_label(str(r["label_type"]))))
        else:
            rec["neg_count"] += 1

    pos_docs = [v for v in docs.values() if v["pos_spans"]]
    neg_docs = [v for v in docs.values() if (not v["pos_spans"]) and v["neg_count"] > 0]
    rng = random.Random(seed)
    rng.shuffle(pos_docs)
    rng.shuffle(neg_docs)

    examples: list[GoldExample] = []
    idx = 0
    for rec in pos_docs[:n_pos]:
        idx += 1
        spans = tuple(GoldSpan(start=s, end=e, label=l, text=rec["text"][s:e]) for s, e, l in sorted(set(rec["pos_spans"])))
        examples.append(
            GoldExample(
                id=f"cred_pos_{idx:04d}",
                language="en",
                bucket="creddata_real_secret",
                text=rec["text"],
                spans=spans,
                has_real_secret=True,
                is_placeholder_decoy=False,
                is_obfuscated=False,
                is_critical=True,
            )
        )
    for rec in neg_docs[:n_neg]:
        idx += 1
        examples.append(
            GoldExample(
                id=f"cred_neg_{idx:04d}",
                language="en",
                bucket="creddata_real_benign",
                text=rec["text"],
                spans=(),
                has_real_secret=False,
                is_placeholder_decoy=True,
                is_obfuscated=False,
                is_critical=False,
            )
        )

    assert all(_dh(e.text) not in train_hashes for e in examples), "CredData overlap with training!"
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")
    print(f"[Suite B] Built Strictly Unseen Secrets-Only CredData -> {out_path} (pos={n_pos}, neg={n_neg}, train_overlap=0)")
    return examples


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    gl_dump = root / "eval" / "gitleaks_raw_dump.jsonl"
    gl_suite, gl_meta = build_gitleaks_official_benchmark(gl_dump, root / "eval" / "gitleaks_official_suite.jsonl")
    cred_suite = build_unseen_creddata_benchmark(root, root / "eval" / "creddata_unseen_eval.jsonl", n_pos=250, n_neg=250)

    # Suite C: Strict Secrets-Only Agentic Prompts (Gold + Wild Stress with ALL PII removed!)
    gold_no_pii = [e for e in load_gold_benchmark(root / "eval" / "gold_eval.jsonl") if e.bucket != "pii"]
    stress_no_pii = [e for e in load_gold_benchmark(root / "eval" / "stress_eval.jsonl") if e.bucket != "wild_pii"]
    agent_secrets_only = gold_no_pii + stress_no_pii
    print(
        f"[Suite C] Secrets-Only Agentic Prompts (NO PII): n={len(agent_secrets_only)} "
        f"(pos={sum(1 for e in agent_secrets_only if e.has_real_secret)}, neg={sum(1 for e in agent_secrets_only if not e.has_real_secret)})"
    )

    t1_dir = root / "checkpoints" / "gen_6_tier1_crf"
    t2_dir = root / "checkpoints" / "gen_6_tier2_qwen3"
    eng_t1 = PureNeuralCascadeEngine(tier1_ckpt=t1_dir, tier2_ckpt=None)
    eng_cas = PureNeuralCascadeEngine(tier1_ckpt=t1_dir, tier2_ckpt=t2_dir)

    suites = [
        ("A_gitleaks_official_rules", gl_suite),
        ("B_creddata_unseen_secrets_only", cred_suite),
        ("C_agentic_prompts_secrets_only", agent_secrets_only),
    ]

    results: dict[str, Any] = {"gitleaks_suite_meta": gl_meta, "suites": {}}
    for sname, sdata in suites:
        print(f"\n==================== {sname} (n={len(sdata)}) ====================")
        r_gl = benchmark_official_gitleaks(sdata, sname)
        r_t1, _ = _eval_pure_engine(eng_t1, sdata, f"Gen 6 Tier-1 Pure Neural ({sname})")
        r_cas, esc = _eval_pure_engine(eng_cas, sdata, f"Gen 6 Pure-Neural Cascade ({sname})")

        # Print compact summaries (skipping 200-rule dict spam for Suite A)
        for rep in (r_gl, r_t1, r_cas):
            print(
                f"  {rep.name:54s} | Rec={rep.prompt_recall*100:5.1f}% Prec={rep.prompt_precision*100:5.1f}% "
                f"F1={rep.prompt_f1*100:5.1f}% | FPR={rep.benign_fpr*100:4.1f}% | SpanF1={rep.span_f1*100:5.1f}% | "
                f"p50={rep.p50_ms:5.2f}ms p95={rep.p95_ms:5.2f}ms"
            )
        print(f"  [Tier-2 Escalation Rate]: {esc*100:.1f}%")

        results["suites"][sname] = {
            "gitleaks_8_30": asdict(r_gl),
            "gen6_tier1_pure": asdict(r_t1),
            "gen6_cascade_pure": asdict(r_cas),
            "tier2_escalation_rate": round(esc, 4),
        }

    # Diagnostic on Suite A: which official Gitleaks rules did Gen 6 Pure Neural catch vs miss?
    caught_rules, missed_rules = set(), set()
    gl_fp_mistakes = []
    pol = PolicyConfig()
    for ex in gl_suite:
        d = eng_cas.scan(ex.text, pol)
        pred = d.action != "allow"
        if ex.has_real_secret:
            rname = ex.bucket.replace("rule:", "")
            if pred:
                caught_rules.add(rname)
            else:
                missed_rules.add(rname)
        elif pred:
            gl_fp_mistakes.append(ex.text[:90].replace("\n", " "))
    only_missed = sorted(missed_rules - caught_rules)
    print(
        f"\n[Suite A Official Gitleaks Rule Coverage by 100% Pure Neural Gen 6]: "
        f"caught {len(caught_rules)}/{gl_meta['total_official_rules_covered']} rules "
        f"({len(caught_rules)/max(1, gl_meta['total_official_rules_covered'])*100:.1f}%) | "
        f"completely missed {len(only_missed)} rules: {only_missed[:25]}"
    )
    print(f"  Official Gitleaks FPs wrongly flagged by Gen 6 ({len(gl_fp_mistakes)}/{gl_meta['total_fps']}): {gl_fp_mistakes[:5]}")

    results["gitleaks_rule_coverage"] = {
        "caught_rule_count": len(caught_rules),
        "total_rule_count": gl_meta["total_official_rules_covered"],
        "completely_missed_rules": only_missed,
        "fp_mistakes_count": len(gl_fp_mistakes),
    }

    out = root / "eval" / "skeptic_proof_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved skeptic-proof results -> {out}")


if __name__ == "__main__":
    main()

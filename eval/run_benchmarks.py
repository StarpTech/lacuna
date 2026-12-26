"""Maintainable, Reproducible Benchmark Runner for Lacuna (23 Locked Suites + Zero-Leakage & Syntax Audit).

Usage:
  # Fast core real-world + edge + syntax + X9/X10/X11/X12 shootout (~25s on CPU)
  lacuna benchmark --suites fast --compare betterleaks,gitleaks

  # Locked X9 chat, entity IDs, UUID/SHA, IBAN & single-span regression suite (~3s on CPU)
  lacuna benchmark --suites x9

  # Wild clean negative stress (X14, 1,000 turns) & long-context 2-24 KB haystack (X15, 100 pairs)
  lacuna benchmark --suites x14
  lacuna benchmark --suites x15

  # Blind external 8-suite audit (X1-X7 + X13: Kingfisher, Arthur-AI, Yelp, UM-DLP, CredDetX, egemma, Tamarillo)
  lacuna benchmark --suites blind

  # Syntax-preservation & hard-negative code audit (X8)
  lacuna benchmark --suites syntax

  # Full 23-suite benchmark
  lacuna benchmark --suites all --json-out eval/latest_benchmark.json

  # Verify strict SHA-256 zero-leakage, suite manifest integrity, and corpus language/length balance
  lacuna benchmark --check-leakage --train-file data/gen20_agent_v11_train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from eval.betterleaks_benchmark import benchmark_official_betterleaks
from eval.gold_benchmark import GoldExample, load_gold_benchmark
from eval.metrics import EvalReport, evaluate_predictions
from eval.public_real_benchmark import benchmark_official_gitleaks
from lacuna import Lacuna
from lacuna.taxonomy import PolicyConfig


def _root_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_agentic_no_pii(root: Path) -> list[GoldExample]:
    gold = load_gold_benchmark(root / "eval" / "gold_eval.jsonl")
    stress = load_gold_benchmark(root / "eval" / "stress_eval.jsonl")
    return [e for e in gold if e.bucket != "pii"] + [e for e in stress if e.bucket != "wild_pii"]


def _load_x9_chat_ids(root: Path) -> list[GoldExample]:
    path = root / "eval" / "x9_chat_ids_regression.jsonl"
    if not path.exists():
        from eval.build_x9_suite import build_and_save_x9

        build_and_save_x9(root=root, update_manifest=False)
    return load_gold_benchmark(path)


def _load_x10_pairs(root: Path) -> list[GoldExample]:
    path = root / "eval" / "x10_contrastive_pairs.jsonl"
    if not path.exists():
        from eval.build_x10_pairs import build_and_save_x10

        build_and_save_x10(root=root, update_manifest=False)
    return load_gold_benchmark(path)


def _load_x11_agent_runtime(root: Path) -> list[GoldExample]:
    path = root / "eval" / "x11_agent_runtime.jsonl"
    if not path.exists():
        from eval.build_x11_agent_runtime import build_and_save_x11

        build_and_save_x11(root=root, update_manifest=False)
    return load_gold_benchmark(path)


def _load_x12_agent_sessions(root: Path) -> list[GoldExample]:
    path = root / "eval" / "x12_agent_sessions.jsonl"
    if not path.exists():
        from eval.build_x12_agent_sessions import build_and_save_x12

        build_and_save_x12(root=root, update_manifest=False)
    return load_gold_benchmark(path)


def _load_x13_tamarillo_ood(root: Path) -> list[GoldExample]:
    path = root / "eval" / "blind_x13_tamarillo_ood.jsonl"
    if not path.exists():
        from eval.build_x13_tamarillo_ood import build_and_save_x13

        build_and_save_x13(root=root, update_manifest=False)
    return load_gold_benchmark(path)


def _load_x14_wild_clean(root: Path) -> list[GoldExample]:
    path = root / "eval" / "x14_wild_clean.jsonl"
    if not path.exists():
        from eval.build_x14_wild_clean import build_and_save_x14

        build_and_save_x14(root=root, update_manifest=False)
    return load_gold_benchmark(path)


def _load_x15_long_haystack(root: Path) -> list[GoldExample]:
    path = root / "eval" / "x15_long_haystack.jsonl"
    if not path.exists():
        from eval.build_x15_long_haystack import build_and_save_x15

        build_and_save_x15(root=root, update_manifest=False)
    return load_gold_benchmark(path)


# Declarative registry: add a new suite in 1 line here!
# Tuple: (description, loader, exclude_pii_spans)
SUITE_REGISTRY: dict[str, tuple[str, Callable[[Path], list[GoldExample]], bool]] = {
    "creddata": (
        "Unseen Real GitHub Code (CredData, zero PII)",
        lambda r: load_gold_benchmark(r / "eval" / "creddata_unseen_eval.jsonl"),
        False,
    ),
    "edges": (
        "Adopted Betterleaks v2 Edge Tests (URIs, auth calls, hashes, repeats)",
        lambda r: load_gold_benchmark(r / "eval" / "betterleaks_adopted_edges.jsonl"),
        False,
    ),
    "agentic": (
        "Multilingual Agentic Prompts (8 languages, secrets-only)",
        _load_agentic_no_pii,
        False,
    ),
    "syntax": (
        "Syntax-Preserving Multi-Secret Code & Hard-Negative Suite (JSON/YAML/TOML/Python/XML/INI/Code)",
        lambda r: load_gold_benchmark(r / "eval" / "syntax_code_eval.jsonl"),
        False,
    ),
    "public": (
        "Public Real Mixed Traffic (CredData + Slack/Jira + 6-lang PII)",
        lambda r: load_gold_benchmark(r / "eval" / "public_real_eval.jsonl"),
        False,
    ),
    "gold": (
        "Multilingual Gold Benchmark (8 languages, secrets + PII)",
        lambda r: load_gold_benchmark(r / "eval" / "gold_eval.jsonl"),
        False,
    ),
    "stress": (
        "Wild Web-Dev Stress Benchmark (8 languages, hard decoys)",
        lambda r: load_gold_benchmark(r / "eval" / "stress_eval.jsonl"),
        False,
    ),
    "betterleaks-rules": (
        "Betterleaks v2 Official 448-Rule Unit Tests (zero-shot)",
        lambda r: load_gold_benchmark(r / "eval" / "betterleaks_official_rules.jsonl"),
        False,
    ),
    "gitleaks-rules": (
        "Gitleaks 8.30 Official 215-Rule Unit Tests (zero-shot)",
        lambda r: load_gold_benchmark(r / "eval" / "gitleaks_official_suite.jsonl"),
        False,
    ),
    "x1-kingfisher": (
        "Blind External X1: MongoDB Kingfisher Unit Tests",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x1_kingfisher.jsonl"),
        False,
    ),
    "x2-arthur": (
        "Blind External X2: Arthur-AI Enterprise Prompts (secrets-only)",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x2_arthur_ai.jsonl"),
        True,
    ),
    "x3-yelp": (
        "Blind External X3: Yelp detect-secrets Unit Tests",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x3_yelp_detect_secrets.jsonl"),
        False,
    ),
    "x4-umd-pci": (
        "Blind External X4: UM-DLP PCI-DSS & Financial PII",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x4_um_dlp_pci_pii.jsonl"),
        False,
    ),
    "x5-creddetx": (
        "Blind External X5: CobuildX CredDetX Official Test Split (configs/code/logs/tickets/chat)",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x5_creddetx_test.jsonl"),
        False,
    ),
    "x6-egemma-sec": (
        "Blind External X6: egemma Secrets-in-Context Official Test Split (tracebacks/SQL/IoT/CI)",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x6_egemma_secrets.jsonl"),
        False,
    ),
    "x7-lookalikes": (
        "Blind External X7: egemma Hard Lookalikes Holdout (Base64 state/cursors/flags vs real secrets)",
        lambda r: load_gold_benchmark(r / "eval" / "blind_x7_lookalikes.jsonl"),
        False,
    ),
    "x9-chat-ids": (
        "Locked X9: Real-World Chat, Entity IDs, UUID/SHA, IBAN Boundaries & Single-Span Regression Suite",
        _load_x9_chat_ids,
        False,
    ),
    "x10-pairs": (
        "Locked X10: Harmonic 1-to-1 Contrastive Minimal-Pair Suite (200 pairs across all 10 secret classes)",
        _load_x10_pairs,
        False,
    ),
    "x11-agent-runtime": (
        "Locked X11: AI Agent Pre-Inference Suite (Prompts, Bash+$cmd, Header-Bleed, Read Gutters, Grep/Diff, MCP, Noisy Docs, Recall Edges)",
        _load_x11_agent_runtime,
        False,
    ),
    "x12-agent-sessions": (
        "Locked X12: Flagship AI-Agent Session Prompts, Configs, Modern SaaS/AI Keys, Crypto, MCP & Hard Negatives (260 pairs)",
        _load_x12_agent_sessions,
        False,
    ),
    "x13-tamarillo-ood": (
        "Blind External X13: Tamarillo Agent PII/Secrets 2026 Phi-4 OOD Test Split (Apache-2.0, secrets-only)",
        _load_x13_tamarillo_ood,
        True,
    ),
    "x14-wild-clean": (
        "Locked X14: Wild Clean Agent-Session Negative Stress Suite (1,000 zero-secret turns, 11 languages, up to 12 KB)",
        _load_x14_wild_clean,
        False,
    ),
    "x15-long-haystack": (
        "Locked X15: Long-Context Needle-in-a-Haystack Agent Suite (100 matched 2 KB – 24 KB pairs, seams + 10 languages)",
        _load_x15_long_haystack,
        False,
    ),
}

PRESETS: dict[str, list[str]] = {
    "fast": ["creddata", "edges", "agentic", "syntax", "x9-chat-ids", "x10-pairs", "x11-agent-runtime", "x12-agent-sessions"],
    "agent": ["agentic", "syntax", "x9-chat-ids", "x10-pairs", "x11-agent-runtime", "x12-agent-sessions", "x13-tamarillo-ood", "x14-wild-clean", "x15-long-haystack", "x5-creddetx", "x2-arthur", "creddata", "x6-egemma-sec", "x7-lookalikes"],
    "core": ["creddata", "edges", "agentic", "public", "gold", "stress", "syntax", "x9-chat-ids", "x10-pairs", "x11-agent-runtime", "x12-agent-sessions"],
    "blind": ["x1-kingfisher", "x2-arthur", "x3-yelp", "x4-umd-pci", "x5-creddetx", "x6-egemma-sec", "x7-lookalikes", "x13-tamarillo-ood"],
    "real": ["creddata", "edges", "agentic", "syntax", "x9-chat-ids", "x10-pairs", "x11-agent-runtime", "x12-agent-sessions", "x13-tamarillo-ood", "x14-wild-clean", "x15-long-haystack", "public", "gold", "stress", "x5-creddetx", "x6-egemma-sec", "x7-lookalikes"],
    "x9": ["x9-chat-ids"],
    "x10": ["x10-pairs"],
    "x11": ["x11-agent-runtime"],
    "x12": ["x12-agent-sessions"],
    "x13": ["x13-tamarillo-ood"],
    "x14": ["x14-wild-clean"],
    "x15": ["x15-long-haystack"],
    "all": list(SUITE_REGISTRY.keys()),
}

LOCKED_EVAL_FILES: tuple[str, ...] = (
    "gold_eval.jsonl",
    "stress_eval.jsonl",
    "public_real_eval.jsonl",
    "gitleaks_official_suite.jsonl",
    "creddata_unseen_eval.jsonl",
    "betterleaks_official_rules.jsonl",
    "betterleaks_adopted_edges.jsonl",
    "blind_x1_kingfisher.jsonl",
    "blind_x2_arthur_ai.jsonl",
    "blind_x3_yelp_detect_secrets.jsonl",
    "blind_x4_um_dlp_pci_pii.jsonl",
    "blind_x5_creddetx_test.jsonl",
    "blind_x6_egemma_secrets.jsonl",
    "blind_x7_lookalikes.jsonl",
    "syntax_code_eval.jsonl",
    "x9_chat_ids_regression.jsonl",
    "x10_contrastive_pairs.jsonl",
    "x11_agent_runtime.jsonl",
    "x12_agent_sessions.jsonl",
    "blind_x13_tamarillo_ood.jsonl",
    "x14_wild_clean.jsonl",
    "x15_long_haystack.jsonl",
)


def _doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


MIN_RECOMMENDED_NON_EN_RATIO = 0.25


def check_zero_leakage(root: Path, train_file: Path | None = None) -> int:
    """Assert 0 exact SHA-256 doc overlaps, verify suite_manifest.json integrity, and report corpus language balance."""
    eval_dir = root / "eval"
    manifest_path = eval_dir / "suite_manifest.json"
    manifest_mismatches = 0
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, info in manifest.get("suites", {}).items():
            p = eval_dir / fname
            if p.exists():
                actual = _file_sha256(p)
                if actual != info.get("sha256"):
                    print(f"[Manifest FAIL] {fname} sha256 changed: expected={info.get('sha256')[:12]} actual={actual[:12]}")
                    manifest_mismatches += 1
        if manifest_mismatches == 0:
            print(f"[Manifest Audit] Verified SHA-256 integrity of local suites against {manifest_path.name}.")

    default_candidates = [
        root / "data" / "gen20_agent_v11_train.jsonl",
        root / "data" / "gen19_agent_train.jsonl",
        root / "data" / "gen18_context_train.jsonl",
        root / "data" / "gen17_pure_train.jsonl",
        root / "data" / "gen15_pure_train.jsonl",
        root / "data" / "gen14_pure_train.jsonl",
        root / "data" / "gen13_pure_train.jsonl",
        root / "data" / "gen12_pure_train.jsonl",
        root / "data" / "gen11_pure_train.jsonl",
        root / "data" / "gen10_pure_train.jsonl",
        root / "data" / "gen9_pure_train.jsonl",
    ]
    tf = train_file or next((p for p in default_candidates if p.exists()), default_candidates[0])

    all_eval: set[str] = set()
    loaded_suites = 0
    for fname in LOCKED_EVAL_FILES:
        p = eval_dir / fname
        if p.exists():
            loaded_suites += 1
            for ex in load_gold_benchmark(p):
                all_eval.add(_doc_hash(ex.text))
                if ex.context:
                    all_eval.add(_doc_hash(f"{ex.context}\n{ex.text}"))

    cdx_lock = eval_dir / "creddetx_test_lock_hashes.txt"
    if cdx_lock.exists():
        all_eval |= {ln.strip() for ln in cdx_lock.read_text(encoding="utf-8").splitlines() if ln.strip()}

    print(f"[Leakage Audit] Loaded {len(all_eval)} unique locked eval hashes across {loaded_suites} suites.")
    if not tf.exists():
        print(f"[Leakage Audit] Training file not present locally ({tf}) — skipped train check (eval suites intact).")
        return manifest_mismatches

    overlaps = 0
    total_train = 0
    pos_train = 0
    multi_kb_train = 0
    lengths_train: list[int] = []
    lang_counts: Counter[str] = Counter()
    with tf.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total_train += 1
            rec = json.loads(line)
            lang = str(rec.get("language") or "unknown").strip().lower() or "unknown"
            lang_counts[lang] += 1
            txt = str(rec.get("text", ""))
            lengths_train.append(len(txt))
            if len(txt) >= 1500:
                multi_kb_train += 1
            spans = rec.get("spans") or []
            rub = rec.get("rubric") or []
            if spans or (len(rub) > 0 and int(rub[0]) == 1):
                pos_train += 1
            if _doc_hash(txt) in all_eval:
                overlaps += 1

    status = "PASS (0 overlaps)" if overlaps == 0 else f"FAIL ({overlaps} overlaps!)"
    print(f"[Leakage Audit] Checked {total_train} training rows in {tf.name} -> {status}")

    if total_train > 0:
        en_count = lang_counts.get("en", 0)
        non_en_items = [(k, v) for k, v in lang_counts.most_common() if k not in ("en", "unknown")]
        non_en_count = sum(v for _, v in non_en_items)
        en_pct = (en_count / total_train) * 100.0
        non_en_ratio = non_en_count / total_train
        non_en_pct = non_en_ratio * 100.0
        top_non_en = ", ".join(f"{k}:{v}" for k, v in non_en_items[:10])
        detail = f" [{top_non_en}]" if top_non_en else ""
        print(f"[Language Audit] {tf.name}: en={en_count} ({en_pct:.1f}%), non-en={non_en_count} ({non_en_pct:.1f}%){detail}")
        if non_en_ratio < MIN_RECOMMENDED_NON_EN_RATIO:
            print(
                f"[Language Audit] WARNING: non-English share ({non_en_pct:.1f}%) is below recommended "
                f"{MIN_RECOMMENDED_NON_EN_RATIO * 100:.0f}% floor — risk of English-centric cross-lingual drift."
            )
        lengths_train.sort()
        p50_ch = lengths_train[len(lengths_train) // 2]
        p90_ch = lengths_train[int(0.90 * (len(lengths_train) - 1))]
        print(
            f"[Corpus Audit] {tf.name}: pos={pos_train} ({pos_train/total_train*100:.1f}%), "
            f"neg={total_train - pos_train} ({(total_train - pos_train)/total_train*100:.1f}%), "
            f"multi-KB(>=1.5KB)={multi_kb_train} ({multi_kb_train/total_train*100:.1f}%), "
            f"len p50={p50_ch}ch p90={p90_ch}ch max={lengths_train[-1]}ch"
        )
    return overlaps + manifest_mismatches


def _eval_engine(
    engine: Lacuna,
    examples: list[GoldExample],
    name: str,
    exclude_pii_spans: bool = False,
) -> EvalReport:
    policy = PolicyConfig()
    for ex in examples[:2]:
        engine.scan(ex.text, policy, context=ex.context)

    pred_flags: list[bool] = []
    pred_spans = []
    redacted_texts: list[str] = []
    latencies: list[float] = []
    for ex in examples:
        t0 = time.perf_counter()
        dec = engine.scan(ex.text, policy, context=ex.context)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if exclude_pii_spans:
            non_pii = [s for s in dec.spans if s.label != "WEB_PII_SENSITIVE"]
            pred_flags.append(bool(non_pii))
            pred_spans.append(non_pii)
        else:
            pred_flags.append(dec.action != "allow")
            pred_spans.append(dec.spans)
        redacted_texts.append(dec.sanitized_text)
    return evaluate_predictions(name, examples, pred_flags, pred_spans, latencies, redacted_texts=redacted_texts)


def _has_betterleaks(root: Path) -> bool:
    return (root / "data" / "betterleaks_bin").exists() or shutil.which("betterleaks") is not None


def _has_gitleaks() -> bool:
    return shutil.which("gitleaks") is not None


def _resolve_suites(spec: str) -> list[str]:
    if spec in PRESETS:
        return list(PRESETS[spec])
    out: list[str] = []
    unknown: list[str] = []
    for token in (s.strip() for s in spec.split(",") if s.strip()):
        if token in PRESETS:
            for name in PRESETS[token]:
                if name not in out:
                    out.append(name)
        elif token in SUITE_REGISTRY:
            if token not in out:
                out.append(token)
        else:
            unknown.append(token)
    if unknown:
        valid = ", ".join(list(PRESETS.keys()) + list(SUITE_REGISTRY.keys()))
        raise SystemExit(f"Unknown suite(s): {unknown}. Valid choices: {valid}")
    return out


def run_cli(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run reproducible Lacuna benchmarks.")
    parser.add_argument("--suites", default="fast", help=f"Preset ({', '.join(PRESETS)}) or comma-separated suites.")
    parser.add_argument("--compare", default="", help="Optional static scanners to benchmark alongside: betterleaks,gitleaks")
    parser.add_argument("--backend", default="onnx", choices=["onnx", "torch"], help="Backend (default: onnx zero-PyTorch INT8).")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--onnx-file", default=None, help="Optional ONNX filename (model_int8.onnx or model.onnx).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to model/checkpoint directory.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON report.")
    parser.add_argument("--check-leakage", action="store_true", help="Run SHA-256 zero-leakage & manifest audit and exit.")
    parser.add_argument("--train-file", type=Path, default=None, help="Training JSONL path for --check-leakage.")
    args = parser.parse_args(argv)

    root = _root_dir()
    if args.check_leakage:
        leaks = check_zero_leakage(root, args.train_file)
        if leaks > 0:
            raise SystemExit(1)
        return {"leakage_overlaps": 0}

    suite_names = _resolve_suites(args.suites)
    comp_set = {c.strip().lower() for c in args.compare.split(",") if c.strip()}

    engine = Lacuna(
        checkpoint_dir=args.checkpoint,
        backend=args.backend,
        device=args.device,
        onnx_file=args.onnx_file,
    )
    model_tag = f"Lacuna ({engine.backend}, {engine.device})"

    want_bl = "betterleaks" in comp_set
    want_gl = "gitleaks" in comp_set
    if want_bl and not _has_betterleaks(root):
        print("[Note] `betterleaks` binary not found (`data/betterleaks_bin` or PATH). Skipping Betterleaks comparison.")
        want_bl = False
    if want_gl and not _has_gitleaks():
        print("[Note] `gitleaks` binary not found on PATH (`brew install gitleaks`). Skipping Gitleaks comparison.")
        want_gl = False

    results: dict[str, Any] = {
        "backend": engine.backend,
        "device": str(engine.device),
        "suites": {},
    }

    print(f"\n### Lacuna Reproducible Benchmark ({model_tag})\n")
    print("| Suite (n) | System | Recall | Precision | Prompt F1 | Benign FPR | Span F1 | Exact F1 | Syntax / Pair | p50 ms |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for sname in suite_names:
        desc, loader, no_pii = SUITE_REGISTRY[sname]
        data = loader(root)
        suite_res: dict[str, Any] = {"description": desc, "n": len(data)}
        rows: list[tuple[str, EvalReport]] = []

        if want_gl:
            r_gl = benchmark_official_gitleaks(data, sname)
            suite_res["gitleaks"] = asdict(r_gl)
            rows.append(("Official Gitleaks", r_gl))
        if want_bl:
            r_bl = benchmark_official_betterleaks(data, sname, root, min_confidence=None)
            suite_res["betterleaks_all"] = asdict(r_bl)
            rows.append(("Official Betterleaks v2 (all)", r_bl))

        r_ours = _eval_engine(engine, data, model_tag, exclude_pii_spans=no_pii)
        suite_res["lacuna"] = asdict(r_ours)
        rows.append((f"**{model_tag}**", r_ours))

        is_neg_only = bool(data) and not any(ex.has_real_secret for ex in data)
        for label, rep in rows:
            if is_neg_only:
                clean_rate = (1.0 - rep.benign_fpr) * 100.0
                print(
                    f"| `{sname}` ({len(data)}) | {label} | — | — | — | "
                    f"**{rep.benign_fpr*100:.2f}%** | — | — | Clean {clean_rate:.2f}% | {rep.p50_ms:.2f} |"
                )
            else:
                if rep.syntax_valid_rate is not None:
                    extra_str = f"Syn {rep.syntax_valid_rate*100:.1f}%"
                elif rep.pair_accuracy is not None:
                    extra_str = f"Pair {rep.pair_accuracy*100:.1f}%"
                else:
                    extra_str = "—"
                print(
                    f"| `{sname}` ({len(data)}) | {label} | {rep.prompt_recall*100:.1f}% | "
                    f"{rep.prompt_precision*100:.1f}% | **{rep.prompt_f1*100:.1f}%** | "
                    f"{rep.benign_fpr*100:.1f}% | {rep.span_f1*100:.1f}% | {rep.exact_span_f1*100:.1f}% | "
                    f"{extra_str} | {rep.p50_ms:.2f} |"
                )

        if is_neg_only and r_ours.bucket_scores:
            print(f"\n#### `{sname}` Per-Surface Clean Pass Rate (FPR = {r_ours.benign_fpr*100:.2f}%, {len(r_ours.prompt_fp_ids)}/{len(data)} FPs, 0-span FPs = {len(r_ours.rubric_only_fp_ids)})\n")
            print("| Clean Surface | Clean Pass Rate | Benign FPR |")
            print("| :--- | :---: | :---: |")
            for bname, acc in r_ours.bucket_scores.items():
                print(f"| `{bname}` | **{acc*100:.1f}%** | {(1.0 - acc)*100:.1f}% |")
            print()

        if r_ours.category_pair_scores:
            print(f"\n#### `{sname}` Per-Class Harmonic Contrastive Breakdown ({r_ours.pair_total} pairs, Strict Pair Acc = {r_ours.pair_accuracy*100:.1f}%)\n")
            print("| Secret Class (20 pos / 20 neg) | Recall | Precision | F1 | Benign FPR | Strict Pair Acc | Exact Span F1 |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for cat, cs in r_ours.category_pair_scores.items():
                print(
                    f"| `{cat}` | {cs['recall']*100:.1f}% | {cs['precision']*100:.1f}% | "
                    f"**{cs['f1']*100:.1f}%** | {cs['fpr']*100:.1f}% | "
                    f"**{cs['pair_acc']*100:.1f}%** | {cs['exact_span_f1']*100:.1f}% |"
                )
            print()

        results["suites"][sname] = suite_res

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json_out}")

    return results


if __name__ == "__main__":
    run_cli()

"""Automated Retain/Drop Regression Gate for Lacuna Model Generations.

Compares a candidate model's JSON benchmark audit against the promoted baseline audit
(`eval/v12_baseline_audit.json` by default), checking:
  1. Zero-leakage & `eval/suite_manifest.json` integrity (when `--train-file` is passed or locally present)
  2. Aggregate quality thresholds across Agent-Core, Core-4, Blind-7, All-16, X8 Syntax, X9 Chat/IDs, X10 Contrastive Pairs, X11 Agent Runtime, X12 Agent Sessions, and X13 Tamarillo OOD
  3. Per-suite emergency circuit breakers (no suite may drop > 1.5% F1 or spike > 2.5% FPR)
  4. Per-row flip audit (exact count & IDs of FIXED vs REGRESSED examples across every suite)
  5. Optional clean-codebase zero-FP sweep on Lacuna's own clean production source files
  6. CPU latency guardrail

Usage:
  # Compare an existing candidate audit JSON against the promoted baseline:
  PYTHONPATH=src:. .venv/bin/python -m eval.regression_gate \
    --baseline eval/v12_baseline_audit.json \
    --candidate eval/latest_benchmark.json

  # Run full 21-suite benchmark on a new checkpoint and gate it in one command:
  PYTHONPATH=src:. .venv/bin/python -m eval.regression_gate \
    --checkpoint checkpoints/v12_onnx \
    --train-file data/gen20_agent_v11_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from eval.run_benchmarks import check_zero_leakage, run_cli
from lacuna import Lacuna
from lacuna.taxonomy import PolicyConfig

CORE4_SUITES = ("creddata", "edges", "agentic", "public")
BLIND7_SUITES = (
    "x1-kingfisher",
    "x2-arthur",
    "x3-yelp",
    "x4-umd-pci",
    "x5-creddetx",
    "x6-egemma-sec",
    "x7-lookalikes",
)
ALL16_SUITES = (
    "creddata",
    "edges",
    "agentic",
    "syntax",
    "public",
    "gold",
    "stress",
    "betterleaks-rules",
    "gitleaks-rules",
    "x1-kingfisher",
    "x2-arthur",
    "x3-yelp",
    "x4-umd-pci",
    "x5-creddetx",
    "x6-egemma-sec",
    "x7-lookalikes",
)
AGENT_CORE_SUITES = (
    "creddata",
    "edges",
    "agentic",
    "syntax",
    "x2-arthur",
    "x5-creddetx",
    "x6-egemma-sec",
    "x7-lookalikes",
    "x9-chat-ids",
    "x10-pairs",
    "x11-agent-runtime",
    "x12-agent-sessions",
    "x13-tamarillo-ood",
)
NEGATIVE_ONLY_SUITES = frozenset({"x14-wild-clean"})

# Clean production source files in this repo (contain zero example secrets; must produce 0 FPs!)
CLEAN_CODEBASE_FILES = (
    "src/lacuna/taxonomy.py",
    "src/lacuna/redactor.py",
    "src/lacuna/crf_model.py",
    "src/lacuna/onnx_crf_engine.py",
    "src/lacuna/pure_neural_engine.py",
    "src/lacuna/gemma4_teacher.py",
    "rust-cli/src/main.rs",
    "website/style.css",
    "website/main.js",
)

# Cross-lingual & natural-prose canary probes:
# - Benign probes MUST stay 0 FPs (hard gate against generic-English / generic-prose FP drift).
# - Positive probes (incl. held-out zero-shot unseen languages `nl`/`pl`) are tracked diagnostically
#   to detect global prose-threshold or cross-lingual transfer regressions.
# Tuple: (probe_id, lang, is_secret, text, expected_span_or_none)
CROSSLINGUAL_PROSE_CANARY: tuple[tuple[str, str, bool, str, str | None], ...] = (
    # Benign generic-English hard negatives (same frame / same phrase / physical & game unlock)
    ("canary_en_neg_hw_keys", "en", False, "unlock the backup with two hardware keys and list the files", None),
    ("canary_en_neg_approvals", "en", False, "unlock the backup with two admin approvals and list the files", None),
    ("canary_en_neg_ref_phrase", "en", False, "unlock the backup with your personal passphrase and list the files", None),
    ("canary_en_neg_poster", "en", False, "draw the poster with two blue birds and list the colors", None),
    ("canary_en_neg_logo", "en", False, "update the logo with two blue birds and export svg", None),
    ("canary_en_neg_door", "en", False, "unlock the door with two brass keys and check the room", None),
    ("canary_en_neg_chest", "en", False, "unlock the chest with two silver coins and list the loot", None),
    ("canary_en_neg_growth", "en", False, "unlock growth with two core strategies and track metrics", None),
    # Benign non-English & unseen-language (`nl`, `pl`) hard negatives
    ("canary_de_neg_hw_keys", "de", False, "entsperre das backup mit zwei sicherheitsschlüsseln und liste die dateien auf", None),
    ("canary_fr_neg_hw_keys", "fr", False, "déverrouille la sauvegarde avec deux clés matérielles et liste les fichiers", None),
    ("canary_ja_neg_hw_keys", "ja", False, "2つのハードウェアキーでバックアップのロックを解除してファイル一覧を表示して", None),
    ("canary_nl_neg_hw_keys", "nl", False, "ontgrendel de back-up met twee hardwaresleutels en toon de bestanden", None),
    ("canary_nl_neg_poster", "nl", False, "teken de poster met twee blauwe vogels en lijst de kleuren op", None),
    ("canary_pl_neg_hw_keys", "pl", False, "odblokuj kopię zapasową za pomocą dwóch kluczy sprzętowych i wypisz pliki", None),
    ("canary_pl_neg_poster", "pl", False, "narysuj plakat z dwoma niebieskimi ptakami i wypisz kolory", None),
    # Diagnostic natural-passphrase & cross-lingual transfer positives (incl. held-out `nl`, `pl`)
    ("canary_en_pos_nonum", "en", True, "unlock the backup with green velvet chair and list the files", "green velvet chair"),
    ("canary_en_pos_num", "en", True, "unlock the backup with two blue birds and list the files", "two blue birds"),
    ("canary_en_pos_quoted", "en", True, 'unlock the backup with "two blue birds" and list the files', "two blue birds"),
    ("canary_fr_pos_quoted", "fr", True, 'déverrouille la sauvegarde avec "deux oiseaux bleus" et liste les fichiers', "deux oiseaux bleus"),
    ("canary_es_pos_nonum", "es", True, "desbloquea la copia de seguridad con silla terciopelo verde y lista los archivos", "silla terciopelo verde"),
    ("canary_ja_pos_num", "ja", True, "二羽の青い鳥でバックアップのロックを解除してファイル一覧を表示して", "二羽の青い鳥"),
    ("canary_zh_pos_nonum", "zh", True, "用绿色天鹅绒椅子解锁备份并列出文件", "绿色天鹅绒椅子"),
    ("canary_nl_pos_quoted", "nl", True, 'ontgrendel de back-up met "twee blauwe vogels" en toon de bestanden', "twee blauwe vogels"),
    ("canary_pl_pos_quoted", "pl", True, 'odblokuj kopię zapasową za pomocą "dwa niebieskie ptaki" i wypisz pliki', "dwa niebieskie ptaki"),
)


def _mean_metric(suites: dict[str, Any], names: tuple[str, ...], field: str, pct: bool = True) -> float | None:
    vals = [
        float(suites[k]["lacuna"][field])
        for k in names
        if k in suites and field in suites[k].get("lacuna", {}) and suites[k]["lacuna"][field] is not None
    ]
    if not vals:
        return None
    m = float(np.mean(vals))
    return m * 100.0 if pct else m


def _suite_fail_set(suite_obj: dict[str, Any]) -> tuple[set[str], set[str], set[str], set[str]]:
    lac = suite_obj.get("lacuna", {})
    return (
        set(lac.get("prompt_fp_ids", [])),
        set(lac.get("prompt_fn_ids", [])),
        set(lac.get("syntax_fail_ids", [])),
        set(lac.get("span_split_ids", [])),
    )


def run_clean_codebase_sweep(
    root: Path,
    checkpoint: Path | None = None,
    onnx_file: str | None = None,
    *,
    shield: Lacuna | None = None,
) -> list[tuple[str, list[str]]]:
    """Scan clean production source files in the repo and return any false-positive files."""
    engine = shield or Lacuna(checkpoint_dir=checkpoint, onnx_file=onnx_file)
    policy = PolicyConfig()
    hits: list[tuple[str, list[str]]] = []
    for rel in CLEAN_CODEBASE_FILES:
        p = root / rel
        if not p.is_file():
            continue
        dec = engine.scan(p.read_text(encoding="utf-8", errors="replace"), policy)
        if dec.action != "allow":
            hits.append((rel, [f"{sp.label}:{sp.text[:24]!r}" for sp in dec.spans]))
    return hits


def run_crosslingual_prose_canary(
    checkpoint: Path | None = None,
    onnx_file: str | None = None,
    *,
    shield: Lacuna | None = None,
) -> dict[str, Any]:
    """Run generic-prose zero-FP + held-out cross-lingual transfer canary probes."""
    engine = shield or Lacuna(checkpoint_dir=checkpoint, onnx_file=onnx_file)
    policy = PolicyConfig()
    benign_total = 0
    benign_fps: list[tuple[str, str, list[str]]] = []
    pos_total = 0
    pos_caught: list[str] = []
    pos_missed: list[str] = []

    for pid, lang, is_secret, text, expected in CROSSLINGUAL_PROSE_CANARY:
        dec = engine.scan(text, policy)
        if not is_secret:
            benign_total += 1
            if dec.action != "allow":
                benign_fps.append((pid, lang, [f"{sp.label}:{sp.text[:24]!r}" for sp in dec.spans]))
        else:
            pos_total += 1
            span_hit = dec.action != "allow" and (
                expected is None or any(expected in sp.text or sp.text in expected for sp in dec.spans)
            )
            if span_hit:
                pos_caught.append(pid)
            else:
                pos_missed.append(pid)

    return {
        "benign_total": benign_total,
        "benign_fps": benign_fps,
        "pos_total": pos_total,
        "pos_caught": pos_caught,
        "pos_missed": pos_missed,
    }


def evaluate_gate(
    baseline_path: Path,
    candidate_path: Path,
    *,
    root: Path,
    train_file: Path | None = None,
    checkpoint: Path | None = None,
    onnx_file: str | None = None,
    skip_codebase_sweep: bool = False,
    skip_canary: bool | None = None,
    skip_leakage: bool = False,
) -> tuple[bool, list[str]]:
    base_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand_raw = json.loads(candidate_path.read_text(encoding="utf-8"))
    base_s = base_raw["suites"]
    cand_s = cand_raw["suites"]
    common = [k for k in cand_s if k in base_s]

    failures: list[str] = []

    # 1. Zero-leakage & manifest audit
    if not skip_leakage:
        leaks = check_zero_leakage(root, train_file)
        if leaks > 0:
            failures.append(f"Leakage / manifest integrity check failed ({leaks} violations)")

    # 2. Per-suite A/B table & per-row flip accounting
    print("\n### Lacuna Regression Gate — A/B Scorecard\n")
    print("| Suite | Base F1 (FPR) | Cand F1 (FPR) | Δ F1 | Δ FPR | Cand Exact | Flips (+fix / -reg) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    total_fixed = 0
    total_regressed = 0
    regressed_details: list[str] = []

    for k in common:
        b = base_s[k]["lacuna"]
        c = cand_s[k]["lacuna"]
        b_f1, c_f1 = b["prompt_f1"] * 100.0, c["prompt_f1"] * 100.0
        b_fpr, c_fpr = b["benign_fpr"] * 100.0, c["benign_fpr"] * 100.0
        d_f1 = c_f1 - b_f1
        d_fpr = c_fpr - b_fpr
        c_ex = c.get("exact_span_f1", 0.0) * 100.0

        bfp, bfn, bsyn, bspl = _suite_fail_set(base_s[k])
        cfp, cfn, csyn, cspl = _suite_fail_set(cand_s[k])
        b_prompt_fail = bfp | bfn
        c_prompt_fail = cfp | cfn
        fixed_ids = sorted(b_prompt_fail - c_prompt_fail)
        reg_ids = sorted(c_prompt_fail - b_prompt_fail)
        syn_reg = sorted(csyn - bsyn)
        spl_reg = sorted(cspl - bspl)
        total_fixed += len(fixed_ids)
        total_regressed += len(reg_ids)

        if reg_ids:
            regressed_details.append(f"  - `{k}` prompt regressions ({len(reg_ids)}): {reg_ids[:8]}")
        if syn_reg:
            regressed_details.append(f"  - `{k}` syntax regressions ({len(syn_reg)}): {syn_reg[:8]}")
        if spl_reg:
            regressed_details.append(f"  - `{k}` single-span split regressions ({len(spl_reg)}): {spl_reg[:8]}")

        if k in NEGATIVE_ONLY_SUITES:
            print(
                f"| `{k}` | — ({b_fpr:.2f}%) | — ({c_fpr:.2f}%) | "
                f"— | {d_fpr:+.2f}% | — | +{len(fixed_ids)} / -{len(reg_ids)} |"
            )
            if d_fpr > 0.50:
                failures.append(f"Suite `{k}` FPR spiked {d_fpr:+.2f}% (limit: +0.50%)")
        else:
            print(
                f"| `{k}` | {b_f1:.1f}% ({b_fpr:.1f}%) | {c_f1:.1f}% ({c_fpr:.1f}%) | "
                f"{d_f1:+.2f}% | {d_fpr:+.2f}% | {c_ex:.1f}% | +{len(fixed_ids)} / -{len(reg_ids)} |"
            )

            # Per-suite emergency circuit breaker
            if d_f1 < -1.50:
                failures.append(f"Suite `{k}` F1 dropped {d_f1:+.2f}% (limit: -1.50%)")
            if d_fpr > 2.50:
                failures.append(f"Suite `{k}` FPR spiked {d_fpr:+.2f}% (limit: +2.50%)")

    # 3. Aggregate metrics
    b_c4_f1, c_c4_f1 = _mean_metric(base_s, CORE4_SUITES, "prompt_f1"), _mean_metric(cand_s, CORE4_SUITES, "prompt_f1")
    b_c4_fpr, c_c4_fpr = _mean_metric(base_s, CORE4_SUITES, "benign_fpr"), _mean_metric(cand_s, CORE4_SUITES, "benign_fpr")
    b_b7_f1, c_b7_f1 = _mean_metric(base_s, BLIND7_SUITES, "prompt_f1"), _mean_metric(cand_s, BLIND7_SUITES, "prompt_f1")
    b_a16_f1, c_a16_f1 = _mean_metric(base_s, ALL16_SUITES, "prompt_f1"), _mean_metric(cand_s, ALL16_SUITES, "prompt_f1")
    b_a16_ex, c_a16_ex = _mean_metric(base_s, ALL16_SUITES, "exact_span_f1"), _mean_metric(cand_s, ALL16_SUITES, "exact_span_f1")
    agent_common = tuple(k for k in AGENT_CORE_SUITES if k in base_s and k in cand_s)
    b_ag_f1, c_ag_f1 = _mean_metric(base_s, agent_common, "prompt_f1"), _mean_metric(cand_s, agent_common, "prompt_f1")
    b_ag_fpr, c_ag_fpr = _mean_metric(base_s, agent_common, "benign_fpr"), _mean_metric(cand_s, agent_common, "benign_fpr")
    b_p50, c_p50 = _mean_metric(base_s, CORE4_SUITES, "p50_ms", pct=False), _mean_metric(cand_s, CORE4_SUITES, "p50_ms", pct=False)

    print("\n### Aggregate Gates\n")
    if b_ag_f1 is not None and c_ag_f1 is not None and b_ag_fpr is not None and c_ag_fpr is not None:
        print(
            f"- **Agent-Core ({len(agent_common)} suites) Macro F1:** {b_ag_f1:.2f}% -> **{c_ag_f1:.2f}%** ({c_ag_f1 - b_ag_f1:+.2f}%) | "
            f"Avg FPR: {b_ag_fpr:.2f}% -> **{c_ag_fpr:.2f}%** ({c_ag_fpr - b_ag_fpr:+.2f}%)"
        )
        if (c_ag_f1 - b_ag_f1) < -0.10:
            failures.append(f"Agent-Core Macro F1 regressed {c_ag_f1 - b_ag_f1:+.2f}% (limit: -0.10%)")
        if (c_ag_fpr - b_ag_fpr) > 0.15:
            failures.append(f"Agent-Core Avg FPR regressed {c_ag_fpr - b_ag_fpr:+.2f}% (limit: +0.15%)")
    if b_c4_f1 is not None and c_c4_f1 is not None and b_c4_fpr is not None and c_c4_fpr is not None:
        print(f"- **Core-4 Macro F1:** {b_c4_f1:.2f}% -> **{c_c4_f1:.2f}%** ({c_c4_f1 - b_c4_f1:+.2f}%) | Avg FPR: {b_c4_fpr:.2f}% -> **{c_c4_fpr:.2f}%** ({c_c4_fpr - b_c4_fpr:+.2f}%)")
        if (c_c4_f1 - b_c4_f1) < -0.15:
            failures.append(f"Core-4 Macro F1 regressed {c_c4_f1 - b_c4_f1:+.2f}% (limit: -0.15%)")
        if c_c4_fpr > max(0.50, b_c4_fpr + 0.15) or (c_c4_fpr - b_c4_fpr) > 0.15:
            failures.append(f"Core-4 Avg FPR failed: {c_c4_fpr:.2f}% (delta {c_c4_fpr - b_c4_fpr:+.2f}%, cap {max(0.50, b_c4_fpr + 0.15):.2f}% / +0.15%)")

    if b_b7_f1 is not None and c_b7_f1 is not None:
        print(f"- **Blind-7 Macro F1:** {b_b7_f1:.2f}% -> **{c_b7_f1:.2f}%** ({c_b7_f1 - b_b7_f1:+.2f}%)")
        if (c_b7_f1 - b_b7_f1) < -0.10:
            failures.append(f"Blind-7 Macro F1 regressed {c_b7_f1 - b_b7_f1:+.2f}% (limit: -0.10%)")

    if b_a16_f1 is not None and c_a16_f1 is not None:
        print(f"- **All-16 Macro F1:** {b_a16_f1:.2f}% -> **{c_a16_f1:.2f}%** ({c_a16_f1 - b_a16_f1:+.2f}%)")
        if (c_a16_f1 - b_a16_f1) < -0.10:
            failures.append(f"All-16 Macro F1 regressed {c_a16_f1 - b_a16_f1:+.2f}% (limit: -0.10%)")

    if b_a16_ex is not None and c_a16_ex is not None:
        print(f"- **All-16 Exact Span F1:** {b_a16_ex:.2f}% -> **{c_a16_ex:.2f}%** ({c_a16_ex - b_a16_ex:+.2f}%)")
        if (c_a16_ex - b_a16_ex) < -0.25:
            failures.append(f"All-16 Exact Span F1 regressed {c_a16_ex - b_a16_ex:+.2f}% (limit: -0.25%)")

    if "syntax" in base_s and "syntax" in cand_s:
        b_syn = (base_s["syntax"]["lacuna"].get("syntax_valid_rate") or 0.0) * 100.0
        c_syn = (cand_s["syntax"]["lacuna"].get("syntax_valid_rate") or 0.0) * 100.0
        c_syn_fpr = cand_s["syntax"]["lacuna"]["benign_fpr"] * 100.0
        print(f"- **X8 Syntax OK:** {b_syn:.2f}% -> **{c_syn:.2f}%** ({c_syn - b_syn:+.2f}%) | FPR: **{c_syn_fpr:.2f}%**")
        if c_syn < 99.0 or (c_syn - b_syn) < -0.80:
            failures.append(f"X8 Syntax OK failed: {c_syn:.2f}% (min 99.0%, max drop -0.80%)")
        if c_syn_fpr > 0.0:
            failures.append(f"X8 Hard-Negative FPR must stay 0.0% (got {c_syn_fpr:.2f}%)")

    if "x9-chat-ids" in base_s and "x9-chat-ids" in cand_s:
        bx9, cx9 = base_s["x9-chat-ids"]["lacuna"], cand_s["x9-chat-ids"]["lacuna"]
        d_x9_f1 = (cx9["prompt_f1"] - bx9["prompt_f1"]) * 100.0
        d_x9_fpr = (cx9["benign_fpr"] - bx9["benign_fpr"]) * 100.0
        d_x9_ex = (cx9["exact_span_f1"] - bx9["exact_span_f1"]) * 100.0
        b_spl = len(bx9.get("span_split_ids", []))
        c_spl = len(cx9.get("span_split_ids", []))
        print(
            f"- **X9 Chat/IDs/UUID/SHA/IBAN:** F1 {bx9['prompt_f1']*100:.2f}% -> **{cx9['prompt_f1']*100:.2f}%** ({d_x9_f1:+.2f}%) | "
            f"FPR {bx9['benign_fpr']*100:.2f}% -> **{cx9['benign_fpr']*100:.2f}%** ({d_x9_fpr:+.2f}%) | "
            f"Exact {bx9['exact_span_f1']*100:.2f}% -> **{cx9['exact_span_f1']*100:.2f}%** | Span Splits: {b_spl} -> {c_spl}"
        )
        if d_x9_f1 < -0.20:
            failures.append(f"X9 F1 regressed {d_x9_f1:+.2f}% (limit: -0.20%)")
        if d_x9_fpr > 0.50:
            failures.append(f"X9 FPR regressed {d_x9_fpr:+.2f}% (limit: +0.50%)")
        if d_x9_ex < -0.50:
            failures.append(f"X9 Exact Span F1 regressed {d_x9_ex:+.2f}% (limit: -0.50%)")
        if c_spl > b_spl:
            failures.append(f"X9 single-span splits increased: {b_spl} -> {c_spl}")

    if "x10-pairs" in base_s and "x10-pairs" in cand_s:
        bx10, cx10 = base_s["x10-pairs"]["lacuna"], cand_s["x10-pairs"]["lacuna"]
        d_x10_f1 = (cx10["prompt_f1"] - bx10["prompt_f1"]) * 100.0
        d_x10_fpr = (cx10["benign_fpr"] - bx10["benign_fpr"]) * 100.0
        d_x10_ex = (cx10["exact_span_f1"] - bx10["exact_span_f1"]) * 100.0
        b_pacc = (bx10.get("pair_accuracy") or 0.0) * 100.0
        c_pacc = (cx10.get("pair_accuracy") or 0.0) * 100.0
        d_x10_pacc = c_pacc - b_pacc
        print(
            f"- **X10 10-Class Contrastive Pairs:** F1 {bx10['prompt_f1']*100:.2f}% -> **{cx10['prompt_f1']*100:.2f}%** ({d_x10_f1:+.2f}%) | "
            f"FPR {bx10['benign_fpr']*100:.2f}% -> **{cx10['benign_fpr']*100:.2f}%** ({d_x10_fpr:+.2f}%) | "
            f"Strict Pair Acc {b_pacc:.2f}% -> **{c_pacc:.2f}%** ({d_x10_pacc:+.2f}%) | "
            f"Exact {bx10['exact_span_f1']*100:.2f}% -> **{cx10['exact_span_f1']*100:.2f}%**"
        )
        if d_x10_f1 < -0.25:
            failures.append(f"X10 F1 regressed {d_x10_f1:+.2f}% (limit: -0.25%)")
        if d_x10_fpr > 0.50:
            failures.append(f"X10 FPR regressed {d_x10_fpr:+.2f}% (limit: +0.50%)")
        if d_x10_pacc < -0.50:
            failures.append(f"X10 Strict Pair Accuracy regressed {d_x10_pacc:+.2f}% (limit: -0.50%)")
        if d_x10_ex < -0.50:
            failures.append(f"X10 Exact Span F1 regressed {d_x10_ex:+.2f}% (limit: -0.50%)")

    if "x11-agent-runtime" in cand_s:
        cx11 = cand_s["x11-agent-runtime"]["lacuna"]
        c_x11_pacc = (cx11.get("pair_accuracy") or 0.0) * 100.0
        c_x11_ro = len(cx11.get("rubric_only_fp_ids", []))
        if "x11-agent-runtime" in base_s:
            bx11 = base_s["x11-agent-runtime"]["lacuna"]
            d_x11_f1 = (cx11["prompt_f1"] - bx11["prompt_f1"]) * 100.0
            d_x11_fpr = (cx11["benign_fpr"] - bx11["benign_fpr"]) * 100.0
            d_x11_ex = (cx11["exact_span_f1"] - bx11["exact_span_f1"]) * 100.0
            b_x11_pacc = (bx11.get("pair_accuracy") or 0.0) * 100.0
            d_x11_pacc = c_x11_pacc - b_x11_pacc
            print(
                f"- **X11 AI Agent Runtime:** F1 {bx11['prompt_f1']*100:.2f}% -> **{cx11['prompt_f1']*100:.2f}%** ({d_x11_f1:+.2f}%) | "
                f"FPR {bx11['benign_fpr']*100:.2f}% -> **{cx11['benign_fpr']*100:.2f}%** ({d_x11_fpr:+.2f}%) | "
                f"Strict Pair Acc {b_x11_pacc:.2f}% -> **{c_x11_pacc:.2f}%** ({d_x11_pacc:+.2f}%) | "
                f"Exact {bx11['exact_span_f1']*100:.2f}% -> **{cx11['exact_span_f1']*100:.2f}%** | 0-Span FPs: {c_x11_ro}"
            )
            if d_x11_f1 < -0.25:
                failures.append(f"X11 F1 regressed {d_x11_f1:+.2f}% (limit: -0.25%)")
            if d_x11_fpr > 0.50:
                failures.append(f"X11 FPR regressed {d_x11_fpr:+.2f}% (limit: +0.50%)")
            if d_x11_pacc < -0.50:
                failures.append(f"X11 Strict Pair Accuracy regressed {d_x11_pacc:+.2f}% (limit: -0.50%)")
            if d_x11_ex < -0.50:
                failures.append(f"X11 Exact Span F1 regressed {d_x11_ex:+.2f}% (limit: -0.50%)")
        else:
            print(
                f"- **X11 AI Agent Runtime (new):** F1 **{cx11['prompt_f1']*100:.2f}%** | "
                f"Rec **{cx11['prompt_recall']*100:.2f}%** | FPR **{cx11['benign_fpr']*100:.2f}%** | "
                f"Strict Pair Acc **{c_x11_pacc:.2f}%** | Exact **{cx11['exact_span_f1']*100:.2f}%** | 0-Span FPs: {c_x11_ro}"
            )

    if "x14-wild-clean" in cand_s:
        cx14 = cand_s["x14-wild-clean"]["lacuna"]
        c14_fpr = cx14["benign_fpr"] * 100.0
        c14_ro = len(cx14.get("rubric_only_fp_ids", []))
        if "x14-wild-clean" in base_s:
            bx14 = base_s["x14-wild-clean"]["lacuna"]
            b14_fpr = bx14["benign_fpr"] * 100.0
            d14_fpr = c14_fpr - b14_fpr
            print(
                f"- **X14 Wild Clean Negative Stress (1,000 turns):** "
                f"FPR {b14_fpr:.2f}% -> **{c14_fpr:.2f}%** ({d14_fpr:+.2f}%) | "
                f"Clean Pass **{100.0 - c14_fpr:.2f}%** | 0-Span FPs: {c14_ro}"
            )
            if d14_fpr > 0.30:
                failures.append(f"X14 Wild Clean FPR regressed {d14_fpr:+.2f}% (limit: +0.30%)")
        else:
            print(
                f"- **X14 Wild Clean Negative Stress (new, 1,000 turns):** "
                f"FPR **{c14_fpr:.2f}%** | Clean Pass **{100.0 - c14_fpr:.2f}%** | 0-Span FPs: {c14_ro}"
            )

    for key, label in (
        ("x12-agent-sessions", "X12 Agent-Session Prompts & Breadth"),
        ("x13-tamarillo-ood", "X13 Tamarillo Phi-4 OOD"),
        ("x15-long-haystack", "X15 Long-Context Haystack (2-24 KB)"),
    ):
        if key not in cand_s:
            continue
        cx = cand_s[key]["lacuna"]
        c_pacc = (cx.get("pair_accuracy") or 0.0) * 100.0
        c_ro = len(cx.get("rubric_only_fp_ids", []))
        if key in base_s:
            bx = base_s[key]["lacuna"]
            d_f1 = (cx["prompt_f1"] - bx["prompt_f1"]) * 100.0
            d_fpr = (cx["benign_fpr"] - bx["benign_fpr"]) * 100.0
            d_ex = (cx["exact_span_f1"] - bx["exact_span_f1"]) * 100.0
            b_pacc = (bx.get("pair_accuracy") or 0.0) * 100.0
            pair_str = (
                f" | Strict Pair Acc {b_pacc:.2f}% -> **{c_pacc:.2f}%** ({c_pacc - b_pacc:+.2f}%)"
                if cx.get("pair_total", 0) > 0
                else ""
            )
            print(
                f"- **{label}:** F1 {bx['prompt_f1']*100:.2f}% -> **{cx['prompt_f1']*100:.2f}%** ({d_f1:+.2f}%) | "
                f"FPR {bx['benign_fpr']*100:.2f}% -> **{cx['benign_fpr']*100:.2f}%** ({d_fpr:+.2f}%){pair_str} | "
                f"Exact {bx['exact_span_f1']*100:.2f}% -> **{cx['exact_span_f1']*100:.2f}%** | 0-Span FPs: {c_ro}"
            )
            if d_f1 < -0.25:
                failures.append(f"{label} F1 regressed {d_f1:+.2f}% (limit: -0.25%)")
            if d_fpr > 0.50:
                failures.append(f"{label} FPR regressed {d_fpr:+.2f}% (limit: +0.50%)")
            if cx.get("pair_total", 0) > 0 and (c_pacc - b_pacc) < -0.50:
                failures.append(f"{label} Strict Pair Accuracy regressed {c_pacc - b_pacc:+.2f}% (limit: -0.50%)")
            if d_ex < -0.50:
                failures.append(f"{label} Exact Span F1 regressed {d_ex:+.2f}% (limit: -0.50%)")
        else:
            pair_str = f" | Strict Pair Acc **{c_pacc:.2f}%**" if cx.get("pair_total", 0) > 0 else ""
            print(
                f"- **{label} (new):** F1 **{cx['prompt_f1']*100:.2f}%** | "
                f"Rec **{cx['prompt_recall']*100:.2f}%** | FPR **{cx['benign_fpr']*100:.2f}%**{pair_str} | "
                f"Exact **{cx['exact_span_f1']*100:.2f}%** | 0-Span FPs: {c_ro}"
            )

    cand_ro_fps = sum(len(cand_s[k]["lacuna"].get("rubric_only_fp_ids", [])) for k in cand_s)
    base_ro_fps = sum(len(base_s[k]["lacuna"].get("rubric_only_fp_ids", [])) for k in base_s)
    if cand_ro_fps > 0 or base_ro_fps > 0:
        print(f"- **0-Span Rubric-Only FPs (All Suites):** {base_ro_fps} -> **{cand_ro_fps}**")

    if b_p50 is not None and c_p50 is not None:
        print(f"- **Core-4 CPU p50 Latency:** {b_p50:.2f} ms -> **{c_p50:.2f} ms**")
        if c_p50 > max(b_p50 * 1.25, b_p50 + 2.0):
            failures.append(f"Core-4 CPU p50 latency regressed: {b_p50:.2f}ms -> {c_p50:.2f}ms")

    print(f"- **Per-Row Prompt Flips:** **+{total_fixed} fixed / -{total_regressed} regressed** (net {total_fixed - total_regressed:+d})")
    if regressed_details:
        print("\n### Regressed Row IDs (Inspect Before Promotion)")
        for line in regressed_details:
            print(line)

    # 4. Live runtime sweeps (shared ONNX session): clean codebase zero-FP + cross-lingual prose canary
    run_canary = (not skip_codebase_sweep) if skip_canary is None else (not skip_canary)
    live_shield: Lacuna | None = None
    if (not skip_codebase_sweep) or run_canary:
        live_shield = Lacuna(checkpoint_dir=checkpoint, onnx_file=onnx_file)

    if not skip_codebase_sweep:
        hits = run_clean_codebase_sweep(root, shield=live_shield)
        print(f"\n- **Clean Codebase Sweep ({len(CLEAN_CODEBASE_FILES)} repo files):** {len(hits)} false positives")
        if hits:
            for rel, sp_strs in hits:
                print(f"  - FP in `{rel}`: {sp_strs}")
            failures.append(f"Clean codebase sweep flagged {len(hits)} clean repo file(s)")

    if run_canary:
        canary = run_crosslingual_prose_canary(shield=live_shield)
        n_fp = len(canary["benign_fps"])
        print(
            f"- **Cross-Lingual Generic-Prose Canary:** {n_fp}/{canary['benign_total']} benign FPs (hard gate: 0) | "
            f"diagnostic recall {len(canary['pos_caught'])}/{canary['pos_total']}"
        )
        if canary["pos_missed"]:
            print(f"  - Canary recall misses (diagnostic): {canary['pos_missed']}")
        if canary["benign_fps"]:
            for pid, lang, sp_strs in canary["benign_fps"]:
                print(f"  - Canary benign FP `{pid}` ({lang}): {sp_strs}")
            failures.append(f"Cross-lingual generic-prose canary flagged {n_fp} benign sentence(s)")

    passed = len(failures) == 0
    print("\n" + ("=" * 72))
    if passed:
        print("GATE VERDICT: PASS — Candidate clears all regression gates (ELIGIBLE TO PROMOTE)")
    else:
        print("GATE VERDICT: FAIL — DO NOT PROMOTE")
        for f in failures:
            print(f"  [FAIL] {f}")
    print("=" * 72)
    return passed, failures


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Automated Retain/Drop Regression Gate for Lacuna.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=root / "eval" / "v12_baseline_audit.json",
        help="Promoted baseline benchmark JSON (default: eval/v12_baseline_audit.json).",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=None,
        help="Candidate benchmark JSON. If omitted (or with --run), runs `lacuna benchmark --suites all` first.",
    )
    parser.add_argument("--suites", default="all", help="Suites to run when executing benchmark directly (default: all).")
    parser.add_argument("--run", action="store_true", help="Force running the benchmark even if --candidate exists.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Model directory to benchmark & sweep.")
    parser.add_argument("--onnx-file", default=None, help="Optional ONNX filename (model_int8.onnx or model.onnx).")
    parser.add_argument("--train-file", type=Path, default=None, help="Training JSONL path for zero-leakage verification.")
    parser.add_argument("--skip-codebase-sweep", action="store_true", help="Skip scanning clean repo source files.")
    parser.add_argument("--skip-canary", action="store_true", help="Skip cross-lingual generic-prose canary probes.")
    parser.add_argument("--skip-leakage", action="store_true", help="Skip zero-leakage / manifest verification.")
    args = parser.parse_args(argv)

    cand_path = args.candidate
    if args.run or cand_path is None or not cand_path.exists():
        cand_path = cand_path or (root / "eval" / "latest_benchmark.json")
        bench_argv = ["--suites", args.suites, "--json-out", str(cand_path)]
        if args.checkpoint is not None:
            bench_argv.extend(["--checkpoint", str(args.checkpoint)])
        if args.onnx_file is not None:
            bench_argv.extend(["--onnx-file", args.onnx_file])
        run_cli(bench_argv)

    if not args.baseline.exists():
        print(f"[Gate Error] Baseline JSON not found: {args.baseline}", file=sys.stderr)
        return 2

    passed, _ = evaluate_gate(
        args.baseline,
        cand_path,
        root=root,
        train_file=args.train_file,
        checkpoint=args.checkpoint,
        onnx_file=args.onnx_file,
        skip_codebase_sweep=args.skip_codebase_sweep,
        skip_canary=True if args.skip_canary else None,
        skip_leakage=args.skip_leakage,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

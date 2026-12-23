"""Shared evaluation metrics for prompt-level DLP, exact-boundary span redaction, syntax preservation, and slicing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

from eval.gold_benchmark import GoldExample
from lacuna.taxonomy import DetectedSpan


@dataclass
class EvalReport:
    name: str
    total: int
    prompt_recall: float
    prompt_precision: float
    prompt_f1: float
    benign_fpr: float
    hard_negative_fpr: float
    span_recall: float
    span_precision: float
    span_f1: float
    p50_ms: float
    p95_ms: float
    bucket_scores: dict[str, float]
    language_recall: dict[str, float]
    exact_span_f1: float = 0.0
    zero_leak_rate: float = 0.0
    syntax_valid_rate: float | None = None
    prompt_fp_ids: list[str] = field(default_factory=list)
    prompt_fn_ids: list[str] = field(default_factory=list)
    syntax_fail_ids: list[str] = field(default_factory=list)
    span_split_ids: list[str] = field(default_factory=list)


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int, min_iou: float = 0.5) -> bool:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return False
    union = max(a_end, b_end) - min(a_start, b_start)
    return (inter / union) >= min_iou if union > 0 else False


def evaluate_predictions(
    name: str,
    examples: Sequence[GoldExample],
    pred_has_secret: Sequence[bool],
    pred_spans_list: Sequence[Sequence[DetectedSpan]],
    latencies_ms: Sequence[float],
    redacted_texts: Sequence[str] | None = None,
) -> EvalReport:
    tp = fp = fn = tn = 0
    hn_fp = hn_total = 0
    span_tp = span_fp = span_fn = 0
    exact_tp = exact_fp = exact_fn = 0
    zero_leak_ok = zero_leak_total = 0
    syntax_ok = syntax_total = 0
    prompt_fp_ids: list[str] = []
    prompt_fn_ids: list[str] = []
    syntax_fail_ids: list[str] = []
    span_split_ids: list[str] = []

    bucket_hits: dict[str, int] = defaultdict(int)
    bucket_totals: dict[str, int] = defaultdict(int)
    lang_tp: dict[str, int] = defaultdict(int)
    lang_pos: dict[str, int] = defaultdict(int)

    verify_syntax_fn = None
    if redacted_texts is not None:
        from eval.build_extended_suites import verify_syntax as verify_syntax_fn

    for idx_ex, (ex, pred_flag, pred_spans) in enumerate(zip(examples, pred_has_secret, pred_spans_list)):
        gold_flag = ex.has_real_secret
        bucket_totals[ex.bucket] += 1
        is_hn = ex.bucket == "benign_hard_negative" or ex.bucket.startswith("hardneg:")

        if gold_flag:
            lang_pos[ex.language] += 1
            if pred_flag:
                tp += 1
                lang_tp[ex.language] += 1
                bucket_hits[ex.bucket] += 1
            else:
                fn += 1
                prompt_fn_ids.append(ex.id)
        else:
            if pred_flag:
                fp += 1
                prompt_fp_ids.append(ex.id)
                if is_hn:
                    hn_fp += 1
            else:
                tn += 1
                bucket_hits[ex.bucket] += 1
            if is_hn:
                hn_total += 1

        if gold_flag and len(ex.spans) == 1 and len(pred_spans) > 1:
            span_split_ids.append(ex.id)

        # 1. Loose IoU >= 0.45 span matching
        matched_gold: set[int] = set()
        for ps in pred_spans:
            hit_idx = None
            for gi, gs in enumerate(ex.spans):
                if gi not in matched_gold and _spans_overlap(ps.start, ps.end, gs.start, gs.end, min_iou=0.45):
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_gold.add(hit_idx)
                span_tp += 1
            else:
                span_fp += 1
        span_fn += len(ex.spans) - len(matched_gold)

        # 2. Strict character-exact span matching (start == gold.start AND end == gold.end)
        matched_exact: set[int] = set()
        for ps in pred_spans:
            hit_idx = None
            for gi, gs in enumerate(ex.spans):
                if gi not in matched_exact and ps.start == gs.start and ps.end == gs.end:
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_exact.add(hit_idx)
                exact_tp += 1
            else:
                exact_fp += 1
        exact_fn += len(ex.spans) - len(matched_exact)

        # 3. Zero-leak & real-parser syntax preservation verification
        if redacted_texts is not None and gold_flag and ex.spans:
            red = redacted_texts[idx_ex]
            zero_leak_total += 1
            if all(gs.text not in red for gs in ex.spans if len(gs.text) >= 4):
                zero_leak_ok += 1
            if verify_syntax_fn is not None and ex.bucket.startswith("syntax:"):
                fmt = ex.bucket.split(":", 1)[1]
                syntax_total += 1
                ok, _ = verify_syntax_fn(fmt, red)
                if ok:
                    syntax_ok += 1
                else:
                    syntax_fail_ids.append(ex.id)

    prompt_recall = tp / max(1, tp + fn)
    prompt_precision = tp / max(1, tp + fp)
    prompt_f1 = 2 * prompt_recall * prompt_precision / max(1e-9, prompt_recall + prompt_precision)
    benign_fpr = fp / max(1, fp + tn)
    hard_neg_fpr = hn_fp / max(1, hn_total)

    span_recall = span_tp / max(1, span_tp + span_fn)
    span_precision = span_tp / max(1, span_tp + span_fp)
    span_f1 = 2 * span_recall * span_precision / max(1e-9, span_recall + span_precision)

    ex_rec = exact_tp / max(1, exact_tp + exact_fn)
    ex_prec = exact_tp / max(1, exact_tp + exact_fp)
    exact_span_f1 = 2 * ex_rec * ex_prec / max(1e-9, ex_rec + ex_prec)

    zero_leak_rate = zero_leak_ok / max(1, zero_leak_total) if zero_leak_total > 0 else 0.0
    syntax_valid_rate = round(syntax_ok / syntax_total, 4) if syntax_total > 0 else None

    sorted_lat = sorted(latencies_ms) if latencies_ms else [0.0]
    p50 = sorted_lat[int(0.50 * (len(sorted_lat) - 1))]
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))]

    bucket_scores = {
        b: round(bucket_hits[b] / max(1, bucket_totals[b]), 4)
        for b in sorted(bucket_totals.keys())
    }
    language_recall = {
        lang: round(lang_tp[lang] / max(1, lang_pos[lang]), 4)
        for lang in sorted(lang_pos.keys())
    }

    return EvalReport(
        name=name,
        total=len(examples),
        prompt_recall=round(prompt_recall, 4),
        prompt_precision=round(prompt_precision, 4),
        prompt_f1=round(prompt_f1, 4),
        benign_fpr=round(benign_fpr, 4),
        hard_negative_fpr=round(hard_neg_fpr, 4),
        span_recall=round(span_recall, 4),
        span_precision=round(span_precision, 4),
        span_f1=round(span_f1, 4),
        p50_ms=round(p50, 2),
        p95_ms=round(p95, 2),
        bucket_scores=bucket_scores,
        language_recall=language_recall,
        exact_span_f1=round(exact_span_f1, 4),
        zero_leak_rate=round(zero_leak_rate, 4),
        syntax_valid_rate=syntax_valid_rate,
        prompt_fp_ids=prompt_fp_ids,
        prompt_fn_ids=prompt_fn_ids,
        syntax_fail_ids=syntax_fail_ids,
        span_split_ids=span_split_ids,
    )


def format_report_summary(r: EvalReport) -> str:
    syn = f" | SyntaxValid: {r.syntax_valid_rate*100:5.1f}%" if r.syntax_valid_rate is not None else ""
    lines = [
        f"=== {r.name} (n={r.total}) ===",
        f"  Prompt Recall: {r.prompt_recall*100:5.1f}% | Precision: {r.prompt_precision*100:5.1f}% | F1: {r.prompt_f1*100:5.1f}%",
        f"  Benign FPR:    {r.benign_fpr*100:5.1f}% | Hard-Neg FPR: {r.hard_negative_fpr*100:5.1f}%",
        f"  Span Redact:   IoU-F1 {r.span_f1*100:5.1f}% | Exact-F1 {r.exact_span_f1*100:5.1f}% | ZeroLeak {r.zero_leak_rate*100:5.1f}%{syn}",
        f"  Latency:       p50={r.p50_ms:.2f}ms | p95={r.p95_ms:.2f}ms",
        f"  Buckets (Acc): {r.bucket_scores}",
        f"  Lang Recall:   {r.language_recall}",
    ]
    return "\n".join(lines)

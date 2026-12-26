"""Unit tests for label-preserving online invariance augmentations and corpus hygiene."""

from __future__ import annotations

import random

from training.augmentations import OnlineInvarianceAugmentor
from training.synthetic_webdev import TrainExample, TrainSpan


def _make_example(text: str, spans: list[tuple[str, str]]) -> TrainExample:
    t_spans: list[TrainSpan] = []
    cursor = 0
    for val, lbl in spans:
        idx = text.index(val, cursor)
        t_spans.append(TrainSpan(start=idx, end=idx + len(val), label=lbl))
        cursor = idx + len(val)
    has_sec = int(bool(t_spans))
    return TrainExample(
        id="aug_test",
        language="en",
        category="unit_test",
        text=text,
        spans=tuple(t_spans),
        rubric=(has_sec, 0, 0, 0),
        source="unit_test",
    )


def test_newline_augmentation_is_symmetric_and_offset_exact() -> None:
    aug = OnlineInvarianceAugmentor(p_newline=1.0, p_symbol_pw=0.0, p_punct=0.0)
    pos = _make_example('password: "cobalt-glacier-422" # prod', [("cobalt-glacier-422", "GENERIC_PASSWORD_SECRET")])
    neg = _make_example("request_id: f47ac10b-58cc-4372-a567-0e02b2c3d479", [])

    saw_trailing_nl = False
    saw_leading_nl = False
    saw_crlf = False
    saw_trailing_space = False
    for seed in range(200):
        out_p = aug.augment_example(pos, random.Random(seed))
        out_n = aug.augment_example(neg, random.Random(seed))
        # Exact secret span preserved regardless of leading or trailing whitespace/newline
        assert len(out_p.spans) == 1
        sp = out_p.spans[0]
        assert out_p.text[sp.start : sp.end] == "cobalt-glacier-422"
        assert out_n.spans == ()
        if out_p.text.endswith("\r\n"):
            saw_crlf = True
        elif out_p.text.endswith("\n"):
            saw_trailing_nl = True
        elif out_p.text.endswith(" "):
            saw_trailing_space = True
        if out_p.text.startswith("\n"):
            saw_leading_nl = True

    assert saw_trailing_nl and saw_leading_nl and saw_crlf and saw_trailing_space


def test_symbol_password_augmentation_shifts_downstream_spans_cleanly() -> None:
    aug = OnlineInvarianceAugmentor(p_newline=0.0, p_symbol_pw=1.0, p_punct=0.0)
    gh_tok = "gh" + "p_v8K2mQ9xR4pL7nW3cF6hJ0yB5tD1zE8uA4sG"
    ex = _make_example(
        f'password="AlphaBravo99" token="{gh_tok}"',
        [
            ("AlphaBravo99", "GENERIC_PASSWORD_SECRET"),
            (gh_tok, "DEV_CICD_TOKEN"),
        ],
    )
    saw_bang = False
    saw_infix = False
    for seed in range(150):
        out = aug.augment_example(ex, random.Random(seed))
        assert len(out.spans) == 2
        pw_sp, tok_sp = out.spans
        pw_txt = out.text[pw_sp.start : pw_sp.end]
        tok_txt = out.text[tok_sp.start : tok_sp.end]
        # Second span (fixed-prefix token) must remain completely intact and exact
        assert tok_txt == gh_tok
        # Quotes surrounding the password must stay outside the span
        assert out.text[pw_sp.start - 1] == '"'
        assert out.text[pw_sp.end] == '"'
        if pw_txt.startswith("!"):
            saw_bang = True
        if "&&" in pw_txt:
            saw_infix = True
    assert saw_bang and saw_infix


def test_symbol_augmentation_never_mutates_uuids_hex_or_prefixed_tokens() -> None:
    aug = OnlineInvarianceAugmentor(p_newline=0.0, p_symbol_pw=1.0, p_punct=0.0)
    uuid_val = "666d1231-11c5-4128-84f9-5b79e4a719d3"
    ex_uuid = _make_example(f'api_key: "{uuid_val}"', [(uuid_val, "GENERIC_PASSWORD_SECRET")])
    for seed in range(50):
        out = aug.augment_example(ex_uuid, random.Random(seed))
        assert out.text == ex_uuid.text
        assert out.spans == ex_uuid.spans


def test_deterministic_augment_corpus() -> None:
    aug = OnlineInvarianceAugmentor(p_newline=0.5, p_symbol_pw=0.5, p_punct=0.5)
    exs = [
        _make_example("my password is SecretValue42", [("SecretValue42", "GENERIC_PASSWORD_SECRET")]),
        _make_example("this is a clean log line", []),
    ]
    a = aug.augment_corpus(exs, seed=77)
    b = aug.augment_corpus(exs, seed=77)
    assert [(x.text, x.spans) for x in a] == [(x.text, x.spans) for x in b]


def test_multibyte_utf8_offset_preservation_under_augmentation() -> None:
    """Multi-byte emoji + CJK prefixes must stay byte- and char-offset exact under all augmentations."""
    import re

    aug = OnlineInvarianceAugmentor(p_newline=1.0, p_symbol_pw=1.0, p_punct=1.0)
    secret = "AmberRidge74"
    ex = _make_example(f"🔐 本番パスワード: {secret} です", [(secret, "GENERIC_PASSWORD_SECRET")])
    for seed in range(100):
        out = aug.augment_example(ex, random.Random(seed))
        assert len(out.spans) == 1
        sp = out.spans[0]
        span_text = out.text[sp.start : sp.end]
        assert re.sub(r"[^A-Za-z0-9]", "", span_text) == secret
        assert out.text[sp.start - 2 : sp.start] == ": "
        assert out.text[sp.end : sp.end + 3] == " です"


def test_fake_int8_linear_reduce_range_bounds_when_torch_installed() -> None:
    """Verify FakeInt8Linear(reduce_range=True) matches 7-bit [-64, 63] per-channel ONNX quantization."""
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    import torch
    from lacuna.crf_model import FakeInt8Linear

    base = torch.nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        base.weight.copy_(torch.linspace(-2.0, 2.0, 32).view(4, 8))
    q7 = FakeInt8Linear(base, quantize_activations=False, reduce_range=True)
    q8 = FakeInt8Linear(base, quantize_activations=False, reduce_range=False)
    assert q7.reduce_range is True
    assert q8.reduce_range is False
    # Probing with identity input directly yields the exact fake-quantized weight matrix
    eye = torch.eye(8)
    w_q7 = q7(eye).T
    w_q8 = q8(eye).T
    w_scale_7 = base.weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 63.0
    q_int_7 = (w_q7 / w_scale_7).round()
    assert int(q_int_7.min().item()) >= -64
    assert int(q_int_7.max().item()) <= 63
    # 7-bit quantization grid must differ slightly from 8-bit quantization grid on ramp weights
    assert not torch.allclose(w_q7, w_q8, atol=1e-4)
    # Full dynamic activation+weight forward path stays finite and gradient-enabled
    q7_act = FakeInt8Linear(base, quantize_activations=True, reduce_range=True)
    x = torch.randn(2, 8, requires_grad=True)
    y = q7_act(x)
    assert y.shape == (2, 4) and torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_training_common_utilities_and_language_balance_audit(tmp_path) -> None:
    """Verify `training.common` helpers stay zero-PyTorch-compatible and detect English-heavy corpus drift."""
    import json

    from training.common import (
        LengthGroupedBatchSampler,
        build_token_char_targets,
        crop_long_doc_around_spans,
        summarize_corpus_languages,
    )

    # 1. Corpus language balance summary detects below-floor English-heavy drift vs balanced mix
    skewed = tmp_path / "skewed.jsonl"
    skewed.write_text(
        "\n".join(
            [json.dumps({"text": f"en row {i}", "language": "en"}) for i in range(9)]
            + [json.dumps({"text": "de row 0", "language": "de"})]
        )
        + "\n",
        encoding="utf-8",
    )
    s_skew = summarize_corpus_languages(skewed)
    assert s_skew["total"] == 10
    assert s_skew["en_count"] == 9 and s_skew["non_en_count"] == 1
    assert s_skew["below_recommended_floor"] is True

    balanced = tmp_path / "balanced.jsonl"
    balanced.write_text(
        "\n".join(
            [json.dumps({"text": f"en row {i}", "language": "en"}) for i in range(6)]
            + [json.dumps({"text": f"de row {i}", "language": "de"}) for i in range(2)]
            + [json.dumps({"text": f"ja row {i}", "language": "ja"}) for i in range(2)]
        )
        + "\n",
        encoding="utf-8",
    )
    s_bal = summarize_corpus_languages(balanced)
    assert s_bal["non_en_count"] == 4
    assert s_bal["below_recommended_floor"] is False

    # 2. Multi-KB cropping preserves exact span text
    prefix = "header line\n" * 120
    secret = "cobalt-harbor-9921!"
    suffix = "\ntrailer line" * 120
    doc = f"{prefix}PASS={secret}{suffix}"
    start = doc.index(secret)
    cropped, adj = crop_long_doc_around_spans(doc, [(start, start + len(secret), "GENERIC_PASSWORD_SECRET")], max_chars=500)
    assert len(cropped) <= 500
    assert len(adj) == 1
    assert cropped[adj[0][0] : adj[0][1]] == secret

    # 3. Length-grouped sampler visits every index once per epoch
    sampler = LengthGroupedBatchSampler([10, 50, 12, 48, 90, 95, 11], batch_size=3, seed=11)
    seen = [idx for batch in sampler for idx in batch]
    assert sorted(seen) == list(range(7))

    # 4. Per-byte UTF-8 char targets align cleanly on multi-byte prefixes
    txt = "鍵:abc!"
    offsets = [(0, 2), (2, 6)]
    tgts, msks = build_token_char_targets(txt, offsets, (TrainSpan(start=2, end=5, label="GENERIC_PASSWORD_SECRET"),), max_chars=8)
    assert msks[0][:4] == [1.0, 1.0, 1.0, 1.0] and tgts[0][:4] == [0.0, 0.0, 0.0, 0.0]
    assert msks[1][:4] == [1.0, 1.0, 1.0, 1.0] and tgts[1][:4] == [1.0, 1.0, 1.0, 0.0]


def test_check_zero_leakage_reports_language_balance_and_warns_on_drift(tmp_path, capsys) -> None:
    """`check_zero_leakage` must print language balance and warn when non-English share drops below 25%."""
    import json

    from eval.run_benchmarks import check_zero_leakage

    (tmp_path / "eval").mkdir()
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        "\n".join(
            [json.dumps({"text": f"benign line {i}", "language": "en"}) for i in range(9)]
            + [json.dumps({"text": "harmlose zeile", "language": "de"})]
        )
        + "\n",
        encoding="utf-8",
    )
    leaks = check_zero_leakage(tmp_path, train_p)
    assert leaks == 0
    out = capsys.readouterr().out
    assert "[Language Audit] train.jsonl: en=9 (90.0%), non-en=1 (10.0%) [de:1]" in out
    assert "WARNING: non-English share (10.0%) is below recommended 25% floor" in out


def test_crosslingual_generic_prose_canary_has_zero_benign_fps() -> None:
    """Generic English, non-English, and unseen-language (`nl`/`pl`) prose canary probes must produce 0 FPs."""
    from eval.regression_gate import CROSSLINGUAL_PROSE_CANARY, run_crosslingual_prose_canary

    ids = [p[0] for p in CROSSLINGUAL_PROSE_CANARY]
    assert len(ids) == len(set(ids)), "Duplicate canary probe IDs"
    res = run_crosslingual_prose_canary()
    assert res["benign_total"] >= 12
    assert res["benign_fps"] == [], f"Unexpected benign generic-prose FPs: {res['benign_fps']}"
    assert res["pos_total"] >= 6


def test_audit_corpus_stats_and_same_basin_soup_math(tmp_path) -> None:
    """Verify `audit_corpus_stats` (zero-PyTorch) and `interpolate_state_dicts` (when torch is installed)."""
    import importlib.util
    import json

    from training.common import audit_corpus_stats

    corpus = tmp_path / "mini_train.jsonl"
    rows = [
        {
            "text": "password=alpha-beta-1!",
            "language": "en",
            "source": "src_a",
            "spans": [{"start": 9, "end": 22, "label": "GENERIC_PASSWORD_SECRET"}],
            "rubric": [1, 0, 0, 0],
        },
        {
            "text": "Passwort: " + ("x" * 1600),
            "language": "de",
            "source": "src_b",
            "spans": [],
            "rubric": [0, 1, 0, 0],
        },
        {
            "text": "クリーンなテストログです",
            "language": "ja",
            "source": "src_b",
            "spans": [],
            "rubric": [0, 1, 0, 0],
        },
    ]
    corpus.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    stats = audit_corpus_stats(corpus)
    assert stats["total"] == 3
    assert stats["pos_count"] == 1 and stats["neg_count"] == 2
    assert stats["en_count"] == 1 and stats["non_en_count"] == 2
    assert stats["below_recommended_floor"] is False
    assert stats["length_chars"]["multi_window_count"] == 1
    assert stats["length_chars"]["buckets"]["1024-4095"] == 1
    assert stats["span_labels"] == {"GENERIC_PASSWORD_SECRET": 1}

    if importlib.util.find_spec("torch") is not None:
        import torch
        from training.trainer import interpolate_state_dicts

        sd_a = {"w": torch.tensor([1.0, 3.0]), "idx": torch.tensor([1, 2], dtype=torch.long)}
        sd_b = {"w": torch.tensor([5.0, 7.0]), "idx": torch.tensor([9, 9], dtype=torch.long)}
        mixed = interpolate_state_dicts(sd_a, sd_b, alpha=0.25)
        assert torch.allclose(mixed["w"], torch.tensor([4.0, 6.0]))
        assert torch.equal(mixed["idx"], sd_a["idx"])


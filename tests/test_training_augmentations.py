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

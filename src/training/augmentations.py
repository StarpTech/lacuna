"""Reusable label-preserving online stochastic invariance augmentations for Lacuna training.

Replaces one-off surface-form patches with systemic invariance across every epoch:
  1. Whitespace / newline invariance (trailing `\\n`, `\\r\\n`, space, or leading `\\n`)
     applied symmetrically to positives and negatives so `echo '...' | lacuna` matches
     `lacuna -t '...'` across all 10 secret classes and all languages.
  2. Leading-symbol & punctuation-rich password perturbation on generic password spans
     (`!`, `@`, `#`, `$`, `%`, `^`, `&`, `*`, `~`, `&&`) so CRF `B-` onset and the
     UTF-8 byte-boundary head never treat symbol-leading secrets as always `O`.
  3. Mild delimiter / terminal-punctuation jitter on single-line prose inputs.

Every transform preserves exact character span offsets and UTF-8 alignment.
"""

from __future__ import annotations

import random
import re
from dataclasses import replace

from training.synthetic_webdev import TrainExample, TrainSpan

_LEADING_SYMBOLS: tuple[str, ...] = ("!", "@", "#", "$", "%", "^", "&", "*", "~")
_INFIX_SYMBOLS: tuple[str, ...] = ("&&", "!#", "@$", "#&")

_UUID_OR_HEX_RE = re.compile(
    r"^(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{16,})$"
)
_FIXED_PREFIX_RE = re.compile(
    r"^(?:AKIA|ASIA|gh[pousr]_|sk[-_]|rk_|pk_|whsec_|xox[baprs]-|AIza|eyJ|-----BEGIN|postgres|mysql|mongo|redis|amqp|http|ftp|shpat_|glpat-|npm_|pypi-)",
    re.I,
)
_STRUCTURED_CHARS = frozenset("{}[]<>")


def _shift_spans(spans: tuple[TrainSpan, ...], pos: int, delta: int) -> tuple[TrainSpan, ...]:
    """Shift all spans strictly at/after `pos` by `delta` characters."""
    out: list[TrainSpan] = []
    for sp in spans:
        if sp.start >= pos:
            out.append(TrainSpan(start=sp.start + delta, end=sp.end + delta, label=sp.label))
        elif sp.end > pos:
            out.append(TrainSpan(start=sp.start, end=sp.end + delta, label=sp.label))
        else:
            out.append(sp)
    return tuple(out)


def _is_mutable_generic_password(text: str, sp: TrainSpan) -> bool:
    """Return True only when `sp` is a standalone generic password safe to symbol-perturb."""
    if sp.label != "GENERIC_PASSWORD_SECRET":
        return False
    val = text[sp.start : sp.end]
    if len(val) < 6 or len(val) > 40:
        return False
    if any(ch.isspace() for ch in val):
        return False
    if _UUID_OR_HEX_RE.match(val) or _FIXED_PREFIX_RE.match(val):
        return False
    # Avoid breaking JSON/XML/YAML/quote syntax right next to an unescaped quote or backslash
    if '"' in val or "'" in val or "\\" in val:
        return False
    return True


def _perturb_generic_password_span(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Inject a leading symbol (`!`, `@`, `#`, ...) or `&&` infix into one generic password span."""
    candidates = [i for i, sp in enumerate(spans) if _is_mutable_generic_password(text, sp)]
    if not candidates:
        return text, spans
    idx = rng.choice(candidates)
    sp = spans[idx]
    val = text[sp.start : sp.end]

    # Avoid colliding with YAML/JSON/code comment tokens or unquoted syntax where leading `#` starts a comment
    prev_char = text[sp.start - 1] if sp.start > 0 else ""
    in_quotes = prev_char in ('"', "'", "`")
    if rng.random() < 0.72:
        allowed_syms = _LEADING_SYMBOLS if in_quotes else ("!", "@", "$", "%", "^", "*", "~")
        # Never double up if already starts with punctuation
        if val[0].isalnum():
            sym = rng.choice(allowed_syms)
            new_val = sym + val
        else:
            return text, spans
    else:
        mid = max(2, min(len(val) - 2, rng.randint(2, max(2, len(val) - 2))))
        infix = rng.choice(_INFIX_SYMBOLS if in_quotes else ("&&", "!$", "@&"))
        new_val = val[:mid] + infix + val[mid:]

    delta = len(new_val) - len(val)
    new_text = text[: sp.start] + new_val + text[sp.end :]
    new_spans: list[TrainSpan] = []
    for i, cur in enumerate(spans):
        if i < idx:
            new_spans.append(cur)
        elif i == idx:
            new_spans.append(TrainSpan(start=cur.start, end=cur.end + delta, label=cur.label))
        else:
            new_spans.append(TrainSpan(start=cur.start + delta, end=cur.end + delta, label=cur.label))
    return new_text, tuple(new_spans)


def _perturb_whitespace_and_newline(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Apply symmetric trailing/leading newline or trailing-space invariance on single-line inputs."""
    if not text:
        return text, spans
    r = rng.random()
    if r < 0.70:
        # Most common CLI pipe shape: `echo '...' | lacuna` appends `\n`
        if not text.endswith("\n"):
            return text + "\n", spans
        return text, spans
    elif r < 0.82:
        if not text.endswith(("\n", "\r\n")):
            return text + "\r\n", spans
        return text, spans
    elif r < 0.92:
        if not text.endswith((" ", "\t", "\n")):
            return text + " ", spans
        return text, spans
    else:
        if not text.startswith("\n"):
            return "\n" + text, _shift_spans(spans, 0, 1)
        return text, spans


def _perturb_terminal_punct(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Mildly vary terminal period on single-line natural-language prose without touching structured code."""
    if "\n" in text or any(ch in text for ch in _STRUCTURED_CHARS) or "=" in text:
        return text, spans
    if not text or len(text) < 12:
        return text, spans
    if text.endswith(".") and not any(sp.end == len(text) for sp in spans):
        return text[:-1], spans
    if text[-1].isalnum() and rng.random() < 0.5:
        return text + ".", spans
    return text, spans


class OnlineInvarianceAugmentor:
    """Deterministic-per-epoch label-preserving augmentor for `TrainExample` lists."""

    def __init__(
        self,
        p_newline: float = 0.35,
        p_symbol_pw: float = 0.18,
        p_punct: float = 0.10,
    ) -> None:
        self.p_newline = p_newline
        self.p_symbol_pw = p_symbol_pw
        self.p_punct = p_punct

    def augment_example(self, ex: TrainExample, rng: random.Random) -> TrainExample:
        text = ex.text
        spans = ex.spans

        # 1. Generic password leading-symbol / infix-punctuation perturbation (positives only)
        if spans and self.p_symbol_pw > 0.0 and rng.random() < self.p_symbol_pw:
            text, spans = _perturb_generic_password_span(text, spans, rng)

        # 2. Mild prose terminal-punctuation jitter (symmetric on pos & neg)
        if self.p_punct > 0.0 and rng.random() < self.p_punct:
            text, spans = _perturb_terminal_punct(text, spans, rng)

        # 3. Whitespace / trailing-newline invariance on single-line inputs (symmetric on pos & neg)
        body = text[:-1] if text.endswith("\n") else text
        is_single_line = "\n" not in body
        if is_single_line and self.p_newline > 0.0 and rng.random() < self.p_newline:
            text, spans = _perturb_whitespace_and_newline(text, spans, rng)

        # Strict span integrity check
        n = len(text)
        for sp in spans:
            if not (0 <= sp.start < sp.end <= n):
                raise ValueError(f"Invalid augmented span {sp} for text len {n}: {text!r}")

        if text == ex.text and spans == ex.spans:
            return ex
        return replace(ex, text=text, spans=spans)

    def augment_corpus(self, examples: list[TrainExample], seed: int) -> list[TrainExample]:
        rng = random.Random(seed)
        return [self.augment_example(ex, rng) for ex in examples]

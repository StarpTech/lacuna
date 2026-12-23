"""Zero-PyTorch, Zero-Transformers ONNX Runtime + Pure-NumPy Linear-Chain CRF Engine.

Runtime dependencies: ONLY `onnxruntime`, `tokenizers` (Rust), and `numpy` (~35 MB total).
Cold startup: ~150-250 ms (vs ~1.5 s with PyTorch).
Zero regex, zero heuristics, zero outbound calls once weights are cached locally.
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from lacuna.redactor import LacunaDecision, apply_policy, join_window_spans, merge_overlapping_spans
from lacuna.taxonomy import BIO_LABELS, DetectedSpan, PolicyConfig, RUBRIC_FLAGS

# Default Hugging Face Hub repository & pinned v3 revision for zero-config auto-download.
# Overridable via LACUNA_HF_REPO / LACUNA_HF_REVISION env vars.
DEFAULT_HF_REPO = os.environ.get("LACUNA_HF_REPO", "leverage-computer/lacuna")
DEFAULT_HF_REVISION = os.environ.get("LACUNA_HF_REVISION", "def5d36229622b3fc6cae03fca6028c11c4251c7")
DEFAULT_GITHUB_REPO = os.environ.get("LACUNA_REPO", "leverage-computer/lacuna")
DEFAULT_MODEL_RELEASE_TAG = os.environ.get("LACUNA_MODEL_TAG", "model-v3")
DEFAULT_MODEL_ARCHIVE = "lacuna-model-v3.tar.gz"


def default_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "lacuna" / "v3_onnx"


def default_onnx_bundle_dir() -> Path:
    root_ckpts = Path(__file__).resolve().parents[2] / "checkpoints"
    for name in ("v3_onnx", "v2_onnx", "v1_onnx", "gen_13_onnx"):
        cand = root_ckpts / name
        if cand.exists():
            return cand
    return root_ckpts / "v3_onnx"


def _download_model_from_github_release(dest: Path) -> Path:
    """Download and SHA-256-verify the v1 QAT INT8 ONNX model bundle from GitHub Releases."""
    base_url = f"https://github.com/{DEFAULT_GITHUB_REPO}/releases/download/{DEFAULT_MODEL_RELEASE_TAG}"
    archive_url = f"{base_url}/{DEFAULT_MODEL_ARCHIVE}"
    checksums_url = f"{base_url}/checksums.txt"

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lacuna-model-") as tmpdir:
        tmp = Path(tmpdir)
        archive_path = tmp / DEFAULT_MODEL_ARCHIVE
        urllib.request.urlretrieve(archive_url, archive_path)

        # Verify SHA-256 against release checksums.txt if published alongside the archive
        try:
            checksums_text = urllib.request.urlopen(checksums_url, timeout=30).read().decode("utf-8")
            expected = None
            for line in checksums_text.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].lstrip("*") == DEFAULT_MODEL_ARCHIVE:
                    expected = parts[0]
                    break
            if expected:
                h = hashlib.sha256()
                with archive_path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                actual = h.hexdigest()
                if actual != expected:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {DEFAULT_MODEL_ARCHIVE}: expected={expected} actual={actual}"
                    )
        except urllib.error.URLError:
            pass

        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                target = (dest / member.name).resolve()
                if not str(target).startswith(str(dest.resolve())):
                    raise RuntimeError(f"Unsafe archive member path: {member.name}")
            tf.extractall(dest)
    return dest


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_bundle_checksums(dest: Path, onnx_name: str) -> None:
    cfg_path = dest / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    files_meta = cfg.get("files", {})
    for fname in (onnx_name, "crf_params.npz"):
        expected = files_meta.get(fname, {}).get("sha256")
        fpath = dest / fname
        if expected and fpath.exists():
            actual = _sha256_path(fpath)
            if actual != expected:
                raise RuntimeError(f"SHA-256 mismatch for {fname}: expected={expected} actual={actual}")


def download_model_bundle(
    repo_id: str | None = None,
    revision: str | None = None,
    target_dir: Path | None = None,
    variant: str = "int8",
) -> Path:
    """Download the v3 ONNX + CRF + Byte-Boundary model bundle (Hugging Face Hub by default, GitHub Releases fallback)."""
    dest = target_dir or default_cache_dir()
    resolved_repo = (repo_id if repo_id is not None else os.environ.get("LACUNA_HF_REPO", DEFAULT_HF_REPO)).strip()
    if not resolved_repo:
        if variant != "int8":
            raise FileNotFoundError(
                "FP32 weights require a Hugging Face Hub repo (`--repo leverage-computer/lacuna`). "
                "GitHub Releases hosts only the compact 136.5 MB QAT INT8 bundle."
            )
        return _download_model_from_github_release(dest)

    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    onnx_name = "model_int8.onnx" if variant == "int8" else "model.onnx"
    allow = [
        "config.json",
        "crf_params.npz",
        "crf_params.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        onnx_name,
    ]
    resolved_rev = revision or os.environ.get("LACUNA_HF_REVISION", DEFAULT_HF_REVISION)

    try:
        snapshot_download(
            repo_id=resolved_repo,
            revision=resolved_rev,
            local_dir=str(dest),
            allow_patterns=allow,
        )
        _verify_bundle_checksums(dest, onnx_name)
        return dest
    except Exception:
        if variant == "int8" and repo_id is None:
            return _download_model_from_github_release(dest)
        raise


def resolve_onnx_model_dir(model_dir: Path | str | None = None, auto_download: bool = True) -> Path:
    """Locate the local ONNX + CRF model bundle (explicit -> env -> repo checkout -> user cache -> HF Hub)."""
    candidates: list[Path] = []
    if model_dir is not None:
        candidates.append(Path(model_dir))
    env_dir = os.environ.get("LACUNA_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(default_onnx_bundle_dir())
    candidates.append(default_cache_dir())

    for cand in candidates:
        if (cand / "crf_params.npz").exists() and (
            (cand / "model_int8.onnx").exists() or (cand / "model.onnx").exists()
        ):
            return cand

    if auto_download:
        return download_model_bundle()

    raise FileNotFoundError(
        f"ONNX model bundle not found in any of: {[str(c) for c in candidates]}. "
        "Run `python -m lacuna.export_crf_onnx` or `lacuna download --repo <org>/<repo>`."
    )


def viterbi_decode_np(
    emissions: np.ndarray,
    transitions: np.ndarray,
    start_transitions: np.ndarray,
    end_transitions: np.ndarray,
) -> list[int]:
    """Exact 21-state Linear-Chain CRF Viterbi decoding in pure NumPy (<0.2 ms)."""
    seq_len, num_tags = emissions.shape
    score = start_transitions + emissions[0]  # [C]
    backpointers = np.empty((max(0, seq_len - 1), num_tags), dtype=np.int32)

    for t in range(1, seq_len):
        # score[:, None] + transitions -> [from_C, to_C]
        next_scores = score[:, None] + transitions
        best_prev = np.argmax(next_scores, axis=0)
        backpointers[t - 1] = best_prev
        score = next_scores[best_prev, np.arange(num_tags)] + emissions[t]

    score = score + end_transitions
    last_tag = int(np.argmax(score))
    path = [last_tag]
    for t in range(seq_len - 2, -1, -1):
        last_tag = int(backpointers[t, last_tag])
        path.append(last_tag)
    path.reverse()
    return path


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _snap_utf8_lead_chars(raw: bytes, byte_off: int) -> int:
    n = len(raw)
    b = max(0, min(byte_off, n))
    while b < n and (raw[b] & 0xC0) == 0x80:
        b += 1
    return len(raw[:b].decode("utf-8", errors="ignore"))


def _snap_utf8_trail_chars(raw: bytes, byte_end: int) -> int:
    n = len(raw)
    b = max(0, min(byte_end, n))
    while 0 < b < n and (raw[b] & 0xC0) == 0x80:
        b -= 1
    return len(raw[:b].decode("utf-8", errors="ignore"))


def viterbi_tags_to_spans_np(
    text: str,
    tag_ids: list[int],
    emissions: np.ndarray,
    offsets: list[tuple[int, int]],
    char_logits: np.ndarray | None = None,
) -> list[DetectedSpan]:
    """Convert exact CRF Viterbi BIO tags (+ optional pure-neural sub-token byte logits) into DetectedSpans."""
    probs = _softmax_1d(emissions.astype(np.float32))
    spans: list[DetectedSpan] = []
    cur_label: str | None = None
    cur_start = -1
    cur_end = -1
    cur_confs: list[float] = []
    cur_toks: list[int] = []

    def flush() -> None:
        nonlocal cur_label, cur_start, cur_end, cur_confs, cur_toks
        if cur_label is not None and 0 <= cur_start < cur_end <= len(text):
            s, e = cur_start, cur_end
            if char_logits is not None and cur_toks:
                max_c = int(char_logits.shape[1])
                half = max_c // 2
                left = 0
                right = len(cur_toks) - 1

                # Exact maximum-likelihood contiguous byte-boundary decoding on `char_logits`:
                # For Bernoulli byte logits z_k, log P(y = 1_[a,b)) = const + sum_{k=a}^{b-1} z_k.
                # Maximizing exact contiguous log-odds prevents single-byte INT8 rounding noise
                # (e.g. x86_64 AVX2 vs ARM64 NEON) from jumping over strongly negative delimiters.
                while left < right:
                    ti = cur_toks[left]
                    ts, te = offsets[ti]
                    raw = text[ts:te].encode("utf-8", errors="replace")
                    nb = len(raw)
                    if nb == 0:
                        left += 1
                        continue
                    lead_lim = half if nb > max_c else nb
                    row = char_logits[ti]
                    best_c, best_s, cur = lead_lim, 0.0, 0.0
                    for k in range(lead_lim - 1, -1, -1):
                        cur += float(row[k])
                        if cur >= best_s:
                            best_s = cur
                            best_c = k
                    if best_c >= lead_lim and nb <= max_c:
                        left += 1
                        continue
                    s = ts + _snap_utf8_lead_chars(raw, best_c)
                    break

                while right > left:
                    ti = cur_toks[right]
                    ts, te = offsets[ti]
                    raw = text[ts:te].encode("utf-8", errors="replace")
                    nb = len(raw)
                    if nb == 0:
                        right -= 1
                        continue
                    row = char_logits[ti]
                    if nb <= max_c:
                        best_c, best_s, cur = 0, 0.0, 0.0
                        for k in range(nb):
                            cur += float(row[k])
                            if cur >= best_s:
                                best_s = cur
                                best_c = k + 1
                        if best_c == 0:
                            right -= 1
                            continue
                        e = ts + _snap_utf8_trail_chars(raw, best_c)
                        break
                    else:
                        tail_n = max_c - half
                        best_c, best_s, cur = 0, 0.0, 0.0
                        for j in range(tail_n):
                            cur += float(row[half + j])
                            if cur >= best_s:
                                best_s = cur
                                best_c = j + 1
                        e = ts + _snap_utf8_trail_chars(raw, (nb - tail_n) + best_c)
                        break

                if left == right:
                    ti = cur_toks[left]
                    ts, te = offsets[ti]
                    raw = text[ts:te].encode("utf-8", errors="replace")
                    nb = len(raw)
                    row = char_logits[ti]
                    if nb == 0:
                        s, e = 0, 0
                    elif nb <= max_c:
                        best_s, best_a, best_b = 0.0, 0, 0
                        cur, cur_a = 0.0, 0
                        for k in range(nb):
                            v = float(row[k])
                            if cur + v < v:
                                cur = v
                                cur_a = k
                            else:
                                cur += v
                            if cur > best_s:
                                best_s = cur
                                best_a = cur_a
                                best_b = k + 1
                        if best_b <= best_a:
                            s, e = 0, 0
                        else:
                            s = ts + _snap_utf8_lead_chars(raw, best_a)
                            e = ts + _snap_utf8_trail_chars(raw, best_b)
                    else:
                        best_a, best_ls, cur = half, 0.0, 0.0
                        for k in range(half - 1, -1, -1):
                            cur += float(row[k])
                            if cur >= best_ls:
                                best_ls = cur
                                best_a = k
                        tail_n = max_c - half
                        best_rc, best_rs, cur = 0, 0.0, 0.0
                        for j in range(tail_n):
                            cur += float(row[half + j])
                            if cur >= best_rs:
                                best_rs = cur
                                best_rc = j + 1
                        best_b = (nb - tail_n) + best_rc
                        if best_b <= best_a:
                            s, e = 0, 0
                        else:
                            s = ts + _snap_utf8_lead_chars(raw, best_a)
                            e = ts + _snap_utf8_trail_chars(raw, best_b)
                elif left > right:
                    s, e = 0, 0

            # Strip pure whitespace from tokenizer leading-space prefixes (SentencePiece ▁)
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if e > s:
                spans.append(
                    DetectedSpan(
                        start=s,
                        end=e,
                        label=cur_label,
                        text=text[s:e],
                        confidence=float(sum(cur_confs) / max(1, len(cur_confs))),
                        source="onnx_crf",
                        encoding="raw",
                    )
                )
        cur_label = None
        cur_start = -1
        cur_end = -1
        cur_confs = []
        cur_toks = []

    limit = min(len(tag_ids), len(offsets))
    for idx in range(limit):
        s, e = offsets[idx]
        if e <= s:
            flush()
            continue
        tid = int(tag_ids[idx])
        tag = BIO_LABELS[tid]
        if tag == "O":
            flush()
            continue
        prefix, lbl = tag.split("-", 1)
        p_secret = float(1.0 - probs[idx, 0])
        if prefix == "I" and cur_label == lbl:
            cur_end = e
            cur_confs.append(p_secret)
            cur_toks.append(idx)
        elif prefix == "B" and cur_label == lbl and s == cur_end:
            cur_end = e
            cur_confs.append(p_secret)
            cur_toks.append(idx)
        else:
            flush()
            cur_label, cur_start, cur_end, cur_confs, cur_toks = lbl, s, e, [p_secret], [idx]
    flush()
    return spans


def _build_token_char_ids_np(
    text: str,
    offsets: list[tuple[int, int]],
    max_chars: int = 16,
) -> np.ndarray:
    """Zero-torch UTF-8 byte ID matrix (1, L, max_chars) for optional Char-CNN ONNX models."""
    pad_id = 256
    half = max_chars // 2
    out = np.full((1, len(offsets), max_chars), pad_id, dtype=np.int64)
    n = len(text)
    for i, (s, e) in enumerate(offsets):
        if e <= s or s < 0 or s >= n:
            continue
        raw = text[s : min(e, n)].encode("utf-8", errors="replace")
        if len(raw) > max_chars:
            raw = raw[:half] + raw[-(max_chars - half) :]
        for j, b in enumerate(raw):
            out[0, i, j] = b
    return out


class OnnxCRFEngine:
    """Zero-PyTorch Pure-Neural Secret Redactor powered by ONNX Runtime + Rust Tokenizers + NumPy CRF."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        onnx_file: str | None = None,
        max_length: int = 2048,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.model_dir = resolve_onnx_model_dir(model_dir)
        cfg_path = self.model_dir / "config.json"
        self.meta = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.max_length = int(self.meta.get("max_length", max_length))

        chosen_file = onnx_file or os.environ.get("LACUNA_ONNX_FILE") or self.meta.get("default_onnx_file", "model.onnx")
        onnx_path = self.model_dir / chosen_file
        if not onnx_path.exists():
            fallback = self.model_dir / ("model.onnx" if chosen_file != "model.onnx" else "model_int8.onnx")
            if not fallback.exists():
                raise FileNotFoundError(f"Neither {onnx_path} nor {fallback} exists.")
            onnx_path = fallback
        self.onnx_path = onnx_path
        self.device = "onnx-cpu"

        # Standalone Rust fast tokenizer + ONNX Runtime session loaded in parallel to minimize cold start!
        tok_path = self.model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Missing standalone tokenizer.json in {self.model_dir}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.log_severity_level = 3
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = intra_op_num_threads
        else:
            sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)

        def _load_tok() -> Tokenizer:
            t = Tokenizer.from_file(str(tok_path))
            t.no_truncation()
            return t

        def _load_sess() -> ort.InferenceSession:
            return ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tok = pool.submit(_load_tok)
            f_sess = pool.submit(_load_sess)
            self.tokenizer = f_tok.result()
            self.session = f_sess.result()

        self.chunk_trigger_tokens = min(self.max_length, 512)
        self.chunk_chars = 650
        self.chunk_overlap_chars = 150
        self.long_secret_chars = 64
        self.follow_chars = 300

        # Learned Linear-Chain CRF matrices (~2 KB)
        crf_npz = np.load(self.model_dir / "crf_params.npz")
        self.transitions = crf_npz["transitions"].astype(np.float32)
        self.start_transitions = crf_npz["start_transitions"].astype(np.float32)
        self.end_transitions = crf_npz["end_transitions"].astype(np.float32)
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._output_names = [out.name for out in self.session.get_outputs()]
        self.use_char_cnn = "char_ids" in self._input_names
        self.use_char_boundary = "char_logits" in self._output_names
        self.max_token_chars = int(self.meta.get("max_token_chars", 16))

    def _scan_single_window(
        self,
        text: str,
        cfg: PolicyConfig,
        enc: object | None = None,
    ) -> tuple[list[DetectedSpan], dict[str, float]]:
        if enc is None:
            enc = self.tokenizer.encode(text)
        ids = enc.ids[: self.max_length]
        mask = enc.attention_mask[: self.max_length]
        offsets = [(int(s), int(e)) for s, e in enc.offsets[: self.max_length]]

        ort_inputs: dict[str, np.ndarray] = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.asarray([mask], dtype=np.int64),
        }
        if self.use_char_cnn:
            ort_inputs["char_ids"] = _build_token_char_ids_np(text, offsets, max_chars=self.max_token_chars)

        ort_outs = self.session.run(None, ort_inputs)
        emissions = ort_outs[0][0].astype(np.float32)
        rubric_logits = ort_outs[1][0].astype(np.float32)
        char_logits = ort_outs[2][0].astype(np.float32) if (self.use_char_boundary and len(ort_outs) >= 3) else None
        rubric_probs_arr = 1.0 / (1.0 + np.exp(-np.clip(rubric_logits, -30.0, 30.0)))
        rubric = {flag: float(rubric_probs_arr[i]) for i, flag in enumerate(RUBRIC_FLAGS)}

        best_tags = viterbi_decode_np(
            emissions,
            self.transitions,
            self.start_transitions,
            self.end_transitions,
        )
        spans = viterbi_tags_to_spans_np(text, best_tags, emissions, offsets, char_logits=char_logits)

        p_real = rubric["HAS_REAL_SECRET"]
        p_decoy = rubric["PLACEHOLDER_OR_BENIGN_DECOY"]
        if p_decoy > p_real and p_decoy >= 0.50:
            spans = []
            rubric["HAS_REAL_SECRET"] = min(p_real, 0.20)
        elif p_real < cfg.min_real_secret_prob:
            spans = []
        return spans, rubric

    def _iter_sliding_windows(self, text: str) -> list[tuple[int, str]]:
        """Split arbitrarily long text into overlapping character windows aligned on line breaks when possible."""
        n = len(text)
        step = max(256, self.chunk_chars - self.chunk_overlap_chars)
        windows: list[tuple[int, str]] = []
        pos = 0
        while pos < n:
            end = min(n, pos + self.chunk_chars)
            if end < n:
                nl = text.rfind("\n", pos + step // 2, end)
                if nl > pos:
                    end = nl + 1
            windows.append((pos, text[pos:end]))
            if end >= n:
                break
            next_pos = max(pos + 1, end - self.chunk_overlap_chars)
            nl_start = text.find("\n", next_pos, end)
            if nl_start != -1 and nl_start + 1 < end:
                next_pos = nl_start + 1
            pos = next_pos
        return windows

    def _follow_long_secret(self, text: str, span: DetectedSpan, cfg: PolicyConfig) -> DetectedSpan:
        """Extend a secret that continues past the window that found it.

        A later window sees only the middle of a long key, and the model reads that as a decoy.
        So show the opening and the last part read before the unread text, until the model closes the secret.
        """
        if span.end - span.start < self.long_secret_chars:
            return span
        opening = text[span.start : min(span.start + self.chunk_overlap_chars, span.end)]
        end = span.end
        while end < len(text):
            last_read = text[max(span.start + len(opening), end - self.chunk_overlap_chars) : end]
            context = opening + last_read
            found, _ = self._scan_single_window(context + text[end : end + self.follow_chars], cfg)
            seam = len(context)
            grown = max((s.end for s in found if s.label == span.label and s.start <= seam < s.end), default=seam)
            if grown == seam:
                break
            end += grown - seam
        return replace(span, end=end, text=text[span.start : end])

    def scan(self, text: str, policy: PolicyConfig | None = None) -> LacunaDecision:
        cfg = policy or PolicyConfig()
        t0 = time.perf_counter()

        enc = self.tokenizer.encode(text)
        if len(enc.ids) <= self.chunk_trigger_tokens:
            spans, rubric = self._scan_single_window(text, cfg, enc=enc)
        else:
            all_spans: list[DetectedSpan] = []
            agg_rubric = {flag: 0.0 for flag in RUBRIC_FLAGS}
            agg_rubric["PLACEHOLDER_OR_BENIGN_DECOY"] = 1.0
            for offset, chunk in self._iter_sliding_windows(text):
                c_spans, c_rubric = self._scan_single_window(chunk, cfg)
                for sp in c_spans:
                    all_spans.append(
                        DetectedSpan(
                            start=sp.start + offset,
                            end=sp.end + offset,
                            label=sp.label,
                            text=text[sp.start + offset : sp.end + offset],
                            confidence=sp.confidence,
                            source=sp.source,
                            encoding=sp.encoding,
                        )
                    )
                for flag in ("HAS_REAL_SECRET", "OBFUSCATED_SECRET", "CRITICAL_BLOCK_TRIGGER"):
                    agg_rubric[flag] = max(agg_rubric[flag], c_rubric[flag])
                agg_rubric["PLACEHOLDER_OR_BENIGN_DECOY"] = min(
                    agg_rubric["PLACEHOLDER_OR_BENIGN_DECOY"], c_rubric["PLACEHOLDER_OR_BENIGN_DECOY"]
                )
            joined = join_window_spans(text, all_spans)
            spans = join_window_spans(text, [self._follow_long_secret(text, sp, cfg) for sp in joined])
            rubric = agg_rubric

        decision = apply_policy(text, merge_overlapping_spans(spans), rubric, cfg)
        decision.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return decision

    def redact(self, text: str, block_on_critical: bool = False) -> LacunaDecision:
        return self.scan(text, PolicyConfig(block_on_critical=block_on_critical))

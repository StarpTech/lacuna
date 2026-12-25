"""Zero-PyTorch, Zero-Transformers ONNX Runtime + Pure-NumPy Linear-Chain CRF Engine.

Runtime dependencies: ONLY `onnxruntime`, `tokenizers` (Rust), and `numpy` (~35 MB total).
Cold startup: ~150-250 ms (vs ~1.5 s with PyTorch).
Zero regex, zero heuristics, zero outbound calls once weights are cached locally.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from lacuna.fast_bpe import file_fingerprint16, load_fast_tokenizer, prune_cache_dir, runtime_cache_dir
from lacuna.redactor import LacunaDecision, apply_policy, merge_overlapping_spans
from lacuna.taxonomy import ActionMode, BIO_LABELS, DetectedSpan, PolicyConfig, RUBRIC_FLAGS


def _default_chunk_workers(intra_threads: int, n_windows: int) -> int:
    """Select chunk-level parallel worker count for multi-window scans.

    Single-window ORT intra-op scaling plateaus quickly on CPU (LayerNorm/Where/Slice overhead),
    so fanning out independent chunks across available CPU cores achieves ~2x higher throughput
    on multi-KB documents without extra ONNX sessions or memory overhead.
    """
    if n_windows <= 1:
        return 1
    env_override = os.environ.get("LACUNA_CHUNK_WORKERS", "").strip()
    if env_override:
        try:
            return max(1, min(n_windows, int(env_override)))
        except ValueError:
            pass
    if intra_threads <= 1:
        return 1
    total_cpus = os.cpu_count() or intra_threads
    return min(n_windows, min(16, max(intra_threads, total_cpus)))


def _default_intra_threads() -> int:
    """Select optimal CPU intra-op thread count (P-cores only on Apple Silicon, capped at 6)."""
    if sys.platform == "darwin":
        try:
            import ctypes

            libc = ctypes.CDLL(None)
            val = ctypes.c_int(0)
            size = ctypes.c_size_t(ctypes.sizeof(val))
            if libc.sysctlbyname(b"hw.perflevel0.physicalcpu", ctypes.byref(val), ctypes.byref(size), None, 0) == 0:
                if val.value > 0:
                    return min(6, int(val.value))
        except Exception:
            pass
    return min(6, os.cpu_count() or 4)

# Default Hugging Face Hub repository & pinned v9 revision for zero-config auto-download.
# Overridable via LACUNA_HF_REPO / LACUNA_HF_REVISION env vars.
DEFAULT_HF_REPO = os.environ.get("LACUNA_HF_REPO", "leverage-computer/lacuna")
DEFAULT_HF_REVISION = os.environ.get("LACUNA_HF_REVISION", "17e755a3c32bfcd91415d17cbf02279afaa4c1f6")
DEFAULT_GITHUB_REPO = os.environ.get("LACUNA_REPO", "leverage-computer/lacuna")
DEFAULT_MODEL_RELEASE_TAG = os.environ.get("LACUNA_MODEL_TAG", "model-v9")
DEFAULT_MODEL_ARCHIVE = "lacuna-model-v9.tar.gz"


def default_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "lacuna" / "v9_onnx"


def default_onnx_bundle_dir() -> Path:
    root_ckpts = Path(__file__).resolve().parents[2] / "checkpoints"
    for name in ("v9_onnx", "v8_onnx", "v7_onnx", "v6_onnx", "v5_onnx", "v4_onnx", "v3_onnx", "v2_onnx", "v1_onnx", "gen_13_onnx"):
        cand = root_ckpts / name
        if cand.exists():
            return cand
    return root_ckpts / "v9_onnx"


def _download_model_from_github_release(dest: Path) -> Path:
    """Download and SHA-256-verify the v1 QAT INT8 ONNX model bundle from GitHub Releases."""
    import tarfile
    import tempfile
    import urllib.error
    import urllib.request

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
    """Download the v5 ONNX + CRF + Byte-Boundary model bundle (Hugging Face Hub by default, GitHub Releases fallback)."""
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
    if seq_len <= 1:
        return [int(np.argmax(score + end_transitions))]
    backpointers = np.empty((seq_len - 1, num_tags), dtype=np.int32)
    cols = np.arange(num_tags)
    argmax = np.argmax

    for t in range(1, seq_len):
        # score[:, None] + transitions -> [from_C, to_C]
        next_scores = score[:, None] + transitions
        best_prev = argmax(next_scores, axis=0)
        backpointers[t - 1] = best_prev
        score = next_scores[best_prev, cols] + emissions[t]

    last_tag = int(argmax(score + end_transitions))
    path = [0] * seq_len
    path[seq_len - 1] = last_tag
    for t in range(seq_len - 2, -1, -1):
        last_tag = int(backpointers[t, last_tag])
        path[t] = last_tag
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
        row = emissions[idx]
        max_v = float(np.max(row))
        sum_e = float(np.sum(np.exp(row - max_v)))
        p_secret = 1.0 - math.exp(float(row[0]) - max_v) / sum_e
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
    tail = max_chars - half
    out = np.full((1, len(offsets), max_chars), pad_id, dtype=np.int64)
    out0 = out[0]
    n = len(text)
    frombuffer = np.frombuffer
    u8 = np.uint8
    for i, (s, e) in enumerate(offsets):
        if e <= s or s < 0 or s >= n:
            continue
        raw = text[s : e if e <= n else n].encode("utf-8", errors="replace")
        rlen = len(raw)
        if rlen > max_chars:
            out0[i, :half] = frombuffer(raw, dtype=u8, count=half)
            out0[i, half:] = frombuffer(raw, dtype=u8, count=tail, offset=rlen - tail)
        else:
            out0[i, :rlen] = frombuffer(raw, dtype=u8, count=rlen)
    return out


MAX_CONTEXT_CHARS = 120


def _normalize_context_prefix(context: str | None) -> str | None:
    """Normalize an optional 1-line command context header (e.g. '$ git rev-parse HEAD') into a prefix line."""
    if not context:
        return None
    first = context.split("\n", 1)[0].rstrip("\r").strip()
    if not first:
        return None
    if len(first) > MAX_CONTEXT_CHARS:
        first = first[:MAX_CONTEXT_CHARS].rstrip()
        if not first:
            return None
    return first + "\n"


def _scan_with_context_prefix(
    text: str,
    prefix: str,
    raw_spans: list[DetectedSpan],
    rubric: dict[str, float],
    cfg: PolicyConfig,
) -> tuple[list[DetectedSpan], dict[str, float]] | None:
    """Strip header-prefix offsets and return None if header bleed requires a bare fallback scan."""
    prefix_len = len(prefix)
    if any(sp.start < prefix_len for sp in raw_spans):
        return None
    body_spans: list[DetectedSpan] = []
    for sp in raw_spans:
        if sp.end <= prefix_len:
            continue
        s = max(0, sp.start - prefix_len)
        e = sp.end - prefix_len
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            body_spans.append(
                DetectedSpan(
                    start=s,
                    end=e,
                    label=sp.label,
                    text=text[s:e],
                    confidence=sp.confidence,
                    source=sp.source,
                    encoding=sp.encoding,
                )
            )
    has_confident_body = any(sp.confidence >= cfg.min_span_confidence for sp in body_spans)
    if not has_confident_body and rubric["HAS_REAL_SECRET"] >= cfg.min_real_secret_prob:
        return None
    return body_spans, rubric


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

        # Standalone fast tokenizer + ONNX Runtime session loaded in parallel to minimize cold start!
        tok_path = self.model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Missing standalone tokenizer.json in {self.model_dir}")

        self._intra_threads = intra_op_num_threads if intra_op_num_threads is not None else _default_intra_threads()

        def _make_sess_opts() -> ort.SessionOptions:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = self._intra_threads
            opts.log_severity_level = 3
            return opts

        tok_box: list[Any] = [None, None, None]  # [tokenizer, exc, crf_tuple]
        sess_box: list[Any] = [None, None]  # [session, exc]

        def _load_tok_and_crf() -> None:
            try:
                fast = load_fast_tokenizer(tok_path)
                if fast is not None:
                    tok_box[0] = fast
                else:
                    from tokenizers import Tokenizer

                    t = Tokenizer.from_file(str(tok_path))
                    t.no_truncation()
                    tok_box[0] = t
                # Load tiny ~2 KB CRF matrices while ORT initializes in parallel
                crf_npz = np.load(self.model_dir / "crf_params.npz")
                tok_box[2] = (
                    crf_npz["transitions"].astype(np.float32),
                    crf_npz["start_transitions"].astype(np.float32),
                    crf_npz["end_transitions"].astype(np.float32),
                )
            except Exception as exc:
                tok_box[1] = exc

        def _load_sess() -> None:
            try:
                cache_dir = runtime_cache_dir()
                if cache_dir is not None and self.onnx_path.suffix == ".onnx":
                    fp = file_fingerprint16(self.onnx_path)
                    arch = platform.machine().lower() or "cpu"
                    ort_ver = getattr(ort, "__version__", "unknown").replace("/", "_")
                    ort_cache = cache_dir / f"model_{fp}_{arch}_ort{ort_ver}.ort"
                    if ort_cache.exists() and ort_cache.stat().st_size > 0:
                        try:
                            opts = _make_sess_opts()
                            opts.add_session_config_entry("session.load_model_format", "ORT")
                            sess_box[0] = ort.InferenceSession(
                                str(ort_cache),
                                sess_options=opts,
                                providers=["CPUExecutionProvider"],
                            )
                            return
                        except Exception:
                            try:
                                ort_cache.unlink(missing_ok=True)
                            except OSError:
                                pass
                    # First-time load: optimize once and atomically save FlatBuffers `.ort` cache
                    tmp_ort = cache_dir / f"{ort_cache.name}.tmp.{os.getpid()}"
                    opts = _make_sess_opts()
                    opts.optimized_model_filepath = str(tmp_ort)
                    opts.add_session_config_entry("session.save_model_format", "ORT")
                    sess = ort.InferenceSession(
                        str(self.onnx_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    if tmp_ort.exists() and tmp_ort.stat().st_size > 0:
                        try:
                            os.replace(tmp_ort, ort_cache)
                            prune_cache_dir(cache_dir, "model_", ".ort", keep=4)
                        except OSError:
                            try:
                                tmp_ort.unlink(missing_ok=True)
                            except OSError:
                                pass
                    sess_box[0] = sess
                    return

                sess_box[0] = ort.InferenceSession(
                    str(self.onnx_path),
                    sess_options=_make_sess_opts(),
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                sess_box[1] = exc

        t_tok = threading.Thread(target=_load_tok_and_crf)
        t_tok.start()
        _load_sess()
        t_tok.join()
        if tok_box[1] is not None:
            raise tok_box[1]
        if sess_box[1] is not None:
            raise sess_box[1]
        self.tokenizer = tok_box[0]
        self.session = sess_box[0]

        self.chunk_trigger_tokens = min(self.max_length, 512)
        self.chunk_chars = 650
        self.chunk_overlap_chars = 150
        self._max_vocab_token_chars = int(getattr(self.tokenizer, "max_token_chars", 0))
        self._tok_lock = threading.Lock()
        self._last_chunks_scanned = 0

        self.transitions, self.start_transitions, self.end_transitions = tok_box[2]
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
        raw_offsets = enc.offsets[: self.max_length]
        offsets = raw_offsets if isinstance(raw_offsets, list) else list(raw_offsets)

        ort_inputs: dict[str, np.ndarray] = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.asarray([mask], dtype=np.int64),
        }
        if self.use_char_cnn:
            ort_inputs["char_ids"] = _build_token_char_ids_np(text, offsets, max_chars=self.max_token_chars)

        ort_outs = self.session.run(None, ort_inputs)
        em0 = ort_outs[0][0]
        emissions = em0 if em0.dtype == np.float32 else em0.astype(np.float32)
        rl0 = ort_outs[1][0]
        rubric_logits = rl0 if rl0.dtype == np.float32 else rl0.astype(np.float32)
        if self.use_char_boundary and len(ort_outs) >= 3:
            cl0 = ort_outs[2][0]
            char_logits = cl0 if cl0.dtype == np.float32 else cl0.astype(np.float32)
        else:
            char_logits = None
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

    def scan(
        self,
        text: str,
        policy: PolicyConfig | None = None,
        *,
        context: str | None = None,
    ) -> LacunaDecision:
        cfg = policy or PolicyConfig()
        t0 = time.perf_counter()

        # Optional 1-line shell command context prefix (e.g. "$ git rev-parse HEAD\n") for short
        # single-window outputs. Any header-range span or header-induced rubric-only fire cleanly
        # falls back to a bare scan of `text` so secrets inside commands never bleed into stdout.
        prefix = _normalize_context_prefix(context)
        max_single_chars = self._max_vocab_token_chars * self.chunk_trigger_tokens
        if prefix is not None:
            combined = prefix + text
            if max_single_chars == 0 or len(combined) <= max_single_chars:
                comb_enc = self.tokenizer.encode(combined)
                if len(comb_enc.ids) <= self.chunk_trigger_tokens:
                    self._last_chunks_scanned = 1
                    c_spans, c_rubric = self._scan_single_window(combined, cfg, enc=comb_enc)
                    stripped = _scan_with_context_prefix(text, prefix, c_spans, c_rubric, cfg)
                    if stripped is not None:
                        spans, rubric = stripped
                        decision = apply_policy(text, merge_overlapping_spans(spans), rubric, cfg)
                        decision.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        return decision

        # Pigeonhole shortcut: if len(text) > trigger_tokens * max_vocab_token_chars,
        # it is mathematically impossible for the full text to fit in a single window.
        if max_single_chars > 0 and len(text) > max_single_chars:
            enc = None
            is_single = False
        else:
            enc = self.tokenizer.encode(text)
            is_single = len(enc.ids) <= self.chunk_trigger_tokens

        if is_single:
            self._last_chunks_scanned = 1
            spans, rubric = self._scan_single_window(text, cfg, enc=enc)
        else:
            windows = self._iter_sliding_windows(text)
            n_windows = len(windows)
            fail_fast = cfg.mode == ActionMode.BLOCK
            workers = _default_chunk_workers(self._intra_threads, n_windows)

            def _is_chunk_hit(c_spans: list[DetectedSpan], c_rubric: dict[str, float]) -> bool:
                return (
                    c_rubric["HAS_REAL_SECRET"] >= cfg.min_real_secret_prob
                    or any(sp.confidence >= cfg.min_span_confidence for sp in c_spans)
                )

            def _scan_idx(idx: int) -> tuple[list[DetectedSpan], dict[str, float]]:
                chunk = windows[idx][1]
                with self._tok_lock:
                    c_enc = self.tokenizer.encode(chunk)
                return self._scan_single_window(chunk, cfg, enc=c_enc)

            chunk_results: list[tuple[list[DetectedSpan], dict[str, float]] | None] = [None] * n_windows
            earliest_hit = n_windows
            scanned_count = 0

            if workers > 1:
                from concurrent.futures import ThreadPoolExecutor

                state_lock = threading.Lock()
                next_idx = 0
                first_exc: BaseException | None = None

                def _worker() -> None:
                    nonlocal next_idx, earliest_hit, first_exc, scanned_count
                    while True:
                        with state_lock:
                            if first_exc is not None:
                                return
                            idx = next_idx
                            if idx >= n_windows or (fail_fast and idx > earliest_hit + 1):
                                return
                            next_idx = idx + 1
                        try:
                            c_spans, c_rubric = _scan_idx(idx)
                        except BaseException as exc:
                            with state_lock:
                                if first_exc is None:
                                    first_exc = exc
                            return
                        hit = fail_fast and _is_chunk_hit(c_spans, c_rubric)
                        with state_lock:
                            chunk_results[idx] = (c_spans, c_rubric)
                            scanned_count += 1
                            if hit and idx < earliest_hit:
                                earliest_hit = idx

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_worker) for _ in range(workers)]
                    for f in futs:
                        f.result()
                if first_exc is not None:
                    raise first_exc
            else:
                for idx in range(n_windows):
                    if fail_fast and idx > earliest_hit + 1:
                        break
                    c_spans, c_rubric = _scan_idx(idx)
                    chunk_results[idx] = (c_spans, c_rubric)
                    scanned_count += 1
                    if fail_fast and _is_chunk_hit(c_spans, c_rubric) and idx < earliest_hit:
                        earliest_hit = idx

            self._last_chunks_scanned = scanned_count
            keep_limit = min(n_windows, earliest_hit + 2) if (fail_fast and earliest_hit < n_windows) else n_windows

            all_spans: list[DetectedSpan] = []
            agg_rubric = {flag: 0.0 for flag in RUBRIC_FLAGS}
            agg_rubric["PLACEHOLDER_OR_BENIGN_DECOY"] = 1.0
            for idx in range(keep_limit):
                offset = windows[idx][0]
                res = chunk_results[idx]
                assert res is not None
                c_spans, c_rubric = res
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
            spans = all_spans
            rubric = agg_rubric

        decision = apply_policy(text, merge_overlapping_spans(spans), rubric, cfg)
        decision.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return decision

    def redact(
        self,
        text: str,
        block_on_critical: bool = False,
        *,
        context: str | None = None,
    ) -> LacunaDecision:
        return self.scan(text, PolicyConfig(block_on_critical=block_on_critical), context=context)

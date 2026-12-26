#!/usr/bin/env python3
"""Lacuna pre-inference secret guard MCP server for OpenAI Codex plugins.

Zero external dependencies (Python 3.8+ standard library only) and zero secret
regexes: all detection and redaction comes strictly from the local `lacuna`
pure-neural CLI binary (keeping a single persistent `lacuna --serve` worker warm
in RAM for ~6-15 ms scans).

Supports interactive in-editor confirmation via MCP `elicitation/create` when
the Codex client advertises elicitation support, with per-session SHA-256
false-positive memory (never storing or logging raw secrets).
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import unquote, urlsplit

SERVER_NAME = "lacuna"
SERVER_VERSION = "1.6.0"
SUPPORTED_PROTOCOL_VERSION = "2025-06-18"

MIN_SCAN_LENGTH = 4
MAX_SCAN_CHARS = 150_000
INSTALL_CMD = (
    "curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh"
)

OPT_BLOCK_PROMPT = "Block prompt"
OPT_REDACT_CONTINUE = "Redact & continue"
OPT_WITHHOLD = "Withhold from Codex"
OPT_FALSE_POSITIVE = "Continue (false positive)"

VALID_MODES = ("ask", "redact", "block")
VALID_HEADLESS = ("block", "redact")


def _clean_mode(val: Optional[str], default: str = "ask") -> str:
    s = (val or "").strip().lower()
    return s if s in VALID_MODES else default


def _clean_headless(val: Optional[str], default: str = "block") -> str:
    s = (val or "").strip().lower()
    return s if s in VALID_HEADLESS else default


def _clean_bool(val: Optional[str], default: bool = True) -> bool:
    if val is None or val == "":
        return default
    return val.strip().lower() not in ("0", "false", "no", "off")


def resolve_lacuna_binary(configured_path: str = "") -> Optional[Tuple[str, str]]:
    """Locate the local `lacuna` CLI binary across configured path, PATH, and standard dirs."""
    candidates: List[str] = []
    if configured_path.strip():
        candidates.append(configured_path.strip())

    on_path = shutil.which("lacuna")
    if on_path:
        candidates.append(on_path)

    home = os.path.expanduser("~")
    for p in (
        os.path.join(home, ".local", "bin", "lacuna"),
        os.path.join(home, ".cargo", "bin", "lacuna"),
        "/opt/homebrew/bin/lacuna",
        "/usr/local/bin/lacuna",
    ):
        if p not in candidates:
            candidates.append(p)

    for bin_path in candidates:
        if os.path.sep in bin_path and not os.path.isfile(bin_path):
            continue
        try:
            proc = subprocess.run(
                [bin_path, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                version = (proc.stdout or proc.stderr or "").strip() or "lacuna"
                return (bin_path, version)
        except Exception:
            continue
    return None


class WarmLacunaClient:
    """Thread-safe persistent `lacuna --serve` client with transparent single-retry crash respawn."""

    def __init__(self, configured_binary: str = "") -> None:
        self.configured_binary = configured_binary
        self._lock = threading.Lock()
        self.bin_path: Optional[str] = None
        self.bin_version: str = ""
        self._proc: Optional[subprocess.Popen] = None
        self._next_id: int = 1
        self.warm_scans: int = 0
        self.last_latency_ms: Optional[float] = None

    def ensure_binary(self) -> Optional[str]:
        if self.bin_path:
            return self.bin_path
        found = resolve_lacuna_binary(self.configured_binary)
        if found:
            self.bin_path, self.bin_version = found
            return self.bin_path
        return None

    def prewarm_async(self) -> None:
        def _bg() -> None:
            with self._lock:
                bin_path = self.ensure_binary()
                if bin_path and self._proc is None:
                    try:
                        self._start_serve_locked(bin_path)
                    except Exception:
                        pass

        t = threading.Thread(target=_bg, name="lacuna-prewarm", daemon=True)
        t.start()

    def _close_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _start_serve_locked(self, bin_path: str) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._close_proc_locked()
        proc = subprocess.Popen(
            [bin_path, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        handshake = None
        if ready_line:
            try:
                handshake = json.loads(ready_line)
            except Exception:
                handshake = None
        if not isinstance(handshake, dict) or handshake.get("ready") is not True:
            self._proc = proc
            self._close_proc_locked()
            raise RuntimeError(
                f"lacuna --serve handshake failed (requires lacuna >= 1.3.0; install via: {INSTALL_CMD})"
            )
        self._proc = proc

    def _normalize(self, parsed: Dict[str, Any], original_text: str) -> Dict[str, Any]:
        findings = parsed.get("findings")
        if not isinstance(findings, list):
            findings = []
        sanitized = parsed.get("sanitized_text")
        if not isinstance(sanitized, str):
            sanitized = original_text
        if len(original_text) > MAX_SCAN_CHARS:
            sanitized = sanitized + original_text[MAX_SCAN_CHARS:]
        latency = parsed.get("latency_ms")
        latency_f = float(latency) if isinstance(latency, (int, float)) else None
        if latency_f is not None:
            self.last_latency_ms = latency_f
        return {
            "action": str(parsed.get("action") or "allow"),
            "sanitized_text": sanitized,
            "findings": findings,
            "latency_ms": latency_f,
            "warm": True,
        }

    def scan(
        self,
        text: str,
        count_stat: bool = True,
        mode: str = "redact",
        context: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        payload = text[:MAX_SCAN_CHARS] if len(text) > MAX_SCAN_CHARS else text
        scan_mode = "block" if mode == "block" else "redact"
        with self._lock:
            bin_path = self.ensure_binary()
            if not bin_path:
                return None

            for attempt in range(2):
                if self._proc is None or self._proc.poll() is not None:
                    self._start_serve_locked(bin_path)
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                req_id = self._next_id
                self._next_id += 1
                try:
                    req_obj: Dict[str, Any] = {
                        "id": req_id,
                        "text": payload,
                        "mode": scan_mode,
                    }
                    if context:
                        req_obj["context"] = context
                    req_line = json.dumps(req_obj, ensure_ascii=False)
                    self._proc.stdin.write(req_line + "\n")
                    self._proc.stdin.flush()
                    resp_line = self._proc.stdout.readline()
                    if not resp_line:
                        self._close_proc_locked()
                        if attempt == 0:
                            continue
                        raise RuntimeError("lacuna warm worker exited unexpectedly")
                    parsed = json.loads(resp_line)
                    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
                        raise RuntimeError("lacuna worker error: " + parsed["error"])
                    if count_stat:
                        self.warm_scans += 1
                    return self._normalize(parsed, text)
                except Exception:
                    self._close_proc_locked()
                    if attempt == 0:
                        continue
                    raise
            raise RuntimeError("lacuna warm worker unavailable")

    def status_string(self) -> str:
        with self._lock:
            last = (
                f", last {self.last_latency_ms:.1f} ms"
                if isinstance(self.last_latency_ms, float)
                else ""
            )
            if self._proc is not None and self._proc.poll() is None:
                return f"warm worker ready (pid {self._proc.pid}, {self.warm_scans} scan(s){last})"
            return "warm worker (starts on first scan)"

    def close(self) -> None:
        with self._lock:
            self._close_proc_locked()


def filter_session_allowed(
    scan: Dict[str, Any], allowed_hashes: Set[str]
) -> Tuple[List[Dict[str, Any]], bool]:
    if scan.get("action") == "allow":
        return ([], False)
    findings = scan.get("findings") or []
    if len(findings) == 0:
        return ([], True)
    active = []
    for f in findings:
        h = f.get("secret_sha256_prefix") if isinstance(f, dict) else ""
        if not isinstance(h, str) or not h or h not in allowed_hashes:
            active.append(f)
    return (active, len(active) > 0)


def remember_allowed_findings(findings: List[Dict[str, Any]], allowed_hashes: Set[str]) -> int:
    added = 0
    for f in findings:
        h = f.get("secret_sha256_prefix") if isinstance(f, dict) else ""
        if isinstance(h, str) and h and h not in allowed_hashes:
            allowed_hashes.add(h)
            added += 1
    return added


_GUTTER_RE = re.compile(r"^\s*(\d+)(?:→|\|\s|\t)(.*)$")
_REDACTED_TAG_RE = re.compile(r"<REDACTED_[A-Z0-9_]+>")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]")
_ARG_SEP_RE = re.compile(r"[\s=:/'\"]")


def format_label(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return "secret"
    return raw.strip().lower().replace("_", " ")


def summarize_findings(findings: List[Dict[str, Any]]) -> str:
    if not findings:
        return "suspected secret"
    labels: List[str] = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        lbl = format_label(f.get("label"))
        if lbl not in labels:
            labels.append(lbl)
    if not labels:
        return "suspected secret"
    return ", ".join(labels[:3]) + (f" +{len(labels) - 3}" if len(labels) > 3 else "")


def _strip_read_gutter(s: str) -> Tuple[str, Optional[int], int]:
    m = _GUTTER_RE.match(s)
    if not m:
        return s, None, 0
    line_no = int(m.group(1))
    body = m.group(2)
    return body, (line_no if line_no >= 1 else None), len(s) - len(body)


def _mask_line_slice(
    text: str,
    line_start: int,
    line_end: int,
    valid_all: List[Dict[str, Any]],
    focus_start: Optional[int],
) -> Tuple[str, Optional[int], int]:
    parts: List[str] = []
    cursor = line_start
    focus_pos = -1
    for other in valid_all:
        os_idx = max(other["start"], line_start)
        oe_idx = min(other["end"], line_end)
        if oe_idx <= line_start or os_idx >= line_end or os_idx >= oe_idx:
            continue
        if os_idx > cursor:
            parts.append(text[cursor:os_idx])
        if focus_start is not None and other["start"] == focus_start and focus_pos == -1:
            focus_pos = sum(len(p) for p in parts)
        parts.append("<REDACTED>")
        cursor = max(cursor, oe_idx)
    if cursor < line_end:
        parts.append(text[cursor:line_end])

    without_gutter, gutter_line, stripped = _strip_read_gutter("".join(parts))
    adj_focus = max(0, focus_pos - stripped) if focus_pos >= 0 else -1
    clean = " ".join(without_gutter.replace("\r", " ").replace("\t", " ").split())
    return clean, gutter_line, adj_focus


def format_finding_previews(
    text: str,
    all_findings: List[Dict[str, Any]],
    active_findings: List[Dict[str, Any]],
    base_line: int = 1,
    always_show_line: bool = False,
) -> str:
    """Build concise, human-friendly, zero-raw-secret line previews (no SHA clutter)."""
    if not text or not active_findings:
        return ""
    valid_all = sorted(
        [
            f
            for f in (all_findings or active_findings)
            if isinstance(f, dict)
            and isinstance(f.get("start"), int)
            and isinstance(f.get("end"), int)
            and f["start"] >= 0
            and f["end"] > f["start"]
        ],
        key=lambda f: f["start"],
    )
    eff_base = base_line if isinstance(base_line, int) and base_line >= 1 else 1
    show_line = always_show_line or ("\n" in text) or eff_base > 1

    lines: List[str] = []
    n_chars = len(text)
    for f in active_findings[:3]:
        if not isinstance(f, dict):
            continue
        start = f.get("start")
        end = f.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
            continue
        start = min(start, n_chars)
        rel_line = text.count("\n", 0, start)
        prev_nl = text.rfind("\n", 0, start)
        line_start = 0 if prev_nl == -1 else prev_nl + 1
        next_nl = text.find("\n", start)
        line_end = n_chars if next_nl == -1 else next_nl

        clean, gutter_line, focus_pos = _mask_line_slice(
            text, line_start, line_end, valid_all, f["start"]
        )
        snippet = clean
        if len(clean) > 84:
            center = focus_pos if focus_pos >= 0 else 0
            w_start = max(0, center - 28)
            w_end = min(len(clean), w_start + 84)
            snippet = (
                ("…" if w_start > 0 else "")
                + clean[w_start:w_end].strip()
                + ("…" if w_end < len(clean) else "")
            )

        non_secret = _NON_ALNUM_RE.sub("", clean.replace("<REDACTED>", ""))
        after_hint = ""
        if len(non_secret) < 6 and line_start > 0:
            scan_end = line_start - 1
            for _ in range(2):
                if scan_end <= 0:
                    break
                p_nl = text.rfind("\n", 0, scan_end)
                p_start = 0 if p_nl == -1 else p_nl + 1
                prev_clean, _, _ = _mask_line_slice(text, p_start, scan_end, valid_all, None)
                if prev_clean:
                    short_prev = (
                        prev_clean[:35].rstrip() + "…" if len(prev_clean) > 36 else prev_clean
                    )
                    after_hint = f" (after: {short_prev})"
                    break
                scan_end = p_start - 1 if p_start > 0 else 0

        lbl = format_label(f.get("label"))
        span_len = max(1, end - start)
        line_no = gutter_line if gutter_line is not None else (eff_base + rel_line)
        meta = (
            f"Line {line_no} ({lbl}, {span_len} chars)"
            if show_line
            else f"{lbl} ({span_len} chars)"
        )
        lines.append(f"• {meta}: {snippet}{after_hint}")
    if len(active_findings) > 3:
        lines.append(f"• (+{len(active_findings) - 3} more)")
    return "\n".join(lines)


def build_elicitation_message(
    target_desc: str,
    findings: List[Dict[str, Any]],
    text: str = "",
    all_findings: Optional[List[Dict[str, Any]]] = None,
    base_line: int = 1,
    always_show_line: bool = False,
) -> str:
    count = len(findings)
    noun = "1 secret" if count == 1 else (f"{count} secrets" if count > 1 else "a suspected secret")
    headline = f"Lacuna found {noun} in {target_desc} before sending to Codex"
    previews = format_finding_previews(
        text,
        all_findings if all_findings is not None else findings,
        findings,
        base_line=base_line,
        always_show_line=always_show_line,
    )
    if previews:
        return f"{headline}:\n{previews}\nHow would you like to proceed?"
    return f"{headline}. How would you like to proceed?"


_NON_TEXT_MCP_BLOCK_TYPES = frozenset({"image", "audio", "video", "resource_link"})
_BINARY_MIME_PREFIXES = ("image/", "audio/", "video/", "font/")
_BINARY_PROBE_LIMIT = 8192


def is_binary_media_type(mime: Any) -> bool:
    """Return True only for explicitly non-text media MIME types (images, audio, video, fonts, PDF).

    Everything else (including `application/octet-stream` or omitted MIME on dotfiles like `.env`)
    is decided by strict UTF-8 text decoding rather than a brittle MIME/extension whitelist.
    """
    if not isinstance(mime, str):
        return False
    base = mime.split(";", 1)[0].strip().lower()
    if not base:
        return False
    if base == "application/pdf":
        return True
    return base.startswith(_BINARY_MIME_PREFIXES)


def is_likely_text(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    sample = val[:_BINARY_PROBE_LIMIT]
    if not sample:
        return True
    if "\x00" in sample:
        return False
    ctrl = sum(
        1
        for ch in sample
        if ord(ch) < 32 and ch not in ("\t", "\n", "\x0b", "\x0c", "\r", "\x1b")
    )
    return (ctrl / len(sample)) <= 0.02


def _decode_text_data_uri(uri: Any, fallback_mime: Any = None) -> str:
    if not isinstance(uri, str) or not uri.startswith("data:"):
        return ""
    comma = uri.find(",")
    if comma == -1:
        return ""
    meta = uri[5:comma]
    payload = uri[comma + 1 :]
    is_b64 = False
    mime = ""
    for part in (p.strip() for p in meta.split(";") if p.strip()):
        if part.lower() == "base64":
            is_b64 = True
        elif not mime and "=" not in part:
            mime = part
    eff_mime = mime or (fallback_mime if isinstance(fallback_mime, str) and fallback_mime.strip() else "")
    if is_binary_media_type(eff_mime):
        return ""
    try:
        if is_b64:
            text = base64.b64decode(payload).decode("utf-8", errors="strict")
        else:
            text = unquote(payload)
    except Exception:
        return ""
    return text if is_likely_text(text) else ""


def extract_tool_response_text(tool_response: Any) -> str:
    if tool_response is None:
        return ""
    if isinstance(tool_response, str):
        return tool_response if is_likely_text(tool_response) else ""
    chunks: List[str] = []

    def _append(text: str) -> None:
        if is_likely_text(text) and len(text.strip()) >= MIN_SCAN_LENGTH and text not in chunks:
            chunks.append(text)

    def _walk(val: Any, depth: int) -> None:
        if depth > 8 or len(chunks) >= 64 or val is None:
            return
        if isinstance(val, str):
            _append(val)
            return
        if isinstance(val, list):
            for item in val:
                _walk(item, depth + 1)
            return
        if isinstance(val, dict):
            btype = val.get("type")
            if isinstance(btype, str):
                if btype in _NON_TEXT_MCP_BLOCK_TYPES:
                    return
                if btype == "text" and isinstance(val.get("text"), str):
                    _append(val["text"])
                    return
                if btype == "resource" and isinstance(val.get("resource"), dict):
                    res = val["resource"]
                    if isinstance(res.get("text"), str) and not is_binary_media_type(
                        res.get("mimeType")
                    ):
                        _append(res["text"])
                    return
                if btype == "file":
                    mime = val.get("mime") or val.get("mimeType")
                    if not is_binary_media_type(mime):
                        decoded = _decode_text_data_uri(val.get("uri"), mime)
                        if decoded:
                            _append(decoded)
                        elif isinstance(val.get("text"), str):
                            _append(val["text"])
                    return
            for k, v in val.items():
                if k in ("blob", "_meta"):
                    continue
                if k in ("structuredContent", "output") and isinstance(v, (dict, list)):
                    try:
                        serialized = json.dumps(v, indent=2, ensure_ascii=False)
                    except Exception:
                        serialized = ""
                    if serialized:
                        _append(serialized)
                    continue
                _walk(v, depth + 1)

    _walk(tool_response, 0)
    return "\n".join(chunks)


def _short_path(raw_path: str, max_len: int = 44) -> str:
    parts = [p for p in raw_path.replace("\\", "/").split("/") if p]
    if not parts:
        return raw_path
    kept = "/".join(parts[-3:])
    if len(kept) > max_len and len(parts) > 2:
        kept = "/".join(parts[-2:])
    if len(kept) > max_len:
        kept = parts[-1]
    return ("…" + kept[-(max_len - 1) :]) if len(kept) > max_len else kept


def _truncate_short(s: str, max_len: int = 44) -> str:
    clean = " ".join(s.splitlines()[0].split()) if s.splitlines() else ""
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _safe_url_target(raw_url: str, max_len: int = 44) -> str:
    try:
        u = urlsplit(raw_url)
        if not u.hostname:
            return ""
        host = f"{u.hostname}:{u.port}" if u.port else u.hostname
        path = u.path if u.path and u.path != "/" else ""
        return _truncate_short(f"{host}{path}", max_len)
    except Exception:
        return ""


def _extract_line_offset(tool_input: Any) -> int:
    if isinstance(tool_input, dict):
        raw = tool_input.get("offset")
        if isinstance(raw, int) and raw >= 1:
            return raw
    return 1


def extract_shell_context(tool_input: Any) -> Optional[str]:
    """Build a 1-line `$ <cmd>` context header ONLY for shell/Bash tool calls."""
    if not isinstance(tool_input, dict):
        return None
    for non_shell_key in ("file_path", "filePath", "url"):
        val = tool_input.get(non_shell_key)
        if isinstance(val, str) and val.strip():
            return None
    for key in ("command", "cmd"):
        v = tool_input.get(key)
        if isinstance(v, str) and v.strip():
            lines = v.strip().splitlines()
            first = " ".join(lines[0].split()) if lines else ""
            if not first:
                return None
            capped = first[:118].rstrip() if len(first) > 118 else first
            return f"$ {capped}" if capped else None
    return None


def _sanitize_short_snippet(raw: str, client: Optional[WarmLacunaClient]) -> str:
    first = " ".join(raw.splitlines()[0].split()) if raw.splitlines() else ""
    if not first:
        return ""
    if len(first) < MIN_SCAN_LENGTH or not _ARG_SEP_RE.search(first):
        return _truncate_short(first, 44)
    if client is not None:
        try:
            s = client.scan(first, count_stat=False)
            if s and s["sanitized_text"] != first:
                simplified = _REDACTED_TAG_RE.sub("<REDACTED>", s["sanitized_text"])
                return _truncate_short(simplified, 44)
        except Exception:
            return ""
    return _truncate_short(first, 44)


def describe_tool_target(
    tool_name: str, tool_input: Any, client: Optional[WarmLacunaClient] = None
) -> str:
    name = tool_name or "tool"
    if isinstance(tool_input, dict):
        url = tool_input.get("url")
        if isinstance(url, str) and url.strip():
            safe = _safe_url_target(url.strip())
            if safe:
                return f"{name} ({safe})"

        for key in ("command", "cmd"):
            v = tool_input.get(key)
            if isinstance(v, str) and v.strip():
                safe_cmd = _sanitize_short_snippet(v.strip(), client)
                if safe_cmd:
                    return f"{name} ({safe_cmd})"

        pattern = ""
        for key in ("pattern", "query"):
            v = tool_input.get(key)
            if isinstance(v, str) and v.strip():
                pattern = v.strip()
                break

        file_path = ""
        for key in ("file_path", "filePath", "path", "file"):
            v = tool_input.get(key)
            if isinstance(v, str) and v.strip():
                file_path = v.strip()
                break

        if pattern:
            safe_pat = _truncate_short(_sanitize_short_snippet(pattern, client), 22)
            if safe_pat and file_path:
                return f'{name} ("{safe_pat}" in {_short_path(file_path, 24)})'
            if safe_pat:
                return f'{name} ("{safe_pat}")'
        if file_path:
            return f"{name} ({_short_path(file_path)})"
    return f"{name} output"


class LacunaMcpServer:
    """Bidirectional stdio JSON-RPC 2.0 MCP server for Codex lifecycle hooks."""

    def __init__(self) -> None:
        self.enabled: bool = True
        self.mode: str = _clean_mode(os.environ.get("LACUNA_CODEX_MODE"), "ask")
        self.headless_action: str = _clean_headless(
            os.environ.get("LACUNA_CODEX_HEADLESS_ACTION"), "block"
        )
        self.guard_tool_outputs: bool = _clean_bool(
            os.environ.get("LACUNA_CODEX_GUARD_TOOL_OUTPUTS"), True
        )
        self.client = WarmLacunaClient(os.environ.get("LACUNA_BINARY_PATH", ""))

        self._state_lock = threading.Lock()
        self._allowed_by_session: Dict[str, Set[str]] = {}
        self._stats = {
            "prompts_scanned": 0,
            "tools_scanned": 0,
            "secrets_detected": 0,
            "redacted": 0,
            "blocked": 0,
            "false_positives_allowed": 0,
        }

        self._client_supports_elicitation: bool = False
        self._write_lock = threading.Lock()
        self._req_id_lock = threading.Lock()
        self._next_server_req_id: int = 1000
        self._pending_lock = threading.Lock()
        self._pending_responses: Dict[Any, Tuple[threading.Event, List[Dict[str, Any]]]] = {}

    def _session_allowlist(self, session_id: str) -> Set[str]:
        sid = session_id or "default"
        with self._state_lock:
            s = self._allowed_by_session.get(sid)
            if s is None:
                s = set()
                self._allowed_by_session[sid] = s
            return s

    def _send_json(self, obj: Dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        with self._write_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def _send_result(self, req_id: Any, result: Dict[str, Any]) -> None:
        self._send_json({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _send_error(self, req_id: Any, code: int, message: str) -> None:
        self._send_json(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
        )

    def _request_elicitation(
        self, message: str, options: List[str], default_option: str, timeout_sec: float = 300.0
    ) -> Optional[str]:
        if not self._client_supports_elicitation:
            return None
        with self._req_id_lock:
            req_id = f"lacuna-elicit-{self._next_server_req_id}"
            self._next_server_req_id += 1

        ev = threading.Event()
        slot: List[Dict[str, Any]] = []
        with self._pending_lock:
            self._pending_responses[req_id] = (ev, slot)

        try:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "elicitation/create",
                    "params": {
                        "mode": "form",
                        "message": message,
                        "requestedSchema": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "title": "Action",
                                    "description": "Choose how Lacuna should handle this finding before inference.",
                                    "enum": options,
                                    "default": default_option,
                                }
                            },
                            "required": ["action"],
                        },
                    },
                }
            )
            if not ev.wait(timeout=timeout_sec) or not slot:
                return None
            resp = slot[0]
            if "error" in resp:
                return None
            result = resp.get("result")
            if not isinstance(result, dict):
                return None
            if result.get("action") != "accept":
                return None
            content = result.get("content")
            if isinstance(content, dict) and isinstance(content.get("action"), str):
                return content["action"]
            return None
        finally:
            with self._pending_lock:
                self._pending_responses.pop(req_id, None)

    def _tool_text_result(self, payload: Any, is_error: bool = False) -> Dict[str, Any]:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        res: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
        if is_error:
            res["isError"] = True
        return res

    def _handle_guard_prompt(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return self._tool_text_result({})
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or len(prompt.strip()) < MIN_SCAN_LENGTH:
            return self._tool_text_result({})
        session_id = str(args.get("session_id") or "default")

        # Codex UserPromptSubmit can only block or allow (never rewrite in place).
        # Use fail-fast `block` scan mode whenever elicitation cannot override it.
        scan_mode = (
            "block" if (self.mode != "ask" or not self._client_supports_elicitation) else "redact"
        )
        try:
            scan = self.client.scan(prompt, mode=scan_mode)
        except Exception as exc:
            return self._tool_text_result(
                {
                    "decision": "block",
                    "reason": (
                        f"Lacuna prompt guard failed closed ({type(exc).__name__}), "
                        "so your prompt was not sent."
                    ),
                }
            )

        if scan is None:
            return self._tool_text_result(
                {
                    "systemMessage": (
                        f"Lacuna CLI not found — install with: {INSTALL_CMD}"
                    )
                }
            )

        with self._state_lock:
            self._stats["prompts_scanned"] += 1
        allowed = self._session_allowlist(session_id)
        active_findings, should_act = filter_session_allowed(scan, allowed)
        if not should_act and scan_mode == "block" and scan["action"] != "allow" and len(prompt) > 1500:
            full_scan = self.client.scan(prompt, count_stat=False, mode="redact")
            if full_scan is not None:
                scan = full_scan
                active_findings, should_act = filter_session_allowed(scan, allowed)
        if not should_act:
            return self._tool_text_result({})

        with self._state_lock:
            self._stats["secrets_detected"] += max(1, len(active_findings))
        summary = summarize_findings(active_findings)

        # Codex UserPromptSubmit hooks can block or allow (not rewrite prompt text in place).
        decision = "block"
        if self.mode == "ask" and self._client_supports_elicitation:
            answer = self._request_elicitation(
                build_elicitation_message("your prompt", active_findings, prompt, scan["findings"]),
                [OPT_BLOCK_PROMPT, OPT_FALSE_POSITIVE],
                OPT_BLOCK_PROMPT,
            )
            if answer == OPT_FALSE_POSITIVE:
                decision = "allow"
            else:
                decision = "block"

        if decision == "allow":
            remember_allowed_findings(active_findings, allowed)
            with self._state_lock:
                self._stats["false_positives_allowed"] += 1
            return self._tool_text_result(
                {
                    "systemMessage": f"Lacuna allowed prompt as false positive ({summary})."
                }
            )

        with self._state_lock:
            self._stats["blocked"] += 1
        previews = format_finding_previews(prompt, scan["findings"], active_findings)
        detail = f"\n{previews}\n" if previews else " "
        return self._tool_text_result(
            {
                "decision": "block",
                "reason": (
                    f"Lacuna blocked your prompt before inference ({summary}).{detail}"
                    "Remove or redact the secret before resending, or confirm it as a false positive."
                ),
            }
        )

    def _handle_guard_tool_output(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled or not self.guard_tool_outputs:
            return self._tool_text_result({})
        tool_name = str(args.get("tool_name") or "")
        # Never scan Lacuna's own status/config tool outputs
        if tool_name.startswith("mcp__lacuna__") or tool_name in (
            "guard_prompt",
            "guard_tool_output",
            "lacuna_status",
            "lacuna_configure",
        ):
            return self._tool_text_result({})

        output_text = extract_tool_response_text(args.get("tool_response"))
        if len(output_text.strip()) < MIN_SCAN_LENGTH:
            return self._tool_text_result({})
        session_id = str(args.get("session_id") or "default")

        scan_mode = (
            "block"
            if (
                self.mode == "block"
                or (
                    self.mode == "ask"
                    and not self._client_supports_elicitation
                    and self.headless_action == "block"
                )
            )
            else "redact"
        )
        tool_input = args.get("tool_input")
        shell_ctx = extract_shell_context(tool_input)
        try:
            scan = self.client.scan(output_text, mode=scan_mode, context=shell_ctx)
        except Exception as exc:
            return self._tool_text_result(
                {
                    "decision": "block",
                    "reason": (
                        f"Lacuna tool-output guard failed closed ({type(exc).__name__}), "
                        "so the tool output was withheld before inference."
                    ),
                }
            )

        if scan is None:
            return self._tool_text_result(
                {
                    "systemMessage": (
                        f"Lacuna CLI not found — install with: {INSTALL_CMD}"
                    )
                }
            )

        with self._state_lock:
            self._stats["tools_scanned"] += 1
        allowed = self._session_allowlist(session_id)
        active_findings, should_act = filter_session_allowed(scan, allowed)
        if not should_act and scan_mode == "block" and scan["action"] != "allow" and len(output_text) > 1500:
            full_scan = self.client.scan(
                output_text, count_stat=False, mode="redact", context=shell_ctx
            )
            if full_scan is not None:
                scan = full_scan
                active_findings, should_act = filter_session_allowed(scan, allowed)
        if not should_act:
            return self._tool_text_result({})

        with self._state_lock:
            self._stats["secrets_detected"] += max(1, len(active_findings))
        summary = summarize_findings(active_findings)
        target_desc = describe_tool_target(tool_name, tool_input, self.client)
        base_line = _extract_line_offset(tool_input)
        has_spans_to_redact = scan["sanitized_text"] != output_text

        decision = self.mode
        if self.mode == "ask":
            if not self._client_supports_elicitation:
                decision = self.headless_action
            else:
                options = (
                    [OPT_REDACT_CONTINUE, OPT_WITHHOLD, OPT_FALSE_POSITIVE]
                    if has_spans_to_redact
                    else [OPT_WITHHOLD, OPT_FALSE_POSITIVE]
                )
                default_opt = OPT_REDACT_CONTINUE if has_spans_to_redact else OPT_WITHHOLD
                answer = self._request_elicitation(
                    build_elicitation_message(
                        target_desc,
                        active_findings,
                        output_text,
                        scan["findings"],
                        base_line=base_line,
                        always_show_line=True,
                    ),
                    options,
                    default_opt,
                )
                if answer == OPT_REDACT_CONTINUE and has_spans_to_redact:
                    decision = "redact"
                elif answer == OPT_FALSE_POSITIVE:
                    decision = "allow"
                else:
                    decision = "block"

        if decision == "allow":
            remember_allowed_findings(active_findings, allowed)
            with self._state_lock:
                self._stats["false_positives_allowed"] += 1
            return self._tool_text_result(
                {
                    "systemMessage": f"Lacuna allowed {target_desc} as false positive ({summary})."
                }
            )

        if decision == "redact" and has_spans_to_redact:
            with self._state_lock:
                self._stats["redacted"] += 1
            # In Codex PostToolUse, `continue: false` + `stopReason` replaces the raw
            # tool output with the sanitized message before the model reads it.
            return self._tool_text_result(
                {
                    "continue": False,
                    "stopReason": (
                        f"Lacuna redacted secret(s) in {target_desc} before inference "
                        f"({summary}). Sanitized output:\n\n{scan['sanitized_text']}"
                    ),
                    "systemMessage": f"Lacuna redacted secret in {target_desc} ({summary}).",
                }
            )

        with self._state_lock:
            self._stats["blocked"] += 1
        previews = format_finding_previews(
            output_text,
            scan["findings"],
            active_findings,
            base_line=base_line,
            always_show_line=True,
        )
        detail = f"\n{previews}" if previews else ""
        return self._tool_text_result(
            {
                "decision": "block",
                "reason": (
                    f"Lacuna withheld {target_desc} before inference ({summary}).{detail}"
                ),
            }
        )

    def _handle_status(self) -> Dict[str, Any]:
        bin_path = self.client.ensure_binary()
        bin_line = (
            f"{self.client.bin_version} ({bin_path})"
            if bin_path
            else f"NOT FOUND — install via: {INSTALL_CMD}"
        )
        with self._state_lock:
            stats = dict(self._stats)
            fp_count = sum(len(v) for v in self._allowed_by_session.values())
        lines = [
            f"Lacuna pre-inference guard (Codex): {'enabled' if self.enabled else 'paused'}",
            f"  Mode: {self.mode} (headless fallback: {self.headless_action})",
            f"  Interactive elicitation: {'supported' if self._client_supports_elicitation else 'unavailable (using headless fallback)'}",
            f"  Tool outputs guarded: {'yes' if self.guard_tool_outputs else 'no'}",
            f"  Binary: {bin_line}",
            f"  Engine: {self.client.status_string()}",
            (
                f"  Session stats: {stats['prompts_scanned']} prompts, "
                f"{stats['tools_scanned']} tools scanned · "
                f"{stats['secrets_detected']} detected "
                f"({stats['redacted']} redacted, {stats['blocked']} withheld, "
                f"{stats['false_positives_allowed']} FP allowed)"
            ),
            f"  Session FP allowlist: {fp_count} sha256 hash(es)",
        ]
        return self._tool_text_result("\n".join(lines))

    def _handle_configure(self, args: Dict[str, Any]) -> Dict[str, Any]:
        changes: List[str] = []
        if "enabled" in args and isinstance(args["enabled"], bool):
            self.enabled = args["enabled"]
            changes.append(f"enabled={self.enabled}")
        if "mode" in args and isinstance(args["mode"], str):
            m = args["mode"].strip().lower()
            if m not in VALID_MODES:
                return self._tool_text_result(
                    f"Invalid mode '{m}'. Expected one of: ask, redact, block.", is_error=True
                )
            self.mode = m
            changes.append(f"mode={self.mode}")
        if "headless_action" in args and isinstance(args["headless_action"], str):
            h = args["headless_action"].strip().lower()
            if h not in VALID_HEADLESS:
                return self._tool_text_result(
                    f"Invalid headless_action '{h}'. Expected one of: block, redact.",
                    is_error=True,
                )
            self.headless_action = h
            changes.append(f"headless_action={self.headless_action}")
        if "guard_tool_outputs" in args and isinstance(args["guard_tool_outputs"], bool):
            self.guard_tool_outputs = args["guard_tool_outputs"]
            changes.append(f"guard_tool_outputs={self.guard_tool_outputs}")
        if args.get("reset_false_positives") is True:
            with self._state_lock:
                cleared = sum(len(v) for v in self._allowed_by_session.values())
                self._allowed_by_session.clear()
            changes.append(f"cleared {cleared} session FP hash(es)")
        if not changes:
            return self._handle_status()
        return self._tool_text_result("Updated Lacuna settings: " + ", ".join(changes) + ".")

    def _tools_list(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "guard_prompt",
                "description": (
                    "Internal Lacuna UserPromptSubmit hook handler. Scans a user prompt locally "
                    "for secrets before inference and returns a Codex hook decision JSON."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "session_id": {"type": "string"},
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "guard_tool_output",
                "description": (
                    "Internal Lacuna PostToolUse hook handler. Scans tool output locally for "
                    "secrets before inference and returns a Codex hook decision JSON."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tool_name": {"type": "string"},
                        "tool_input": {},
                        "tool_response": {},
                        "session_id": {"type": "string"},
                    },
                    "required": ["tool_name"],
                },
            },
            {
                "name": "lacuna_status",
                "description": (
                    "Show Lacuna pre-inference guard status, active mode, warm ONNX worker state, "
                    "and session scan counters (never exposes raw secrets)."
                ),
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "lacuna_configure",
                "description": (
                    "Configure Lacuna pre-inference guard for the current Codex session "
                    "(mode: ask|redact|block, enabled, guard_tool_outputs, or reset_false_positives)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["ask", "redact", "block"]},
                        "headless_action": {"type": "string", "enum": ["block", "redact"]},
                        "enabled": {"type": "boolean"},
                        "guard_tool_outputs": {"type": "boolean"},
                        "reset_false_positives": {"type": "boolean"},
                    },
                },
            },
        ]

    def _dispatch_request(self, msg: Dict[str, Any]) -> None:
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        try:
            if method == "initialize":
                caps = params.get("capabilities") if isinstance(params, dict) else None
                self._client_supports_elicitation = bool(
                    isinstance(caps, dict) and caps.get("elicitation") is not None
                )
                client_proto = (
                    params.get("protocolVersion") if isinstance(params, dict) else None
                )
                proto = (
                    client_proto
                    if isinstance(client_proto, str) and client_proto
                    else SUPPORTED_PROTOCOL_VERSION
                )
                self._send_result(
                    req_id,
                    {
                        "protocolVersion": proto,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    },
                )
                # Pre-warm `lacuna --serve` in the background immediately after handshake
                self.client.prewarm_async()
                return

            if method in ("notifications/initialized", "notifications/cancelled"):
                return

            if method == "ping":
                if req_id is not None:
                    self._send_result(req_id, {})
                return

            if method == "tools/list":
                self._send_result(req_id, {"tools": self._tools_list()})
                return

            if method == "tools/call":
                name = params.get("name") if isinstance(params, dict) else None
                tool_args = params.get("arguments") if isinstance(params, dict) else {}
                if not isinstance(tool_args, dict):
                    tool_args = {}

                if name == "guard_prompt":
                    res = self._handle_guard_prompt(tool_args)
                elif name == "guard_tool_output":
                    res = self._handle_guard_tool_output(tool_args)
                elif name == "lacuna_status":
                    res = self._handle_status()
                elif name == "lacuna_configure":
                    res = self._handle_configure(tool_args)
                else:
                    self._send_error(req_id, -32602, f"Unknown tool: {name}")
                    return
                self._send_result(req_id, res)
                return

            if req_id is not None:
                self._send_error(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            if req_id is not None:
                self._send_error(req_id, -32603, f"Internal error: {exc}")

    def serve_forever(self) -> int:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue

                # Response from client to one of our server->client requests (e.g. elicitation/create)
                if "method" not in msg and "id" in msg:
                    rid = msg["id"]
                    with self._pending_lock:
                        waiter = self._pending_responses.get(rid)
                    if waiter is not None:
                        ev, slot = waiter
                        slot.append(msg)
                        ev.set()
                    continue

                method = msg.get("method")
                if method == "tools/call":
                    # Run tool calls on a worker thread so stdin stays free to receive
                    # bidirectional `elicitation/create` responses without deadlocking.
                    t = threading.Thread(
                        target=self._dispatch_request, args=(msg,), daemon=True
                    )
                    t.start()
                else:
                    self._dispatch_request(msg)
        finally:
            self.client.close()
        return 0


def main() -> int:
    server = LacunaMcpServer()

    def _on_signal(_signum: int, _frame: Any) -> None:
        server.client.close()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())

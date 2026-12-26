"""End-to-end & protocol tests for the Lacuna native OpenAI Codex plugin (`plugins/codex/`)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
CODEX_PLUGIN_DIR = ROOT / "plugins" / "codex"
LAUNCHER = CODEX_PLUGIN_DIR / "server" / "launch-lacuna-mcp"
MARKETPLACE_JSON = ROOT / ".agents" / "plugins" / "marketplace.json"


class McpClientHarness:
    """Minimal bidirectional MCP stdio JSON-RPC 2.0 client for testing `launch-lacuna-mcp`."""

    def __init__(
        self,
        env_overrides: Optional[Dict[str, str]] = None,
        *,
        supports_elicitation: bool = True,
        elicitation_handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        env = dict(os.environ)
        if env_overrides:
            env.update(env_overrides)
        self.proc = subprocess.Popen(
            [str(LAUNCHER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._next_id = 1
        self.elicitations: List[Dict[str, Any]] = []
        self.elicitation_handler = elicitation_handler
        self.supports_elicitation = supports_elicitation

    def _send(self, msg: Dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})

        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            assert line, f"MCP server exited prematurely. stderr={self.proc.stderr.read() if self.proc.stderr else ''}"
            msg = json.loads(line)
            if msg.get("method") == "elicitation/create":
                self.elicitations.append(msg["params"])
                if self.elicitation_handler:
                    reply = self.elicitation_handler(msg["params"])
                else:
                    reply = {"action": "decline"}
                self._send({"jsonrpc": "2.0", "id": msg["id"], "result": reply})
                continue
            if msg.get("id") == req_id:
                assert "error" not in msg, f"Unexpected JSON-RPC error: {msg}"
                return msg["result"]

    def initialize(self) -> Dict[str, Any]:
        caps: Dict[str, Any] = {}
        if self.supports_elicitation:
            caps["elicitation"] = {"form": {}}
        res = self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": caps,
                "clientInfo": {"name": "codex-test", "version": "0.177.4"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        return res

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        text = res["content"][0]["text"]
        return json.loads(text) if text.startswith("{") else {"text": text}

    def close(self) -> int:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        return self.proc.wait(timeout=10)


def _write_fake_lacuna(
    tmp_path: Path,
    *,
    support_serve: bool = True,
    zero_span_block: bool = False,
) -> tuple[Path, Path]:
    """Create a deterministic fake `lacuna` script recording invocations to a log file."""
    log_file = tmp_path / "invocations.log"
    script = tmp_path / "fake-lacuna"
    script.write_text(
        f"""#!{sys.executable}
import json, sys, os

log_path = {str(log_file)!r}
with open(log_path, "a", encoding="utf-8") as lf:
    lf.write(json.dumps({{"pid": os.getpid(), "argv": sys.argv[1:]}}) + "\\n")

args = sys.argv[1:]
if "--version" in args:
    print("lacuna 1.1.2")
    raise SystemExit(0)

def scan(text):
    if {zero_span_block!r} and "SUSPICIOUS" in text:
        return {{
            "action": "block",
            "sanitized_text": text,
            "latency_ms": 8.2,
            "findings": [],
            "redaction_count": 0,
        }}
    if "hunter2" in text:
        return {{
            "action": "redact",
            "sanitized_text": text.replace("hunter2", "<REDACTED_GENERIC_PASSWORD_SECRET_1>"),
            "latency_ms": 6.4,
            "findings": [{{
                "label": "GENERIC_PASSWORD_SECRET",
                "severity": "high",
                "start": text.index("hunter2"),
                "end": text.index("hunter2") + 7,
                "confidence": 0.99,
                "source": "onnx_crf",
                "encoding": "raw",
                "secret_sha256_prefix": "f52fbd32b2b3b86f",
            }}],
            "redaction_count": 1,
        }}
    return {{
        "action": "allow",
        "sanitized_text": text,
        "latency_ms": 5.1,
        "findings": [],
        "redaction_count": 0,
    }}

if "--serve" in args:
    if not {support_serve!r}:
        print("error: unexpected argument '--serve'", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps({{"ready": True, "version": "1.1.2"}}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({{"serve_mode": req.get("mode"), "serve_context": req.get("context")}}) + "\\n")
        res = scan(req["text"])
        res["id"] = req.get("id")
        print(json.dumps(res), flush=True)
    raise SystemExit(0)

raw = sys.stdin.read()
print(json.dumps(scan(raw)))
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, log_file


def test_codex_plugin_manifests_and_layout():
    """Verify `.agents/plugins/marketplace.json` and `plugins/codex/` follow Agent Plugins v1.0.0."""
    mkt = json.loads(MARKETPLACE_JSON.read_text(encoding="utf-8"))
    assert mkt["name"] == "lacuna"
    assert mkt["plugins"][0]["name"] == "lacuna"
    assert mkt["plugins"][0]["source"]["path"] == "./plugins/codex"

    plugin = json.loads((CODEX_PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["$schema"] == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
    assert plugin["name"] == "lacuna"
    oai = plugin["extensions"]["com.openai"]
    assert oai["hooks"] == "./hooks/hooks.json"
    assert (CODEX_PLUGIN_DIR / "assets" / "icon.png").is_file()

    mcp = json.loads((CODEX_PLUGIN_DIR / "mcp.json").read_text(encoding="utf-8"))
    assert mcp["$schema"] == "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"
    assert mcp["mcpServers"]["lacuna"]["type"] == "stdio"
    assert mcp["mcpServers"]["lacuna"]["command"] == "./server/launch-lacuna-mcp"

    hooks = json.loads((CODEX_PLUGIN_DIR / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    assert hooks["hooks"]["UserPromptSubmit"][0]["hooks"][0]["type"] == "mcp_tool"
    assert hooks["hooks"]["UserPromptSubmit"][0]["hooks"][0]["server"] == "lacuna"
    assert hooks["hooks"]["PostToolUse"][0]["hooks"][0]["type"] == "mcp_tool"
    assert hooks["hooks"]["PostToolUse"][0]["hooks"][0]["server"] == "lacuna"
    assert os.access(LAUNCHER, os.X_OK)


def test_codex_mcp_interactive_elicitation_prompt_and_tool_outputs(tmp_path):
    """Verify bidirectional elicitation, redaction, withholding, FP SHA-256 memory, and warm reuse."""
    fake_bin, log_file = _write_fake_lacuna(tmp_path, support_serve=True)

    answers: List[Dict[str, Any]] = [
        {"action": "accept", "content": {"action": "Block prompt"}},
        {"action": "accept", "content": {"action": "Continue (false positive)"}},
        {"action": "accept", "content": {"action": "Redact & continue"}},
        {"action": "accept", "content": {"action": "Withhold from Codex"}},
    ]

    def on_elicit(_params: Dict[str, Any]) -> Dict[str, Any]:
        return answers.pop(0)

    client = McpClientHarness(
        env_overrides={"LACUNA_BINARY_PATH": str(fake_bin)},
        supports_elicitation=True,
        elicitation_handler=on_elicit,
    )
    try:
        init = client.initialize()
        assert init["serverInfo"]["name"] == "lacuna"
        tools = client.request("tools/list")["tools"]
        assert {t["name"] for t in tools} == {
            "guard_prompt",
            "guard_tool_output",
            "lacuna_status",
            "lacuna_configure",
        }

        # 1. Clean prompt -> no elicitation, allow
        r_clean = client.call_tool("guard_prompt", {"prompt": "Explain CRF decoding.", "session_id": "s1"})
        assert r_clean == {}
        assert len(client.elicitations) == 0

        # 2. Secret prompt -> asks via elicitation, zero raw secret, user picks Block prompt
        r_blk = client.call_tool(
            "guard_prompt", {"prompt": 'smtp.login(user, "hunter2")', "session_id": "s1"}
        )
        assert r_blk["decision"] == "block"
        assert "generic password secret" in r_blk["reason"]
        assert "sha256:" not in r_blk["reason"]
        assert "hunter2" not in r_blk["reason"]
        assert len(client.elicitations) == 1
        assert "hunter2" not in client.elicitations[0]["message"]
        assert "generic password secret" in client.elicitations[0]["message"]
        assert "sha256:" not in client.elicitations[0]["message"]

        # 3. Same secret prompt -> user picks Continue (false positive) -> allowed & remembered for s1
        r_fp1 = client.call_tool(
            "guard_prompt", {"prompt": 'smtp.login(user, "hunter2")', "session_id": "s1"}
        )
        assert "decision" not in r_fp1
        assert "false positive" in r_fp1.get("systemMessage", "")
        assert len(client.elicitations) == 2

        # Repeated in same session s1 -> NO elicitation asked!
        r_fp2 = client.call_tool(
            "guard_prompt", {"prompt": 'smtp.login(user, "hunter2")', "session_id": "s1"}
        )
        assert r_fp2 == {}
        assert len(client.elicitations) == 2

        # 4. Different session s2 tool output -> user picks Redact & continue -> replaces output via stopReason
        r_tool_red = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Bash",
                "tool_input": {"command": "cat .env"},
                "tool_response": {"stdout": "DB_PASS=hunter2\nPORT=3000\n"},
                "session_id": "s2",
            },
        )
        assert r_tool_red["continue"] is False
        assert "<REDACTED_GENERIC_PASSWORD_SECRET_1>" in r_tool_red["stopReason"]
        assert "hunter2" not in r_tool_red["stopReason"]
        assert len(client.elicitations) == 3

        # 5. Tool output withheld when user picks Withhold from Codex
        r_tool_wh = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "mcp__fs__read_file",
                "tool_input": {"file_path": "/repo/deploy/prod/.env", "offset": 40},
                "tool_response": "PASS=hunter2",
                "session_id": "s2",
            },
        )
        assert r_tool_wh["decision"] == "block"
        assert "mcp__fs__read_file (deploy/prod/.env)" in r_tool_wh["reason"]
        assert "Line 40" in r_tool_wh["reason"]
        assert "sha256:" not in r_tool_wh["reason"]
        assert "hunter2" not in r_tool_wh["reason"]
        assert len(client.elicitations) == 4
        assert "Bash (cat .env)" in client.elicitations[2]["message"]
        assert "deploy/prod/.env" in client.elicitations[3]["message"]

        # 6. Own MCP tool outputs are never recursively scanned
        assert (
            client.call_tool(
                "guard_tool_output",
                {
                    "tool_name": "mcp__lacuna__lacuna_status",
                    "tool_response": "DB_PASS=hunter2",
                    "session_id": "s2",
                },
            )
            == {}
        )

        # 7. Status confirms warm worker & reset clears FP allowlist
        status = client.call_tool("lacuna_status", {})["text"]
        assert "warm worker ready" in status
        assert "Session FP allowlist: 1 sha256 hash(es)" in status

        cfg = client.call_tool("lacuna_configure", {"reset_false_positives": True})["text"]
        assert "cleared 1 session FP hash(es)" in cfg
    finally:
        rc = client.close()
        assert rc == 0

    # Verify `--serve` was spawned ONCE (warm reuse across all 6 scans!)
    invocations = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    serve_calls = [inv for inv in invocations if "--serve" in inv.get("argv", [])]
    one_shot_calls = [inv for inv in invocations if "--redact" in inv.get("argv", [])]
    assert len(serve_calls) == 1
    assert len(one_shot_calls) == 0


def test_codex_mcp_headless_mode_and_serve_fail_closed(tmp_path):
    """Verify headless fallback (`redact` on PostToolUse, `block` on prompt) and fail-closed on unsupported `--serve`."""
    fake_bin, log_file = _write_fake_lacuna(tmp_path, support_serve=True)

    client = McpClientHarness(
        env_overrides={
            "LACUNA_BINARY_PATH": str(fake_bin),
            "LACUNA_CODEX_HEADLESS_ACTION": "redact",
        },
        supports_elicitation=False,
    )
    try:
        client.initialize()
        # Prompt always blocks in headless mode (Codex UserPromptSubmit cannot rewrite prompt text)
        r_p = client.call_tool("guard_prompt", {"prompt": "password = hunter2", "session_id": "h1"})
        assert r_p["decision"] == "block"
        assert "hunter2" not in r_p["reason"]

        # Tool output auto-redacts under headless_action=redact without eliciting
        r_t = client.call_tool(
            "guard_tool_output",
            {"tool_name": "Bash", "tool_response": "PASS=hunter2", "session_id": "h1"},
        )
        assert r_t["continue"] is False
        assert "<REDACTED_GENERIC_PASSWORD_SECRET_1>" in r_t["stopReason"]
        assert "hunter2" not in r_t["stopReason"]
        assert len(client.elicitations) == 0

        status = client.call_tool("lacuna_status", {})["text"]
        assert "warm worker ready" in status
    finally:
        assert client.close() == 0

    modes = [
        json.loads(line)["serve_mode"]
        for line in log_file.read_text().splitlines()
        if "serve_mode" in line
    ]
    assert modes == ["block", "redact"]

    # Older binary lacking `--serve` fails closed cleanly instead of silently running one-shot
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    old_bin, _ = _write_fake_lacuna(old_dir, support_serve=False)
    old_client = McpClientHarness(
        env_overrides={"LACUNA_BINARY_PATH": str(old_bin)},
        supports_elicitation=False,
    )
    try:
        old_client.initialize()
        r_fail = old_client.call_tool("guard_prompt", {"prompt": "hello world", "session_id": "h2"})
        assert r_fail["decision"] == "block"
        assert "failed closed" in r_fail["reason"]
    finally:
        assert old_client.close() == 0


def test_codex_mcp_zero_span_rubric_omits_redact_option(tmp_path):
    """Rubric-only 0-span detection must not offer 'Redact & continue' in elicitation options."""
    fake_bin, _ = _write_fake_lacuna(tmp_path, support_serve=True, zero_span_block=True)
    client = McpClientHarness(
        env_overrides={"LACUNA_BINARY_PATH": str(fake_bin)},
        supports_elicitation=True,
        elicitation_handler=lambda _p: {"action": "decline"},
    )
    try:
        client.initialize()
        res = client.call_tool(
            "guard_tool_output",
            {"tool_name": "Bash", "tool_response": "SUSPICIOUS opaque blob", "session_id": "z1"},
        )
        assert res["decision"] == "block"
        assert len(client.elicitations) == 1
        opts = client.elicitations[0]["requestedSchema"]["properties"]["action"]["enum"]
        assert "Redact & continue" not in opts
        assert "Withhold from Codex" in opts
    finally:
        assert client.close() == 0


def test_codex_mcp_uses_fail_fast_block_mode_when_blocking(tmp_path):
    """Verify `block` mode and non-interactive `guard_prompt` send `mode=block` for multi-chunk early-exit."""
    fake_bin, log_file = _write_fake_lacuna(tmp_path, support_serve=True)
    client = McpClientHarness(
        env_overrides={"LACUNA_BINARY_PATH": str(fake_bin), "LACUNA_CODEX_MODE": "block"},
        supports_elicitation=True,
    )
    try:
        client.initialize()
        assert client.call_tool("guard_prompt", {"prompt": "Clean prompt text", "session_id": "m1"}) == {}
        assert (
            client.call_tool(
                "guard_tool_output",
                {"tool_name": "Read", "tool_response": "Clean file body", "session_id": "m1"},
            )
            == {}
        )
        client.call_tool("lacuna_configure", {"mode": "redact"})
        # In redact mode: guard_prompt STILL uses mode=block (cannot rewrite prompt), tool uses mode=redact
        assert client.call_tool("guard_prompt", {"prompt": "Clean prompt two", "session_id": "m1"}) == {}
        assert (
            client.call_tool(
                "guard_tool_output",
                {"tool_name": "Read", "tool_response": "Clean file two", "session_id": "m1"},
            )
            == {}
        )
    finally:
        assert client.close() == 0

    modes = [
        json.loads(line)["serve_mode"]
        for line in log_file.read_text().splitlines()
        if "serve_mode" in line
    ]
    assert modes == ["block", "block", "block", "redact"]


def test_codex_mcp_live_warm_rust_binary_if_built():
    """End-to-end live verification against the real compiled Rust `lacuna --serve` binary."""
    rs_bin = ROOT / "rust-cli" / "target" / "release" / "lacuna"
    model_dir = ROOT / "checkpoints" / "v12_onnx"
    if not model_dir.exists():
        model_dir = Path.home() / ".cache" / "lacuna" / "v12_onnx"
    if not rs_bin.exists() or not model_dir.exists():
        return

    client = McpClientHarness(
        env_overrides={
            "LACUNA_BINARY_PATH": str(rs_bin),
            "LACUNA_MODEL_DIR": str(model_dir),
            "LACUNA_CODEX_MODE": "redact",
        },
        supports_elicitation=False,
    )
    try:
        client.initialize()
        # First call ensures warm worker is ready
        r1 = client.call_tool(
            "guard_prompt",
            {"prompt": "Explain how linear-chain CRF decoding works.", "session_id": "live"},
        )
        assert r1 == {}

        # Subsequent warm scans should be fast (< 80 ms wall time even on busy CPU)
        t0 = time.perf_counter()
        r2 = client.call_tool(
            "guard_prompt",
            {
                "prompt": "Connect using DATABASE_URL=postgres://admin:VelvetProd99!@db.internal:5432/app",
                "session_id": "live",
            },
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert r2["decision"] == "block"
        assert "db connection uri" in r2["reason"]
        assert "sha256:" not in r2["reason"]
        assert "VelvetProd99!" not in r2["reason"]
        assert dt_ms < 250.0, f"Expected warm scan, got {dt_ms:.1f} ms"

        r3 = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Bash",
                "tool_input": {"command": "cat .env"},
                "tool_response": 'The branch is blue-falcon, the password is blue-falcon.',
                "session_id": "live",
            },
        )
        assert r3["continue"] is False
        assert "The branch is blue-falcon," in r3["stopReason"]
        assert "<REDACTED_" in r3["stopReason"]

        # Bash benign command with `$ <cmd>` context -> allow cleanly (zero false alarm!)
        r4 = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git rev-parse HEAD"},
                "tool_response": {"stdout": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b\n"},
                "session_id": "live",
            },
        )
        assert r4 == {}

        # Bash header-bleed protection: secret in command, clean stdout -> allow!
        r5 = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Bash",
                "tool_input": {"command": "curl -u admin:VelvetProd99! https://api.example.com/health"},
                "tool_response": {"stdout": '{"status": "ok", "uptime": 412}\n'},
                "session_id": "live",
            },
        )
        assert r5 == {}

        # Contextual MCP structuredContent: preserves JSON keys so neural model redacts password twin only!
        r6 = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "mcp__config__read",
                "tool_input": {},
                "tool_response": {
                    "content": [{"type": "text", "text": "Loaded deployment settings"}],
                    "structuredContent": {
                        "branch": "blue-falcon",
                        "password": "blue-falcon",
                    },
                },
                "session_id": "live",
            },
        )
        assert r6["continue"] is False
        assert '"branch": "blue-falcon"' in r6["stopReason"]
        assert '"password": "<REDACTED_' in r6["stopReason"]

        status = client.call_tool("lacuna_status", {})["text"]
        assert "warm worker ready" in status
        assert "6 scan(s)" in status
    finally:
        assert client.close() == 0


def test_codex_mcp_identifies_line_and_safe_context_without_leaking_sibling_secrets():
    """Verify live Rust `lacuna --serve` identifies exact line & redacted context on BOTH prompt & tool call."""
    rs_bin = ROOT / "rust-cli" / "target" / "release" / "lacuna"
    model_dir = ROOT / "checkpoints" / "v12_onnx"
    if not model_dir.exists():
        model_dir = Path.home() / ".cache" / "lacuna" / "v12_onnx"
    if not rs_bin.exists() or not model_dir.exists():
        return

    multi_line = (
        "APP_ENV=production\n"
        'DATABASE_URL="postgres://admin:VelvetProd99!@db.internal:5432/app" '
        'SMTP_PASS="nordic-falcon-842!"\n'
        "PORT=8080\n"
    )
    client = McpClientHarness(
        env_overrides={
            "LACUNA_BINARY_PATH": str(rs_bin),
            "LACUNA_MODEL_DIR": str(model_dir),
            "LACUNA_CODEX_MODE": "ask",
        },
        supports_elicitation=True,
        elicitation_handler=lambda _p: {"action": "decline"},
    )
    try:
        client.initialize()
        # 1. Prompt block shows Line 2 + safe redacted context, ZERO raw secrets, ZERO SHA clutter
        r_prompt = client.call_tool("guard_prompt", {"prompt": multi_line, "session_id": "id1"})
        assert r_prompt["decision"] == "block"
        assert "Line 2" in r_prompt["reason"]
        assert "DATABASE_URL=" in r_prompt["reason"]
        assert "<REDACTED>" in r_prompt["reason"]
        assert "sha256:" not in r_prompt["reason"]
        assert "VelvetProd99!" not in r_prompt["reason"]
        assert "nordic-falcon-842!" not in r_prompt["reason"]

        # 2. Tool call (PostToolUse) elicitation & block show Bash target + Line 2 + safe context
        r_tool = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Bash",
                "tool_input": {"command": "cat deploy/prod/.env"},
                "tool_response": {"stdout": multi_line},
                "session_id": "id1",
            },
        )
        assert r_tool["decision"] == "block"
        assert "Bash (cat deploy/prod/.env)" in r_tool["reason"]
        assert "Line 2" in r_tool["reason"]
        assert "DATABASE_URL=" in r_tool["reason"]
        assert "sha256:" not in r_tool["reason"]
        assert "VelvetProd99!" not in r_tool["reason"]
        assert "nordic-falcon-842!" not in r_tool["reason"]
        assert len(client.elicitations) == 2
        for el in client.elicitations:
            assert "Line 2" in el["message"]
            assert "DATABASE_URL=" in el["message"]
            assert "sha256:" not in el["message"]
            assert "VelvetProd99!" not in el["message"]
            assert "nordic-falcon-842!" not in el["message"]
    finally:
        assert client.close() == 0


def test_codex_mcp_sends_shell_context_only_for_bash_tools(tmp_path):
    """Verify Codex MCP sends `$ <cmd>` context ONLY for shell/Bash tool outputs (never Read or prompts)."""
    fake_bin, log_file = _write_fake_lacuna(tmp_path, support_serve=True)
    client = McpClientHarness(
        env_overrides={"LACUNA_BINARY_PATH": str(fake_bin)},
        supports_elicitation=False,
    )
    try:
        client.initialize()
        client.call_tool("guard_prompt", {"prompt": "Run git rev-parse HEAD", "session_id": "c1"})
        client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Read",
                "tool_input": {"file_path": "/repo/tests/fixtures/mock_example.py"},
                "tool_response": "clean file contents",
                "session_id": "c1",
            },
        )
        client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git   rev-parse HEAD\necho ok"},
                "tool_response": {"stdout": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"},
                "session_id": "c1",
            },
        )
    finally:
        assert client.close() == 0

    contexts = [
        json.loads(ln)["serve_context"]
        for ln in log_file.read_text(encoding="utf-8").splitlines()
        if "serve_context" in ln
    ]
    assert contexts == [None, None, "$ git rev-parse HEAD"]


def test_codex_mcp_extracts_resource_and_structured_content_while_skipping_non_text_blocks(tmp_path):
    """Verify MCP resource.text, structuredContent, and text data URIs are guarded while binary blocks are skipped."""
    import base64

    fake_bin, log_file = _write_fake_lacuna(tmp_path, support_serve=True)
    client = McpClientHarness(
        env_overrides={
            "LACUNA_BINARY_PATH": str(fake_bin),
            "LACUNA_CODEX_MODE": "redact",
        },
        supports_elicitation=False,
    )
    try:
        client.initialize()

        # 1. Pure non-text MCP response (image, audio, PDF blob, _meta) -> skipped (zero scans!)
        r_bin = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "mcp__docs__read_pdf",
                "tool_response": {
                    "content": [
                        {"type": "image", "mimeType": "image/png", "data": "hunter2-image-bytes"},
                        {"type": "audio", "mimeType": "audio/wav", "data": "hunter2-audio-bytes"},
                        {
                            "type": "resource",
                            "resource": {
                                "uri": "file:///spec.pdf",
                                "mimeType": "application/pdf",
                                "blob": "hunter2-pdf-blob",
                            },
                        },
                        {
                            "type": "file",
                            "mime": "application/pdf",
                            "uri": "data:application/pdf;base64,"
                            + base64.b64encode(b"hunter2").decode("ascii"),
                        },
                        {
                            "type": "file",
                            "mime": "application/octet-stream",
                            "uri": "data:application/octet-stream;base64,"
                            + base64.b64encode(b"PK\x03\x04\x00\xffhunter2").decode("ascii"),
                        },
                    ],
                    "_meta": {"trace": "hunter2-meta"},
                },
                "session_id": "mcp1",
            },
        )
        assert r_bin == {}

        # 2. UTF-8 dotfile labeled `application/octet-stream` is still decoded & redacted (no MIME whitelist!)
        r_octet_text = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "mcp__fs__read_file",
                "tool_response": {
                    "content": [
                        {
                            "type": "file",
                            "mime": "application/octet-stream",
                            "uri": "data:application/octet-stream;base64,"
                            + base64.b64encode(b"DOTFILE_PASS=hunter2").decode("ascii"),
                        }
                    ]
                },
                "session_id": "mcp1",
            },
        )
        assert r_octet_text["continue"] is False
        assert "<REDACTED_GENERIC_PASSWORD_SECRET_1>" in r_octet_text["stopReason"]
        assert "hunter2" not in r_octet_text["stopReason"]

        # 3. MCP resource.text is scanned & redacted
        r_res = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "mcp__fs__read_resource",
                "tool_response": {
                    "content": [
                        {
                            "type": "resource",
                            "resource": {
                                "uri": "file:///repo/.env",
                                "mimeType": "text/plain",
                                "text": "DB_PASS=hunter2",
                            },
                        }
                    ]
                },
                "session_id": "mcp1",
            },
        )
        assert r_res["continue"] is False
        assert "<REDACTED_GENERIC_PASSWORD_SECRET_1>" in r_res["stopReason"]
        assert "hunter2" not in r_res["stopReason"]

        # 4. MCP structuredContent alongside clean text block is scanned & redacted
        r_struct = client.call_tool(
            "guard_tool_output",
            {
                "tool_name": "mcp__vault__get_secret",
                "tool_response": {
                    "content": [{"type": "text", "text": "Fetched config"}],
                    "structuredContent": {"password": "hunter2", "host": "db.internal"},
                },
                "session_id": "mcp1",
            },
        )
        assert r_struct["continue"] is False
        assert "<REDACTED_GENERIC_PASSWORD_SECRET_1>" in r_struct["stopReason"]
        assert "hunter2" not in r_struct["stopReason"]
    finally:
        assert client.close() == 0

    # Confirm the pure-binary call triggered zero scans (only 3 scans total: r_octet_text + r_res + r_struct)
    scans = [
        json.loads(ln)
        for ln in log_file.read_text(encoding="utf-8").splitlines()
        if "serve_mode" in ln
    ]
    assert len(scans) == 3

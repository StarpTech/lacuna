# Lacuna Plugin for Claude Code

Native Claude Code plugin (mod) that guards prompts and tool outputs **before they reach your inference provider** using Lacuna's local pure-neural model (**`~6–15 ms` warm** via persistent `lacuna --serve` worker, zero regex, zero network egress).

## How It Stays Warm & Fast

Instead of paying a `~430–600 ms` ONNX cold start on every prompt or tool call, the plugin opens a **single persistent `lacuna --serve` NDJSON worker** over private stdin/stdout pipes (`$.process.open` on Claude Code `v2.1.336+`):

- **Pre-warmed at `session.start`:** launches non-blocking (`~2 ms`) in interactive sessions so ONNX Runtime finishes loading in the background while you type your first prompt.
- **Warm `~6–15 ms` scans:** every subsequent prompt, `@file` / text attachment, and tool output (`Read`, `Bash`, `Grep`, `WebFetch`, MCP including `resource.text` and `structuredContent`) reuses the loaded model in RAM (~0.07 ms IPC overhead).
- **Zero sockets, zero ports, zero orphans:** uses private OS pipes only and closes cleanly on `session.end` / plugin unload (transparently respawning once if the child ever exits mid-session).

## What It Does

When Lacuna detects a secret in a submitted prompt, an `@file` / edited text file attachment (`prompt.attachment`), or a tool output (`Read`, `Bash`, `PowerShell`, `Grep`, `WebFetch`, or any MCP tool including embedded `resource.text` and `structuredContent`; non-text binary/image/PDF formats are skipped) before it enters the session sent to Claude, it opens Claude Code's native interactive confirmation dialog right in the **CLI terminal**, **Claude Desktop app**, or **VS Code extension**:

- **On a prompt (`prompt.submit`):**
  - **Redact & send** — replaces the secret in-place with `<REDACTED_LABEL_N>` so the inference provider never sees the raw value (plain-text attached documents are also checked).
  - **Continue (false positive)** — remembers that finding's SHA-256 prefix for the rest of the session (never storing raw secrets) and sends the prompt as typed.
  - **Cancel** — drops the prompt and returns your draft text to the input box.
- **On an `@file` / text attachment (`prompt.attachment`) or tool output (`tool.call`):**
  - **Redact & continue** — redacts secret strings inside the attached text or tool result while preserving the tool's output structure.
  - **Withhold from Claude** — drops the attachment or blocks the tool output from entering the model context.
  - **Continue (false positive)** — remembers that finding's SHA-256 prefix for the session and passes the content through unchanged.

Raw secret values are never printed in dialogs, logs, or status messages—only secret class labels and truncated SHA-256 prefixes.

## Prerequisites

1. **Claude Code `v2.1.336+`** (`claude --version`)
2. **Local `lacuna` binary** (`v1.3.0+` with warm `lacuna --serve` + Bash command context):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
   ```

## Install

### From GitHub Marketplace (Recommended)
```bash
claude plugin marketplace add leverage-computer/lacuna
claude plugin install lacuna@lacuna
```

### Local Development / One-Session Test
```bash
claude --plugin-dir ./plugins/claude-code
```

## Session Commands

Type `/lacuna` inside Claude Code (display-only—never sent to the model):

- `/lacuna` or `/lacuna status` — show active mode, binary path, and session scan counters
- `/lacuna mode ask|redact|block` — switch behavior live (`ask` default, `redact` auto-redact, `block` auto-withhold)
- `/lacuna off` / `/lacuna on` — pause or resume scanning for the current session
- `/lacuna reset` — clear session false-positive SHA-256 approvals

Persistent defaults (`mode`, `headless_action`, `guard_tool_outputs`, `binary_path`) can also be configured in `/config` or via `claude plugin configure lacuna`.

## Validate & Test Locally

```bash
claude plugin validate --strict ./plugins/claude-code
claude plugin validate --strict .
claude plugin test ./plugins/claude-code
```

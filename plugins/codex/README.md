# Lacuna Plugin for OpenAI Codex

Native Codex plugin (Agent Plugins v1.0.0 + bundled stdio MCP server + lifecycle hooks) that guards prompts and tool outputs **before they reach your inference provider** using Lacuna's local pure-neural model (**`~6–15 ms` warm**, zero regex, zero network egress).

## How It Works

### 1. Warm `~6–15 ms` Local Engine (No Cold Starts)
Codex launches the plugin's bundled zero-dependency stdio MCP server (`lacuna`) **once per session**. On startup, it pre-warms a single persistent **`lacuna --serve`** child process in RAM so every `UserPromptSubmit` and `PostToolUse` hook scans in `~6–15 ms` instead of paying a `~480–600 ms` ONNX cold start per call.
- Zero npm/PyPI dependencies (uses standard-library Python 3 + your local `lacuna` binary).
- Automatic fallback to one-shot `lacuna --redact --json` if an older `lacuna` binary without `--serve` is installed.
- Closes cleanly when Codex ends the session (zero orphan processes).

### 2. Interactive Confirmation in the Editor (`elicitation/create`)
When Lacuna detects a secret before inference in an interactive Codex CLI or Codex Desktop session, the MCP server uses MCP **elicitation** (`elicitation/create`, whose wait time does not count against hook timeouts) to ask right in the editor:

- **On a prompt (`UserPromptSubmit`):**
  - **Block prompt** — stops the prompt before inference so you can edit out the secret. *(Codex's `UserPromptSubmit` hook protocol supports blocking or allowing rather than rewriting composer text in place.)*
  - **Continue (false positive)** — remembers only the 16-char SHA-256 prefix for the rest of the session (zero raw secrets stored) and lets the prompt proceed.
- **On a tool output (`PostToolUse` — `Bash`, `apply_patch`, MCP tools, local function tools):**
  - **Redact & continue** — replaces the raw tool output with Lacuna's surgically redacted output (`<REDACTED_LABEL_N>`) before the model reads it (`continue: false` + `stopReason`).
  - **Withhold from Codex** — blocks the tool output completely before inference (`decision: "block"`).
  - **Continue (false positive)** — remembers only the 16-char SHA-256 prefix for the session and passes the output through unchanged.

In non-interactive runs (`codex exec`), Lacuna automatically applies the fail-safe headless fallback (`block` by default, or `redact` for tool outputs when `LACUNA_CODEX_HEADLESS_ACTION=redact`).

Raw secret values are never shown in elicitation dialogs, block reasons, or status output—only secret class labels and truncated SHA-256 prefixes.

## Prerequisites

1. **OpenAI Codex CLI / Codex Desktop** with plugins and hooks enabled
2. **Local `lacuna` binary** (`v1.3.0+` recommended for warm `lacuna --serve` + Bash command context disambiguation):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
   ```

## Install

### From GitHub Marketplace (CLI & Desktop)
```bash
codex plugin marketplace add leverage-computer/lacuna
codex plugin add lacuna@lacuna
```

Or open **Plugins Directory** in Codex Desktop, select the **Lacuna** marketplace, and install **Lacuna**.

### Trust the Bundled Hooks (One-Time Review)
Codex requires explicit review and trust for non-managed plugin hooks before they run:
- **Codex CLI:** run `/hooks` and trust Lacuna's `UserPromptSubmit` and `PostToolUse` hooks.
- **Codex Desktop:** click **Review hooks** in the composer or open **Settings → Hooks**.

## Controlling Modes Live

Ask Codex directly (via the bundled `$lacuna` skill / MCP tools):
- *"Check Lacuna status"* (`lacuna_status`)
- *"Switch Lacuna mode to redact"* / *"block"* / *"ask"* (`lacuna_configure`)
- *"Reset Lacuna false-positive allowlist"* (`lacuna_configure`)

Optional environment defaults:
- `LACUNA_CODEX_MODE=ask|redact|block` (default: `ask`)
- `LACUNA_CODEX_HEADLESS_ACTION=block|redact` (default: `block`)
- `LACUNA_CODEX_GUARD_TOOL_OUTPUTS=true|false` (default: `true`)
- `LACUNA_BINARY_PATH=/path/to/lacuna` (optional override; auto-detects `PATH`, `~/.local/bin/lacuna`, `~/.cargo/bin/lacuna`, `/opt/homebrew/bin/lacuna`, `/usr/local/bin/lacuna`)

## Run Tests Locally

```bash
python3 -m pytest -v tests/test_codex_plugin.py
```

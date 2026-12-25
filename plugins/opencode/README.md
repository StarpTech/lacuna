# Lacuna Plugin for OpenCode (CLI & Desktop)

Native unified OpenCode v2 plugin (`Server` + `TUI` + `Desktop GUI` + `RPC`, with OpenCode V1 fallback) that guards prompts and tool outputs **before they reach your inference provider** using Lacuna's local pure-neural model (**`~6–15 ms` warm**, zero regex, zero network egress).

## Supported Surfaces

| Surface | Interactive Confirmation | Warm `~6–15 ms` Worker | UI / Controls |
| :--- | :---: | :---: | :--- |
| **OpenCode CLI (TUI)** | **Yes** (`context.ui.dialog.select`) | **Yes** (`lacuna --serve`) | `/lacuna` slash & palette menu + toasts |
| **OpenCode Desktop (GUI)** | **Yes** (`Dialog.SelectAsync`) | **Yes** (`lacuna --serve`) | Titlebar pill, side panel, Settings page, `/lacuna` |
| **Headless (`opencode run`)** | Automatic fallback (`block` / `redact`) | **Yes** (`lacuna --serve`) | Configurable via `opencode.json(c)` options |
| **OpenCode V1 (legacy)** | Automatic (`redact` / `block`) | **Yes** (`lacuna --serve`) | `chat.message` + `tool.execute.after` hooks |

## What It Does

- **Warm local engine:** The server part spawns **one persistent `lacuna --serve` child process** on startup so every prompt admission (`session.hook("prompt")`) and tool output (`tool.hook("execute.after")`) scans in **`~6–15 ms`** with zero cold starts (and automatically falls back to one-shot `lacuna --redact --json` on older binaries).
- **Interactive in-editor confirmation (`mode: "ask"`, default):**
  - **On a prompt:** **Redact & send** (edits prompt text in-place before admission), **Continue (false positive)** (remembers only the 16-char SHA-256 prefix for the session), or **Cancel** (refuses admission before inference).
  - **On a tool output (`Read`, `Bash`, `Grep`, `WebFetch`, MCP tools, including errored stderr):** **Redact & continue** (replaces detected secret spans in-place while keeping surrounding structure), **Withhold from model**, or **Continue (false positive)**.
- **Zero raw secrets logged:** Dialogs, toasts, panels, and allowlists only ever show secret class labels and truncated SHA-256 prefixes.

## Prerequisites

1. **OpenCode CLI / Desktop `v2.x`** (`opencode --version`)
2. **Local `lacuna` binary** (`v1.3.0+` recommended for warm `lacuna --serve` + Bash command context disambiguation):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
   ```

## Install

### Direct from GitHub (CLI & Desktop)
```bash
opencode plugin add 'github:leverage-computer/lacuna#main::path:plugins/opencode'
```

### Or Configure in `opencode.jsonc` (Global `~/.config/opencode/opencode.jsonc` or Project)
```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "github:leverage-computer/lacuna#main::path:plugins/opencode",
      "options": {
        "mode": "ask",
        "headlessAction": "block",
        "guardToolOutputs": true
      }
    }
  ]
}
```

### Local Checkout / OpenCode Desktop Development
```jsonc
{
  "plugins": [
    "/path/to/lacuna/plugins/opencode"
  ]
}
```
In **OpenCode Desktop**, approve the plugin once under **Settings → Extensions → Plugins** (requests only the `server-rpc` capability—no network, filesystem, or shell capabilities needed in the Desktop GUI half), or launch directly with:
```bash
opencode-desktop --plugin-dir ./plugins/opencode/gui
```

## Run Tests Locally

```bash
bun test ./plugins/opencode/tests/lacuna.test.ts
```

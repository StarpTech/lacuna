# Usage, Installation & Agent Harness Integrations

Lacuna is built to run **before** anything enters an AI agent session or leaves for an inference provider—guarding user prompts, file reads, shell outputs, and MCP tool responses locally with zero network egress.

## Installation

### 1. Prebuilt Standalone Binary Installer (macOS & Linux — Zero Python)
Installs the native `lacuna` binary (`~21 MB`) into `~/.local/bin` and downloads the `308.1 MB` v12 `mmBERT-base` outlier-safe QAT INT8 ONNX model bundle from Hugging Face ([`leverage-computer/lacuna`](https://huggingface.co/leverage-computer/lacuna), pinned `v12` revision) into `~/.cache/lacuna/v12_onnx` with SHA-256 verification:
```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
```
Supported prebuilt binary targets: macOS Apple Silicon (`aarch64-apple-darwin`), Linux `x86_64` (`x86_64-unknown-linux-gnu`), Linux `arm64` (`aarch64-unknown-linux-gnu`). On Intel Macs (`x86_64-apple-darwin`), use the zero-PyTorch Python CLI or Docker below.

Common installer flags:
```bash
# Pin an exact release tag and install system-wide
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
  sh -s -- --version v1.6.0 --install-dir /usr/local/bin

# Install binary only (manage model weights separately via LACUNA_MODEL_DIR)
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
  sh -s -- --no-model

# Uninstall binary and cached model weights (add --keep-model to preserve weights)
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
  sh -s -- --uninstall
```

### 2. Local Checkout (Zero PyTorch — macOS, Linux, Windows CPU)
Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/). Core runtime dependencies are only **~35 MB** (`onnxruntime`, Rust `tokenizers`, `numpy`, `huggingface-hub`):
```bash
git clone https://github.com/leverage-computer/lacuna.git && cd lacuna
make install
```

### 3. Build Standalone Native Rust CLI From Source (Zero Python)
Requires Rust (`cargo`). Compiles the self-contained **21 MB** binary (`rust-cli/target/release/lacuna`) with statically linked ONNX Runtime, zero-copy `mmap` `.ort` + binary `LTOK` tokenizer cache, parallel multi-chunk scanning, and pure-Rust Linear-Chain CRF Viterbi decoding:
```bash
make build-rust
echo 'smtp.login(user, "hunter2") # dev' | rust-cli/target/release/lacuna --redact
```

### 4. Python CLI (`uv tool` / `pipx`)
Install directly from GitHub today (works on macOS Apple Silicon & Intel, Linux, and Windows CPU):
```bash
uv tool install git+https://github.com/leverage-computer/lacuna.git
# or: pipx install git+https://github.com/leverage-computer/lacuna.git

# Pre-download the ~308.1 MB QAT INT8 ONNX model once for offline / CI use
lacuna download
```
Once published to PyPI (see [PUBLISHING.md](../PUBLISHING.md)), the PyPI distribution name is **`lacuna-scanner`** (the `lacuna` name on PyPI belongs to an unrelated package):
```bash
uv tool install lacuna-scanner        # or: pipx install lacuna-scanner
```

### 5. Homebrew *(macOS & Linux — see [Formula/lacuna.rb](../Formula/lacuna.rb))*
```bash
brew install leverage-computer/tap/lacuna
```

### 6. Docker (Zero Local Python, Hardened Non-Root CPU Container)
```bash
docker build -t lacuna:latest .

# Fail-fast check mode (exits 1 on secret)
echo 'DATABASE_URL=postgres://admin:Sup3rS3cret!9@db.prod.io:5432/app' | docker run --rm -i lacuna:latest

# Pipeable redaction mode (exits 0, outputs redacted text)
echo 'DATABASE_URL=postgres://admin:Sup3rS3cret!9@db.prod.io:5432/app' | docker run --rm -i lacuna:latest --redact
```

### 7. Full Apple Silicon Training Setup (Optional)
Includes PyTorch MPS + Apple MLX for local adversarial red-teaming, `google/gemma-4-E2B-it` distillation, and LwF-QAT retraining:
```bash
make install-train
```

---

## Guarding Agent Sessions Before Inference

Lacuna ships native pre-inference plugins for **Claude Code**, **OpenAI Codex**, and **OpenCode** (CLI & Desktop), all keeping a single persistent `lacuna --serve` worker warm (`~6–15 ms` per scan), and you can also guard any custom harness with CLI pipes, shell hooks, or the warm in-process Python SDK:

### 1. Native Claude Code Plugin (Interactive Editor Guard — Warm ~6–15 ms)
Requires Claude Code `v2.1.336+` and the local `lacuna` binary (`v1.3.0+`) installed above. Works across the **CLI terminal**, **Claude Desktop app (Code tab)**, and **VS Code extension**:
```bash
claude plugin marketplace add leverage-computer/lacuna
claude plugin install lacuna@lacuna

# Or test directly from a local checkout:
claude --plugin-dir ./plugins/claude-code
```
When Lacuna detects a secret in a prompt (`prompt.submit`), an `@file` or IDE edited text file attachment (`prompt.attachment`), or a tool output (`Read`, `Bash`, `PowerShell`, `Grep`, `WebFetch`, or MCP including `resource.text` and `structuredContent` via `tool.call`; non-text formats like images and PDFs are skipped) before inference, Claude Code opens a native interactive confirmation dialog letting you choose:
- **Redact & send / Redact & continue** — replaces only the secret spans in-place (`<REDACTED_LABEL_N>`) before sending to Claude
- **Continue (false positive)** — remembers only the 16-char SHA-256 prefix for the rest of the session (zero raw secrets stored) and lets the content pass
- **Cancel / Withhold from Claude** — stops the prompt or withholds the tool output before it reaches the inference provider

Switch modes live with `/lacuna status`, `/lacuna mode ask|redact|block`, `/lacuna on|off`, or `/lacuna reset` (display-only, never sent to Claude). See [plugins/claude-code/README.md](../plugins/claude-code/README.md) for all options including headless (`claude -p`) fallback.

### 2. Native OpenAI Codex Plugin (Interactive Elicitation Guard — Warm ~6–15 ms)
Works in both **Codex CLI** and **Codex Desktop** using Agent Plugins v1.0.0 with a bundled zero-dependency stdio MCP server (`lacuna`) keeping `lacuna --serve` warm per session:
```bash
codex plugin marketplace add leverage-computer/lacuna
codex plugin add lacuna@lacuna
```
Approve the bundled `UserPromptSubmit` and `PostToolUse` hooks once in `/hooks` (CLI) or **Settings → Hooks** (Desktop). When Lacuna detects a secret before inference, Codex asks interactively via MCP elicitation whether to **Block prompt** / **Redact & continue** / **Withhold from Codex** or **Continue (false positive)** (remembering only the 16-char SHA-256 prefix for the session). See [plugins/codex/README.md](../plugins/codex/README.md).

### 3. Native OpenCode Plugin (CLI TUI & OpenCode Desktop GUI — Warm ~6–15 ms)
Single unified OpenCode v2 package (`Server` + `TUI` + `Desktop GUI` + `RPC`) that keeps one persistent `lacuna --serve` worker warm in the OpenCode server and asks interactively right in **OpenCode CLI** (`context.ui.dialog.select`) and **OpenCode Desktop** (`Dialog.SelectAsync` + titlebar status pill, side panel, and Settings page):
```bash
opencode plugin add 'github:leverage-computer/lacuna#main::path:plugins/opencode'
```
See [plugins/opencode/README.md](../plugins/opencode/README.md) for `opencode.jsonc` options, local checkout loading, and Desktop approval.

### 4. Pipe Context Directly Into an Agent
```bash
# Block before sending if any secret is present
cat prompt.txt | lacuna && claude -p "$(cat prompt.txt)"

# Or surgically redact secrets while keeping code/JSON/YAML syntax valid
git diff | lacuna --redact | claude -p "Review my changes"
cat debug.log | lacuna --redact | llm "Explain why auth failed"
```

### 5. Shell Settings Hooks (Older Claude Code `<2.1.287` / Custom Runners)
Claude Code blocks a settings hook on exit code `2`. Add `|| exit 2` so secrets are stopped before entering the model context (requires `jq`):
```bash
# Guard every submitted prompt before it reaches the inference provider
jq -r .prompt | lacuna -q || exit 2

# Guard shell/tool output payloads in a PostToolUse check
jq -r '.tool_response | tostring' | lacuna -q || exit 2
```

### 6. Custom Agent Harness Middleware (In-Process ~6–15 ms + Reversible Vault)
For custom agent harnesses, MCP wrappers, or tight multi-turn loops, keep one `Lacuna` instance warm in memory so every prompt and tool result is checked in `~6–15 ms` before calling the inference provider—and optionally restore placeholders locally with `RedactionVault`:

```python
from lacuna import Lacuna, PolicyConfig, ActionMode

# Keep one warm instance per harness process (~308.1 MB zero-PyTorch ONNX + NumPy CRF)
guard = Lacuna()

def before_inference(content: str):
    """Sanitize a prompt, file read, or MCP tool output before appending to messages[]."""
    decision = guard.redact(content)
    # Inference provider only ever sees <REDACTED_DB_CONNECTION_URI_1>, never the raw secret.
    return decision.sanitized_text, decision.vault

original = 'DATABASE_URL="postgresql://alice:p%40ssword@db.internal/app"'
safe_text, vault = before_inference(original)
print(safe_text)
# -> DATABASE_URL="<REDACTED_DB_CONNECTION_URI_1>"

# Restore original secrets locally after the model responds (stays strictly in RAM):
restored = vault.restore(safe_text)
assert restored == original

# Or fail-fast block instead of redacting:
blocked = guard.scan(original, PolicyConfig(mode=ActionMode.BLOCK))
assert blocked.action == "block"
```

> **Optional Git `pre-commit` Hook:** Lacuna’s focus is pre-inference agent guarding rather than whole-repo commit scanning, though [.pre-commit-hooks.yaml](../.pre-commit-hooks.yaml) remains available if you also want a local `pre-commit` check (`rev: v1.6.0`).

---

## CLI Reference

Both `lacuna` (Python) and `lacuna` (native Rust) support the same Unix-pipeable flags and exit codes:

| Command | Behavior | Exit Code |
| :--- | :--- | :---: |
| `echo '...' \| lacuna` | **Default fail-fast check:** exits immediately if any secret is found (SHA-256 alert to `stderr`, empty `stdout`). Passes clean text to `stdout`. | `0` clean / `1` secret found |
| `lacuna -q file1.py file2.env` | **Quiet fail-fast check:** stops on the first secret across inputs without printing clean contents. | `0` clean / `1` secret found |
| `cat huge.log \| lacuna --redact` | **Pipeable redaction (`-r`):** automatically uses overlapping sliding windows on large files (`>512` tokens) and prints surgically redacted text (`<REDACTED_LABEL_N>`) to `stdout`. | `0` |
| `echo '...' \| lacuna -r --json` | **Structured JSON output:** returns `action`, `sanitized_text`, `latency_ms`, and SHA-256 `findings` (never raw secrets). | `0` (or `1` if blocked without `-r`) |
| `lacuna -t "inline text" -r` | Scan an inline string directly instead of stdin/files. | `0` |
| `lacuna --context '$ uuidgen' -r` | Attach an optional 1-line shell command header for short single-window shell stdout (body-only offsets; automatic bare fallback prevents header bleed). | `0` / `1` |
| `lacuna --serve` | **Persistent warm NDJSON worker:** loads ONNX Runtime once, emits `{"ready":true,"version":"..."}`, and serves `{"id":1,"text":"...","mode":"redact"\|"block","context":"$ ..."}` requests over stdin/stdout in `~6–15 ms` until EOF (used by the native Claude Code, Codex, and OpenCode plugins and custom harnesses). | `0` |
| `lacuna --onnx-file model.onnx` | Use exact FP32 ONNX weights (`1,179 MB`) instead of default `308.1 MB` QAT INT8. | `0` / `1` |
| `lacuna --backend torch --device mps` | Use optional PyTorch GPU/MPS backend (requires `lacuna-scanner[torch]`). | `0` / `1` |
| `lacuna download` | Pre-download SHA-256-verified ONNX + CRF bundle from Hugging Face (`leverage-computer/lacuna`, pinned `v12` revision; pass `--variant fp32` for exact FP32 weights) into `~/.cache/lacuna/v12_onnx`. | `0` |
| `lacuna benchmark --suites fast --compare betterleaks,gitleaks` | Run reproducible benchmarks against static scanners. | `0` |

---

## Environment Variables & Runtime Cache

On first load, Lacuna automatically writes a pre-optimized FlatBuffers `.ort` graph and a shared binary BPE table (`LTOK` v1) to `~/.cache/lacuna/runtime_cache/` (auto-pruned to the 4 newest entries per type), keeping tokenizer load to `~0.5 ms` and avoiding ONNX graph re-optimization on subsequent runs.

| Variable | Effect |
| :--- | :--- |
| `LACUNA_MODEL_DIR` | Override the model bundle directory (default: `~/.cache/lacuna/v12_onnx`). |
| `LACUNA_ONNX_FILE` | Override the ONNX filename (`model_int8.onnx` or `model.onnx`). |
| `LACUNA_HF_REPO` / `LACUNA_HF_REVISION` | Override the Hugging Face Hub repo or pinned revision SHA for auto-download. |
| `LACUNA_CACHE_DIR` | Override the derived runtime cache directory (default: `${XDG_CACHE_HOME:-~/.cache}/lacuna/runtime_cache`). |
| `LACUNA_NO_CACHE=1` | Disable derived `.ort` / `LTOK` runtime caching and load `model_int8.onnx` + `tokenizer.json` directly. |
| `LACUNA_CHUNK_WORKERS` | Override parallel worker thread count for multi-chunk scans (`>512` tokens; default scales up to `min(16, cpu_count)`). |
| `LACUNA_TIMING=1` | Print cold-load phase timings to `stderr` (native Rust CLI). |

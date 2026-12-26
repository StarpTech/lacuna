<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="Lacuna" height="64">
</picture>

### Secret scanning, built for AI agents.

Block or surgically redact secrets in prompts, file reads, shell outputs, and tool responses **before they leave for your inference provider**. Runs locally in **~6-15 ms on CPU**, fully offline, with zero regexes and zero allowlists.

<a href="https://leverage.computer/"><img src="https://leverage.computer/icon.svg" alt="" height="20" align="texttop"></a>&nbsp; Made by the team at **[Leverage](https://leverage.computer/)**, the AI-native operating system for startups

[![Website](https://img.shields.io/badge/website-getlacuna.dev-1a35c8?style=flat-square)](https://getlacuna.dev/)
[![Release](https://img.shields.io/github/v/release/leverage-computer/lacuna?style=flat-square&color=1a35c8)](https://github.com/leverage-computer/lacuna/releases/latest)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b?style=flat-square)](https://huggingface.co/leverage-computer/lacuna)
[![Runtime](https://img.shields.io/badge/model-308%20MB%20ONNX%20%7C%20CPU-16a34a?style=flat-square)](docs/ARCHITECTURE.md)
[![License](https://img.shields.io/badge/license-Apache%202.0-5a5d69?style=flat-square)](LICENSE)

[Quick Start](#quick-start) · [Plugins](#2-plug-into-your-ai-agent) · [Benchmarks](#benchmarks) · [Docs](#documentation)

</div>

---

## Why Lacuna

Pre-commit hooks run too late. By the time you commit, an AI coding agent has already read `.env`, inspected `env` or `curl -v` output, or received a pasted stack trace, sending those secrets straight to the inference provider.

Regex scanners were built for static repos, not live agent sessions: crank rules up and they flood sessions with false alarms on UUIDs, trace IDs, and commit SHAs; turn them down and they miss plain passwords and prose. Lacuna replaces every regex and allowlist with a single **308 MB local neural model** that reads context:

* **Catches what regex misses:** Plain passwords (including symbol-leading values like `!GH&&dwedwe`), API keys, connection URIs, private keys, and financial PII across **9+ languages** (`EN, DE, FR, ES, PT, TR, JA, ZH, KO`).
* **Quiet on lookalikes:** Ignores `${ENV_VAR}` templates, lockfile checksums, password hashes, UUIDs, commit SHAs, OAuth callbacks, test cards, and resource IDs automatically (**0.0%** false alarms on real GitHub code, **0.0%** on hard lookalikes).
* **Redacts without breaking syntax:** Trims secrets to the exact UTF-8 byte so quotes, commas, and brackets stay intact (**100%** valid JSON, YAML, TOML, Python, XML, and SQL after redaction).
* **Fast & 100% offline:** Runs warm in **~6-15 ms** on Apple Silicon CPU via a **21 MB** standalone binary (macOS & Linux) or zero-PyTorch Python SDK. No GPU, no cloud calls, and raw secrets never reach logs.

---

## Quick Start

### 1. Install the binary

macOS and Linux, no Python or GPU required:

```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
```

### 2. Plug into your AI agent

Native plugins keep a single warm `lacuna --serve` worker running per session (`~6-15 ms` per scan) and ask right in your editor whether to **redact**, **continue (false positive)**, or **block** before anything leaves for the provider. Install directly from GitHub:

```bash
# Claude Code (CLI, Claude Desktop Code tab, VS Code)
claude plugin marketplace add leverage-computer/lacuna && claude plugin install lacuna@lacuna

# OpenAI Codex (CLI & Desktop; approve hooks once in /hooks)
codex plugin marketplace add leverage-computer/lacuna && codex plugin add lacuna@lacuna

# OpenCode (CLI TUI & Desktop GUI)
opencode plugin add 'github:leverage-computer/lacuna#main::path:plugins/opencode'
```

### 3. Or use from the CLI and shell pipes

By default Lacuna blocks leaks (exits `1`, prints nothing to `stdout`, logs only a SHA-256 prefix to `stderr`). Add `--redact` (`-r`) to sanitize in place (exits `0`):

```bash
# Fail-fast block (exits 1)
echo 'smtp.login(user, "hunter2")' | lacuna

# Surgical redaction (exits 0)
echo '{"password": "nordic-falcon-842!", "host": "db.internal"}' | lacuna --redact
# -> {"password": "<REDACTED_GENERIC_PASSWORD_SECRET_1>", "host": "db.internal"}

# Pipe context safely into any CLI agent
git diff | lacuna --redact | claude -p "Review my changes"
```

> Using a custom **agent harness** (warm Python SDK + reversible `RedactionVault`), **Docker**, **Homebrew**, or shell hooks? See **[docs/USAGE.md](docs/USAGE.md)**.

---

## Benchmarks

Evaluated head-to-head against `gitleaks 8.30` and `betterleaks v2` on locked suites with **zero training overlap**:

| Benchmark | Gitleaks (`F1`) | Betterleaks (`F1`) | **Lacuna (`F1`)** | **Lacuna False Alarms** |
| :--- | :---: | :---: | :---: | :---: |
| **Real GitHub Code** (`CredData`, `n=500`) | 57.9% | 67.9% | **99.2%** | **0.0%** *(vs 3.6%)* |
| **Betterleaks' Edge Cases** (`n=76`) | 23.8% | 88.0% | **97.1%** | **0.0%** *(vs 17.1%)* |
| **8-Language AI Prompts** (`n=516`) | 50.0% | 58.3% | **100.0%** | **0.0%** *(vs 22.8%)* |
| **10-Class Contrastive Pairs** (`X10`, `n=400`) | 77.4% | 87.9% | **100.0%** *(100.0% Pair)* | **0.0%** *(vs 19.5%)* |
| **AI Agent Prompts & Tool Outputs** (`X11`, `n=440`) | 44.6% | 61.3% | **100.0%** *(100.0% Pair)* | **0.0%** *(vs 9.1%)* |
| **Agent-Session Breadth** (`X12`, `n=520`) | 59.0% | 80.8% | **100.0%** *(100.0% Pair)* | **0.0%** *(vs 10.0%)* |
| **Long-Context Haystack** (`X15`, `2-18 KB`, `n=200`) | 71.8% | 79.1% | **99.5%** *(99.0% Pair)* | **1.0%** *(vs 10.0%)* |
| **Blind Tamarillo OOD Prompts** (`X13`, `n=312`) | 79.7% | 72.0% | **100.0%** | **0.0%** *(vs 30.1%)* |
| **Blind Context Secrets & Lookalikes** (`X6`/`X7`) | n/a | 39.6% / 85.7% | **98.9% / 100.0%** | **0.0% / 0.0%** *(vs 4.0% / 5.2%)* |

Across all **23 locked suites** (including the 1,000-turn `X14` zero-secret negative stress suite where Lacuna cuts false alarms nearly in half vs Betterleaks: `8.0%` vs `15.8%` FPR), Lacuna `v1.6.0` (`Model v12`) reaches **98.98% Agent-Core Macro F1** (`0.65%` Avg FPR, `-72%` fewer false alarms than `v1.4.0`), **82.09% Blind-7 Macro F1** (`94.4%` F1 / `5.8%` FPR on Arthur-AI prompts; `97.2%` F1 / `2.7%` FPR on multi-KB CredDetX docs), **89.41% All-16 Macro F1**, **74.14% All-16 Exact Span F1**, and **100.0% valid syntax** (`140/140`) after redaction. See every suite, TruffleHog comparisons, version ablations, and reproduction commands in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## How It Works

Lacuna runs a single **308 MB quantized ONNX model** (`mmBERT-base` + UTF-8 byte `Char-CNN` + Linear-Chain CRF + byte-boundary head) with zero PyTorch and zero regex heuristics. For model internals, cross-CPU quantization, and training details, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Documentation

| Guide | What's inside |
| :--- | :--- |
| **[Usage & Integrations](docs/USAGE.md)** | Install methods (binary, Python, Docker, Homebrew), CLI reference, Python SDK + `RedactionVault`, env vars |
| **[Claude Code Plugin](plugins/claude-code/README.md)** | Interactive prompt & tool-output guard, warm worker, `/lacuna` controls, headless fallback |
| **[OpenAI Codex Plugin](plugins/codex/README.md)** | Warm stdio MCP server, `UserPromptSubmit`/`PostToolUse` hooks, interactive elicitation, `$lacuna` skill |
| **[OpenCode Plugin](plugins/opencode/README.md)** | Unified OpenCode v2 Server + CLI TUI + Desktop GUI plugin with warm worker and interactive dialogs |
| **[Benchmarks](BENCHMARKS.md)** | All 23 locked suites, TruffleHog comparisons, retain/drop ablations, and `make gate` |
| **[Architecture & Training](docs/ARCHITECTURE.md)** | Model design, UTF-8 byte-boundary head, cross-CPU INT8 export, training rounds, repo layout |
| **[Security](SECURITY.md)** | Zero-egress guarantees, fail-fast defaults, and vulnerability reporting |
| **[Contributing](CONTRIBUTING.md)** | Local setup, test suite, pure-neural rules, and running training rounds |

---

## Found a False Positive or a Missed Secret?

We're happy to receive both: [open an issue](https://github.com/leverage-computer/lacuna/issues/new) with the text Lacuna got wrong. Issues are public, so replace any real secrets and personal information with made-up values first.

---

<div align="center">

Licensed under the [Apache 2.0 License](LICENSE).

</div>

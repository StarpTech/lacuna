<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="Lacuna" height="64">
</picture>

### A fast local guard that keeps secrets out of your AI sessions.

Block or surgically redact secrets in prompts, file reads, shell outputs, and tool responses **before they leave for your inference provider**. **~6-15 ms on Apple Silicon CPU**, fully offline, zero regex, zero allowlists.

<a href="https://leverage.computer/"><img src="https://leverage.computer/icon.svg" alt="" height="20" align="texttop"></a>&nbsp; Made by the team at **[Leverage](https://leverage.computer/)**, the AI-native operating system for startups

[![Website](https://img.shields.io/badge/website-getlacuna.dev-1a35c8?style=flat-square)](https://getlacuna.dev/)
[![Release](https://img.shields.io/github/v/release/leverage-computer/lacuna?style=flat-square&color=1a35c8)](https://github.com/leverage-computer/lacuna/releases/latest)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b?style=flat-square)](https://huggingface.co/leverage-computer/lacuna)
[![Runtime](https://img.shields.io/badge/model-308%20MB%20ONNX%20%7C%20CPU-16a34a?style=flat-square)](docs/ARCHITECTURE.md)
[![License](https://img.shields.io/badge/license-Apache%202.0-5a5d69?style=flat-square)](LICENSE)

[Quick Start](#quick-start) · [Why Lacuna](#why-lacuna) · [Benchmarks](#benchmarks) · [Docs](#documentation)

</div>

---

## The Problem

By the time a pre-commit hook runs, an AI coding agent has already read `.env`, inspected `env` or `curl -v` output, or received a pasted stack trace, sending those secrets straight to the inference provider and session logs.

Traditional repo scanners rely on hundreds of regexes and entropy thresholds built for static commits. Put them in front of a live agent session and they break down: turn rules up and they drown sessions in false alarms on trace IDs, UUIDs, commit SHAs, and placeholders; turn them down and they miss plain passwords, non-English messages, and secrets buried in natural prose or tool outputs.

## Why Lacuna

Lacuna sits at the **pre-inference boundary** (before prompts, file reads, or tool outputs enter the session sent to an LLM provider), replacing every regex and allowlist with a single **308 MB neural model** (`mmBERT-base`, `112M` active parameters) trained to read context.

* **Catches what pattern matching misses:** Plain passwords (including symbol-leading secrets like `!GH&&dwedwe`), API keys, connection URIs, private keys, and financial PII across **8+ languages** (`EN, DE, FR, ES, PT, JA, ZH, KO`), invariant to piped trailing newlines (`echo '...' | lacuna`).
* **Ignores lookalikes automatically:** Leaves `${ENV_VAR}` templates, `package-lock.json` checksums, password hashes (`bcrypt`, `argon2`, `PBKDF2`, LDAP `{SSHA}`), Stripe test cards, boolean/shell expressions, password-reset notices, Kubernetes `ConfigMap` base64 payloads, SaaS `APP_ID` / `we_` / `evt_` IDs, generic JSON `"id"` fields (UUIDs, 40-hex Git SHAs, 32-char IDs), SQL `INSERT` UUIDs, Markdown checklist UUIDs, abbreviated tags (`cus:`, `org:`), share/profile URLs, `<@...>` mentions, and multilingual entity/commit prose untouched, hitting **0.0% false alarms** on Betterleaks' edge cases, **0.0%** on hard lookalikes (`X7`), and **0.4%** on real GitHub code (`CredData`). Completely bare single tokens with zero surrounding context can still be flagged conservatively.
* **Redacts without breaking your code:** A learned byte-boundary head trims secrets to the exact byte while keeping quotes, commas, semicolons, and brackets intact (**100.0%** valid JSON, YAML, TOML, Python, XML, and SQL across 140 files after redaction, **100.0% Span F1 / 98.0% Exact Span F1**).
* **Built for agent harnesses & sessions, 100% offline:** Runs warm in **~6-15 ms** on Apple M5 Pro (`11.4 ms` Core-4 median, effectively invisible next to a multi-second LLM turn) via a **21 MB** standalone binary (macOS & Linux) or in-process Python SDK with a reversible `RedactionVault`. No GPU, no cloud calls, and raw secrets never reach logs.

---

## Quick Start

Install the standalone binary (macOS & Linux, no Python or GPU required):

```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
```

### Block leaks by default

Lacuna exits `1` immediately when it detects a secret and writes nothing to `stdout`. Clean text passes straight through.

```bash
echo 'smtp.login(user, "hunter2")' | lacuna
# stderr -> [lacuna] BLOCKED (<stdin>): detected GENERIC_PASSWORD_SECRET sha256=f52fbd32b2b3b86f (4.3ms)
# exit   -> 1
```

### Surgically redact with `--redact` (`-r`)

Replace only the secret value and keep surrounding code, quotes, and prose intact (exits `0`):

```bash
echo '{"password": "nordic-falcon-842!", "host": "db.internal"}' | lacuna --redact
# stdout -> {"password": "<REDACTED_GENERIC_PASSWORD_SECRET_1>", "host": "db.internal"}
```

Drop it right in front of your inference calls, shell pipes, or agent hooks:

```bash
cat prompt.txt | lacuna && run-my-agent prompt.txt
git diff | lacuna --redact | claude -p "Review my changes"
cat debug.log | lacuna --redact | llm "Explain why auth failed"
```

### Native Plugins (Claude Code, OpenAI Codex & OpenCode)

Install Lacuna's native plugin for **Claude Code** (`claude >= 2.1.287`; CLI terminal, Claude Desktop Code tab, and VS Code):

```bash
claude plugin marketplace add leverage-computer/lacuna
claude plugin install lacuna@lacuna
```

Install Lacuna's native plugin for **OpenAI Codex** (Codex CLI & Codex Desktop; approve the bundled hooks once in `/hooks` or **Settings > Hooks**):

```bash
codex plugin marketplace add leverage-computer/lacuna
codex plugin add lacuna@lacuna
```

Install Lacuna's native plugin for **OpenCode** (OpenCode CLI TUI & OpenCode Desktop GUI):

```bash
opencode plugin add 'github:leverage-computer/lacuna#main::path:plugins/opencode'
```

When Lacuna detects a secret in a prompt or tool output before inference, all three plugins ask right in the editor whether to **redact & continue**, mark it **Continue (false positive)** for the session, or **block / withhold** before anything leaves for the inference provider, while keeping a single persistent `lacuna --serve` worker warm per session (`~6-15 ms` per scan). See **[plugins/claude-code/README.md](plugins/claude-code/README.md)**, **[plugins/codex/README.md](plugins/codex/README.md)**, and **[plugins/opencode/README.md](plugins/opencode/README.md)**.

> Integrating into a custom **agent harness** (warm in-process Python SDK + reversible redaction vault), older Claude Code `UserPromptSubmit` hooks, **Docker**, or **Homebrew**? See **[docs/USAGE.md](docs/USAGE.md)**.

---

## Benchmarks

Evaluated head-to-head against official `betterleaks v2` and `gitleaks 8.30` binaries on locked test suites with **zero training overlap**. Higher **F1** means better overall accuracy; lower **False Alarms** means less noise on clean text.

| Benchmark | Gitleaks (`F1`) | Betterleaks (`F1`) | **Lacuna (`F1`)** | **Lacuna False Alarms** |
| :--- | :---: | :---: | :---: | :---: |
| **Real GitHub Code** (`CredData`, `n=500`) | 57.9% | 67.9% | **99.0%** | **0.4%** *(vs 3.6%)* |
| **Betterleaks' Edge Cases** (`n=76`) | 23.8% | 88.0% | **97.1%** | **0.0%** *(vs 17.1%)* |
| **8-Language AI Prompts** (`n=516`) | 50.0% | 58.3% | **100.0%** | **0.0%** *(vs 22.8%)* |
| **10-Class Contrastive Pairs** (`X10`, `n=400`) | 77.4% | 87.9% | **98.0%** *(96.0% Pair)* | **4.0%** *(vs 19.5%)* |
| **Blind Context Secrets** (`X6`, `n=219`) | n/a | 39.6% | **98.9%** | **0.0%** *(vs 4.0%)* |
| **Blind Hard Lookalikes** (`X7`, `n=464`) | n/a | 85.7% | **100.0%** | **0.0%** *(vs 5.2%)* |

Across all **18 locked suites**, Lacuna `v1.1.2` (`Model v8`, `mmBERT-base`) reaches new all-time records across **81.56% Blind-7 Macro F1** (`94.4%` on multi-KB `CredDetX`, `68.8%` / `0.4%` FPR on `UM-DLP` PCI-DSS, `98.9%` / `0.0%` FPR on `X6` context secrets, `100.0%` / `0.0%` FPR on `X7` lookalikes), **89.17% All-16 Macro F1**, **73.27% All-16 Exact Span F1**, **97.6% X9 Chat/IDs F1** (`100.0%` recall, `4.0%` FPR, `0` span splits), **98.0% X10 10-Class Contrastive Pairs F1** (`96.0%` Strict Pair Accuracy, `100%` recall across all 10 classes), and **100.0% valid syntax** (`140/140`, `98.0%` Exact Span F1) on redacted code and config files in **~6-15 ms** on Apple M5 Pro CPU (`11.4 ms` Core-4 median). See every suite, TruffleHog comparisons, and reproduction commands in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## How It Was Trained

Lacuna `v1.1.2` (`Model v8`) uses **`mmBERT-base`** (`112M` active non-embedding parameters) with an exact-FP32 UTF-8 `Char-CNN`, a learned Linear-Chain CRF, a sub-token byte-boundary head, and outlier-safe cross-CPU INT8 quantization (keeping heads and extreme activation-outlier `mlp/Wo` projections in exact FP32 for ARM64 and x86_64 AVX2/VNNI parity). We trained it on a single Mac across **17 iterative rounds + cross-CPU LwF-QAT micro-polish**, combining deterministic corpus de-poisoning (removing 1,512 upstream mislabeled negative rows), span-exact online invariance augmentation (trailing newlines/whitespace & symbol-leading secrets), exact 7-bit `reduce_range=True` QAT, decoupled L2-SP polish, and same-basin model souping (strictly separated from every eval suite with `0` SHA-256 overlap).

Read the full breakdown in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Documentation

| Guide | What's inside |
| :--- | :--- |
| **[Claude Code Plugin](plugins/claude-code/README.md)** | Native Claude Code mod with interactive editor prompts (`ask` / `redact` / `block`), warm worker & `/lacuna` |
| **[OpenAI Codex Plugin](plugins/codex/README.md)** | Native Codex plugin with warm stdio MCP worker, `UserPromptSubmit`/`PostToolUse` hooks & interactive elicitation |
| **[OpenCode Plugin](plugins/opencode/README.md)** | Native OpenCode v2 plugin (Server + CLI TUI + Desktop GUI + RPC) with warm worker & interactive dialogs |
| **[Usage & Integrations](docs/USAGE.md)** | Pre-inference pipes & hooks, warm Python harness SDK + reversible vault, CLI flags, Docker, Homebrew |
| **[Full 18-Suite Benchmarks](BENCHMARKS.md)** | All 18 suites, X9 chat/IDs & X10 contrastive pairs, syntax checks, ablations, and `make gate` |
| **[Architecture & Training](docs/ARCHITECTURE.md)** | `mmBERT-base` design, UTF-8 byte-boundary head, 7-bit INT8 QAT, and 17-round training history |
| **[Security](SECURITY.md)** | Zero-egress guarantees, fail-fast defaults, and vulnerability reporting |
| **[Contributing](CONTRIBUTING.md)** | Dev setup, 156-test zero-xfail suite, pure-neural rules, and running local training rounds |

---

<div align="center">

Licensed under the [Apache 2.0 License](LICENSE).

</div>

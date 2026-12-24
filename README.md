<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="Lacuna" height="64">
</picture>

### A tiny local model that keeps secrets out of your AI agents.

Block or surgically redact secrets in **4-10 ms on Apple Silicon CPU** (**9-13 ms** on 2-vCPU Linux). Fully offline, zero regex, zero allowlists.

<a href="https://leverage.computer/"><img src="https://leverage.computer/icon.svg" alt="" height="20" align="texttop"></a>&nbsp; Made by the team at **[Leverage](https://leverage.computer/)**, the AI-native operating system for startups

[![Website](https://img.shields.io/badge/website-getlacuna.dev-1a35c8?style=flat-square)](https://getlacuna.dev/)
[![Release](https://img.shields.io/github/v/release/leverage-computer/lacuna?style=flat-square&color=1a35c8)](https://github.com/leverage-computer/lacuna/releases/latest)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b?style=flat-square)](https://huggingface.co/leverage-computer/lacuna)
[![Runtime](https://img.shields.io/badge/model-136%20MB%20ONNX%20%7C%20CPU-16a34a?style=flat-square)](docs/ARCHITECTURE.md)
[![License](https://img.shields.io/badge/license-Apache%202.0-5a5d69?style=flat-square)](LICENSE)

[Quick Start](#quick-start) · [Why Lacuna](#why-lacuna) · [Benchmarks](#benchmarks) · [Docs](#documentation)

</div>

---

## The Problem

Developers paste configs, stack traces, and credentials into AI coding agents every day.

Traditional secret scanners rely on hundreds of hand-written regexes and entropy thresholds. That forces a bad trade-off: turn rules up and drown in false alarms on lockfiles, hashes, UUIDs, and placeholders; turn them down and miss plain passwords, non-English messages, and secrets buried in natural text.

## Why Lacuna

Lacuna replaces every regex and allowlist with a single **136 MB neural model** (`42M` active parameters) trained to read context instead of matching prefixes.

* **Catches what pattern matching misses:** Plain passwords, API keys, connection URIs, private keys, and financial PII across **8+ languages** (`EN, DE, FR, ES, PT, JA, ZH, KO`).
* **Ignores lookalikes automatically:** Leaves `${ENV_VAR}` templates, `package-lock.json` checksums, password hashes (`bcrypt`, `argon2`, `PBKDF2`), Stripe test cards, generic JSON `"id"` fields (UUIDs, 40-hex Git SHAs, 32-char IDs), SQL `INSERT` UUIDs, Markdown checklist UUIDs, abbreviated tags (`cus:`, `org:`), prefixed SaaS IDs (`cus_`, `sub_`, `org_`), share/profile URLs, `<@...>` mentions, and multilingual entity/commit prose untouched, hitting **0.0% false alarms** on Betterleaks' own edge cases and **0.4%** on real GitHub code. Completely bare single tokens with zero surrounding context (`08b007a6-...`, `878be9ca...`) can still be flagged conservatively.
* **Redacts without breaking your code:** A learned byte-boundary head trims secrets to the exact byte while keeping quotes, commas, semicolons, and brackets intact (**100.0%** valid JSON, YAML, TOML, Python, XML, and SQL across 140 files after redaction).
* **Fast, native, and 100% offline:** Runs warm in **3.5-10 ms** on Apple M5 Pro (**9-13 ms** on 2-vCPU Linux) via a **21 MB** standalone binary (macOS & Linux) or lightweight Python library (`~190-220 ms` cached cold CLI startup on M5 Pro, `~66 MB` peak RAM in Rust; keep the Python library warm in-process for tight agent loops). No GPU, no cloud calls, and raw secrets never reach logs.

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

Drop it straight into agent prompts, shell pipes, or hooks:

```bash
cat prompt.txt | lacuna && run-my-agent prompt.txt
cat debug.log  | lacuna --redact | llm "Explain why auth failed"
```

Claude Code hooks only block on exit code `2`, so add `|| exit 2`. For example, as a `UserPromptSubmit` hook (needs `jq`):

```bash
jq -r .prompt | lacuna -q || exit 2
```

> Using **Python**, **Docker**, **Homebrew**, or **`pre-commit`**? See **[docs/USAGE.md](docs/USAGE.md)** for the warm in-process Python SDK (with reversible redaction vault) and all integrations.

---

## Benchmarks

Evaluated head-to-head against official `betterleaks v2` and `gitleaks 8.30` binaries on locked test suites with **zero training overlap**. Higher **F1** means better overall accuracy; lower **False Alarms** means less noise on clean text.

| Benchmark | Gitleaks (`F1`) | Betterleaks (`F1`) | **Lacuna (`F1`)** | **Lacuna False Alarms** |
| :--- | :---: | :---: | :---: | :---: |
| **Real GitHub Code** (`CredData`, `n=500`) | 57.9% | 67.9% | **99.2%** | **0.4%** *(vs 3.6%)* |
| **Betterleaks' Edge Cases** (`n=76`) | 23.8% | 88.0% | **100.0%** | **0.0%** *(vs 17.1%)* |
| **8-Language AI Prompts** (`n=516`) | 50.0% | 58.3% | **100.0%** | **0.0%** *(vs 22.8%)* |
| **Blind Context Secrets** (`X6`, `n=219`) | n/a | 39.6% | **98.6%** | **0.0%** *(vs 4.0%)* |

Across all **18 locked suites**, Lacuna reaches **88.93% All-16 Macro F1**, **80.26% Blind-7 Macro F1**, **97.6% X9 Chat/IDs F1** (`100.0%` recall, `4.0%` FPR, `0` span splits), **96.2% X10 10-Class Contrastive Pairs F1** (`92.0%` Strict Pair Accuracy), **0.31% Core-4 FPR**, and **100.0% valid syntax** (`140/140`) on redacted code and config files in **4-10 ms** on Apple M5 Pro CPU (`9-13 ms` on 2-vCPU Linux). See every suite, TruffleHog comparisons, and reproduction commands in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## How It Was Trained

Lacuna builds on `mmBERT-small` with a UTF-8 `Char-CNN`, a learned Linear-Chain CRF, and a sub-token byte-boundary head. We trained it on a single Mac across **16 rounds of iterative adversarial training, hard-example mining, teacher distillation, LwF-QAT + L2-SP, and same-basin model souping**: larger local models red-teamed earlier rounds with disguised secrets and lookalikes, and each round's misses and false alarms became targeted training data for the next (77,909 examples, strictly separated from every eval suite).

Read the full breakdown in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Documentation

| Guide | What's inside |
| :--- | :--- |
| **[Usage & Integrations](docs/USAGE.md)** | CLI flags, in-process Python SDK + reversible vault, Docker, Homebrew, `pre-commit` |
| **[Full 18-Suite Benchmarks](BENCHMARKS.md)** | All 18 suites, X9 chat/IDs & X10 contrastive pairs, syntax checks, ablations, and `make gate` |
| **[Architecture & Training](docs/ARCHITECTURE.md)** | Model design, UTF-8 byte-boundary head, INT8 QAT, and 16-round iterative training history |
| **[Security](SECURITY.md)** | Zero-egress guarantees, fail-fast defaults, and vulnerability reporting |
| **[Contributing](CONTRIBUTING.md)** | Dev setup, 121-test suite, pure-neural rules, and running local training rounds |

---

<div align="center">

Licensed under the [Apache 2.0 License](LICENSE).

</div>

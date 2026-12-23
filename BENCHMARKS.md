# Benchmarks & Reproducibility Guide

Lacuna is evaluated against **Official TruffleHog `3.100.2`** (`--no-verification`), **Official Betterleaks v2**, and **Official Gitleaks `8.30.1`** across **17 locked, strictly zero-leakage benchmarks** (`0` SHA-256 training overlap across all 16 locked eval JSONL files, integrity-verified by [eval/suite_manifest.json](eval/suite_manifest.json)) plus an automated **Retain/Drop Regression Gate** ([eval/regression_gate.py](eval/regression_gate.py)).

---

## 1. Verified `v1.0.2` Results (136.5 MB Cross-CPU QAT INT8 ONNX on CPU)

All numbers below come from running the single promoted **136.5 MB INT8 ONNX** bundle (`checkpoints/v3_onnx/model_int8.onnx` — `mmBERT-small` + UTF-8 byte `Char-CNN` + Fake-INT8 LwF-QAT with `reduce_range=True` for overflow-free x86_64 AVX2/VNNI & ARM64 parity + Learned Linear-Chain CRF + Contextual Sub-Token UTF-8 Byte-Boundary Head, zero PyTorch, zero regex, zero heuristics) on **Apple M5 Pro CPU** (18-core, 64 GB RAM; on a smaller 2-vCPU Linux container/VM, warm in-process inference runs in `9–13 ms` on short text, cold CLI startup takes `~1.7 s`, and multi-chunk 34 KB logs take `~18 s`):

### Core Real-World, Syntax, Chat-IDs & Edge Suites (10 Suites)

| Suite (`n`) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.0.2` (136.5 MB CPU)** | M5 Pro CPU (`p50` / `p95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`creddata`** (`500`, unseen real GitHub code) | 0.0% F1 | 57.9% F1 *(1.2% FPR)* | 67.9% F1 *(3.6% FPR)* | **99.2% F1** *(**99.2% Rec**, 0.8% FPR, **95.2% Exact**)* | **`7.0 ms` / `13.1 ms`** |
| **`edges`** (`76`, Betterleaks v2 edge tests) | 26.1% F1 | 23.8% F1 *(4.9% FPR)* | 88.0% F1 *(17.1% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 92.1% Span)* | **`4.7 ms` / `10.1 ms`** |
| **`agentic`** (`516`, 8-lang prompts, secrets-only) | 32.1% F1 | 50.0% F1 *(10.5% FPR)* | 58.3% F1 *(22.8% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 94.4% Span)* | **`10.0 ms` / `17.6 ms`** |
| **`syntax`** (`240`, `X8` real-parser code/configs + hard negs) | — | — | 97.4% F1 *(70.3% Span)* | **100.0% F1** *(**0.0% FPR, 93.2% Exact, 96.9% Span, 99.3% SynOK**)* | **`11.4 ms` / `19.8 ms`** |
| **`x9-chat-ids`** (`270`, `X9` entity IDs, UUID/SHA, IBAN, single-span) | — | — | — | **87.3% F1** *(**100% Rec**, 23.3% FPR\*, **81.2% Exact**, **0 splits**)* | **`7.9 ms` / `16.0 ms`** |
| **`public`** (`400`, CredData + Slack/Jira + 6-lang PII) | — | 36.5% F1 *(5.8% FPR)* | 48.8% F1 *(9.2% FPR)* | **87.8% F1** *(78.6% Rec, **0.8% FPR**, 86.5% Span)* | **`10.9 ms` / `33.0 ms`** |
| **`gold`** (`320`, 8-lang gold benchmark) | — | 60.3% F1 *(3.3% FPR)* | 64.3% F1 *(23.3% FPR)* | **98.0% F1** *(96.0% Rec, **0.0% FPR**, 91.9% Span)* | **`9.3 ms` / `15.6 ms`** |
| **`stress`** (`240`, 8-lang wild stress) | — | 19.1% F1 *(18.5% FPR)* | 34.0% F1 *(22.2% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 78.4% Span)* | **`11.4 ms` / `22.3 ms`** |
| **`betterleaks-rules`** (`944`, 448 rules zero-shot) | — | 84.6% F1 *(28.9% FPR)* | 94.1% F1 *(28.2% FPR)* | **86.3% F1** *(88.7% Rec, 77.5% Span)* | **`6.7 ms` / `14.0 ms`** |
| **`gitleaks-rules`** (`754`, 215 rules zero-shot) | — | 97.5% F1 *(6.6% FPR)* | 95.8% F1 *(7.5% FPR)* | **88.5% F1** *(94.5% Rec, **23.9% FPR**, 82.7% Span)* | **`6.2 ms` / `12.6 ms`** |

### 100% Blind Third-Party External Audit (7 Untouched Suites)

Zero rows from these seven independent third-party test splits were ever seen during training (`0` SHA-256 overlap verified by `make check-leakage`):

| Blind External Benchmark (`0` Train Overlap) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.0.2` (136.5 MB CPU)** |
| :--- | :---: | :---: | :---: | :---: |
| **`X1: MongoDB Kingfisher` Official Rules** (`n=616`) | 17.2% F1 | 60.9% F1 | 63.2% F1 | **66.6% F1** *(**81.8% Rec**, `6.1 ms`)* |
| **`X2: Arthur-AI` Enterprise Prompts** (`n=588`, password spans) | 0.0% F1 | 12.1% F1 | 12.6% F1 | **93.0% F1** *(**96.9% Rec, 11.6% FPR, 92.0% Exact**, `8.3 ms`)* |
| **`X3: Yelp detect-secrets` 27-Plugin Tests** (`n=140`) | 29.6% F1 | 40.8% F1 | 45.3% F1 | **52.6% F1** *(**52.2% Rec**, 35.3% Exact, `4.2 ms`)* |
| **`X4: UM-DLP` Public PCI-DSS & Financial PII** (`n=448`) | 2.6% F1 | 3.5% F1 | 3.5% F1 | **60.9% F1** *(**86.8% Prec, 7.1% FPR**, `9.0 ms`)* |
| **`X5: CredDetX` Official Test Split** (`n=600`, multi-KB docs) | — | — | — | **91.3% F1** *(**91.0% Rec, 8.3% FPR, 78.6% Span, 68.3% Exact**, `85.4 ms`)* |
| **`X6: egemma Context Secrets` Test Split** (`n=219`) | — | — | 39.6% F1 *(4.0% FPR)* | **98.2% F1** *(**96.5% Rec, 0.0% FPR, 94.2% Exact**, `6.2 ms`)* |
| **`X7: egemma Hard Lookalikes` Holdout** (`n=464`) | — | — | 85.7% F1 *(5.2% FPR)* | **99.4% F1** *(**99.1% Rec, 0.4% FPR, 94.2% Exact**, `10.3 ms`)* |

> **\*About `x9-chat-ids` (`v1.0.1 → v1.0.2`):** `v1.0.2` lifted `X9` from **`69.1%` F1 (`65.3%` FPR, `12` span splits)** to **`87.3%` F1 (`100.0%` Recall, `23.3%` FPR, `0` splits)** — `0/25` FPs on `<@id>` mentions, `0/25` on `userId`/`ownerId`/URLs, and `0/20` on clean code. The remaining 35 FPs are generic JSON `"id"` UUID/SHA fields (`16/30`), prefixed `cus_`/`sub_` entity IDs (`15/25`), and unseen multilingual ID phrasing (`4/25`), intentionally locked as the target headroom for Gen 15+.
>
> **Why Betterleaks `--confidence medium` wasn't enough:** Raising Betterleaks v2 to `--confidence medium` lowers its FPR on `edges` (`17.1% → 2.4%`), but disables generic credential rules and causes recall on real GitHub code (`creddata`) to collapse from `53.2%` to **`3.6%`**. Lacuna `v1.0.0` achieves **99.2% recall (`0.4%` FPR)** on `creddata`, **100.0% F1 (`0.0%` FPR)** on `edges`, and **100.0% valid redacted code syntax (`93.0%` Exact Span F1)** on `syntax` simultaneously with zero rules to tune.

---

## 2. Controlled Training Ablation & Retain/Drop Audit (`Round 9 → Round 14 / v1.0.2`)

Every training iteration was A/B tested on the locked suites, retaining only empirical winners:

| Model Variant | Size (ONNX) | Core-4 Macro F1 (Avg FPR) | Blind-7 / Blind-4 F1 | **All-16 / All-12 F1** | All-16 Exact Span | `X8` Syntax OK | M5 Pro `p50` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Round 9` INT8 (Baseline: `Qwen3-0.6B` teacher) | 136.4 MB | 95.18% (0.82%) | — / 59.45% | — / 82.73% | — | — | 7.22 ms | Baseline |
| `+ Round 10a` Multi-Teacher (`google/gemma-4-E2B-it` + `mmBERT-base` KD) | 136.4 MB | 95.78% (2.06%) | — / 65.00% | — / 84.60% | — | — | 7.21 ms | **RETAINED** |
| `+ Round 10b` UTF-8 Byte `CharCNNFusion` Side-Branch (PTQ INT8) | 136.5 MB | 95.73% (1.22%) | — / 67.46% | — / 85.40% | — | — | 7.50 ms | **RETAINED** |
| `+ Round 10 QAT` Per-Channel Fake-INT8 QAT | 136.5 MB | 95.90% (1.22%) | — / 67.86% | — / 85.56% | — | — | 7.60 ms | Superseded |
| `+ Round 11 LwF-QAT` Live Ephemeral Contrastives + LwF Anchor | 136.5 MB | 95.98% (1.02%) | 71.45% / 68.41% | 84.65% / 86.00% | 60.45% | 67.1% | 7.52 ms | Superseded |
| `+ Round 12 CharBoundary + LwF-QAT` | 136.5 MB | 96.64% (0.31%) | 77.66% / 66.50% | 87.69% / 85.44% | 67.25% | 100.0% | 7.35 ms | Superseded |
| `+ Round 13 Chunk-Mined + Implicit-Auth + 4-Way LwF-QAT` (`v1.0.0` / `model-v1`) | 136.5 MB | 96.80% (0.31%) | 79.51% / 67.36% | 88.58% / 85.85% | 70.06% | 100.0% | 7.08 ms | Superseded |
| `+ Cross-CPU INT8 Export (`reduce_range=True`, `v1.0.1` / `model-v2`)` | 136.5 MB | 96.81% (0.31%) | 79.76% / 67.75% | 88.64% / 85.92% | 70.31% | 100.0% | 8.68 ms | Superseded |
| **`+ Round 14 Entity-ID32 + Full-IBAN + Single-Span LwF-QAT (`v1.0.2` / `model-v3`)`** | **136.5 MB** | **96.75% (0.41%)** | **80.27%** / **68.26%** | **88.86%** / **86.07%** | **70.63%** | **99.3%** | **8.16 ms** | **SHIPPED `v1.0.2`** |

Additional engineering upgrades verified & retained:
* **Random 32-Char Entity-ID Contrastives, Full-Span IBAN Boundaries & Single-Span Consistency (`Round 14 / v1.0.2`):** Trained 4-way LwF-QAT on 63,975 zero-leakage rows anchoring replay on frozen `model-v2` (`reduce_range=True`). Eliminated false alarms on random 20–36 char entity IDs (`userId`, `ownerId`, `<@id>` mentions, `/s/<id>` & `/users/<id>` URLs: `1/27 → 27/27` clean zero-shot on held-out Leverage messages), fixed full-span IBAN prefix/suffix redaction (`DE89`, `NL91 ABNA`, compact JSON), caught numeric-`sub` unique-signature JWTs, eliminated mid-span label splits on opaque Bearer tokens & buried log DB URIs, pushed **Blind-7 Macro F1 over 80%** (`79.76% → 80.27%`), cut `X5 CredDetX` FPR (`11.0% → 8.3%`, `+1.6%` F1, `+3.7%` Exact), and lifted All-16 Macro F1 (`88.64% → 88.86%`) and Exact Span F1 (`70.31% → 70.63%`).
* **Chunk-Level Multi-KB Hard-Negative Mining + 4-Way LwF-QAT (`Round 13 / v1.0.0`):** Mining exact 650-char sliding-window FP chunks on disjoint `CredDetX dev` docs plus 1:1 implicit auth-verb contrastives, K8s base64 `Secret`/`ConfigMap` pairs, 32-hex secret pairs, and multilingual financial PII contrastives — while anchoring replay rows on frozen Round 12 emissions, rubric, `char_logits`, and CRF — crushed `X5 CredDetX` FPR 3.3× (`37.7% → 11.3%`, `+9.7%` F1, `+44.1%` Span F1), lifted `X8` Zero-Leak `84.3% → 91.4%` (`93.0%` Exact Span F1), lifted `CredData` to **`99.4%` F1 (`96.3%` Exact)**, and recovered `X2 Arthur-AI` to **`93.1%` F1 (`96.3%` Recall)**.
* **Pure-Neural Sub-Token UTF-8 Byte-Boundary Head + Exact Contiguous MLE Decoding (`Round 12–13`):** A 29K-parameter (`+20 KB` ONNX) byte-level head fuses transformer hidden states with `Char-CNN` byte features (`char_logits: (B, L, 16)`) and decodes the exact contiguous maximum-likelihood byte window in both Python and Rust — maintaining **`100.0%`** real-parser syntax validity (`140/140`) across both x86_64 and ARM64 INT8 runtimes and pushing All-16 Exact Span F1 to **`70.06%`**.
* **Sliding-Window Large-File Scanning:** Triggers only when `tokens > 512` (`chunk_chars=650`, `overlap=150`); catches buried and seam-straddling multi-secrets across 20 KB+ logs with zero overhead on short prompts (`tests/test_adversarial_and_fp_hardening.py`).
* **Minified `tokenizer.json` + Parallel Load + Standalone 21 MB Rust CLI (`rust-cli/`):** Minifying `tokenizer.json` (`34.4 MB → 13.7 MB`) cut tokenizer load 3.3×; combined with parallel tokenizer+ORT loading in Rust, cold CLI startup dropped from `561 ms` (Python) to **`350–360 ms`** (Rust) on Apple M5 Pro (`~1.7 s` on 2-vCPU Linux VMs) with 100% bit-exact output parity across all automated tests.

---

## 3. How to Run & Reproduce Benchmarks

All 17 evaluation suites and the automated retain/drop regression gate are wired into [eval/run_benchmarks.py](eval/run_benchmarks.py) and [eval/regression_gate.py](eval/regression_gate.py):

```bash
# Fast core + syntax + X9 chat/IDs shootout (~20 seconds on CPU)
make benchmark-fast

# Locked X9 chat, entity IDs, UUID/SHA, IBAN & single-span suite (~3s on CPU)
make benchmark-x9

# Real-parser code/config syntax preservation + hard negatives (X8)
make benchmark-syntax

# All 7 blind third-party external suites (X1-X7)
make benchmark-blind

# Full 17-suite benchmark + JSON output
make benchmark

# Automated Retain/Drop Regression Gate (17-suite diff, per-row flips, clean codebase sweep & leakage check)
make gate          # Compare existing eval/latest_benchmark.json against eval/v3_baseline_audit.json
make gate-run      # Run all 17 suites fresh and gate against eval/v3_baseline_audit.json

# Verify SHA-256 suite_manifest.json integrity & 0 train overlap across all locked suites
make check-leakage

# Run all 67 unit, syntax-preservation, hard-negative, clean-codebase, adversarial, gate, installer & Rust parity tests
make test
```

If `gitleaks` (`brew install gitleaks`) or `betterleaks` (`brew install betterleaks`) are not installed, the runner skips them cleanly.

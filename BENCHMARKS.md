# Benchmarks & Reproducibility Guide

Lacuna is evaluated head-to-head against **TruffleHog `3.100.2`** (`--no-verification`), **Betterleaks v2**, and **Gitleaks `8.30.1`** across **18 locked, zero-leakage benchmarks** (`0` SHA-256 overlap with training data across all 17 eval JSONL files, verified by [eval/suite_manifest.json](eval/suite_manifest.json)) and gated by [eval/regression_gate.py](eval/regression_gate.py).

For model architecture, quantization, and training details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 1. Verified `v1.3.0` Results (`Model v9`, 308.3 MB INT8 ONNX on CPU)

All Lacuna numbers below are measured with the default `308.3 MB` INT8 ONNX bundle (`checkpoints/v9_onnx/model_int8.onnx`, zero PyTorch, zero regex) on **Apple M5 Pro CPU** (18-core, 64 GB RAM).

### Core, Syntax, Chat-IDs, Contrastive Pairs & Edge Suites (11 Suites)

| Suite (`n`) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.3.0` (308.3 MB CPU)** | M5 Pro CPU (`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`creddata`** (`500`, unseen real GitHub code) | 0.0% F1 | 57.9% F1 *(1.2% FPR)* | 67.9% F1 *(3.6% FPR)* | **99.0% F1** *(**98.4% Rec, 0.4% FPR, 98.0% Span, 95.3% Exact**)* | **`10.2 ms`** |
| **`edges`** (`76`, Betterleaks v2 edge tests) | 26.1% F1 | 23.8% F1 *(4.9% FPR)* | 88.0% F1 *(17.1% FPR)* | **97.1% F1** *(**94.3% Rec, 0.0% FPR, 94.6% Span, 94.6% Exact**)* | **`7.0 ms`** |
| **`agentic`** (`516`, 8-lang prompts, secrets-only) | 32.1% F1 | 50.0% F1 *(10.5% FPR)* | 58.3% F1 *(22.8% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 92.3% Span, **90.6% Exact**)* | **`17.0 ms`** |
| **`syntax`** (`240`, `X8` real-parser code/configs + hard negs) | — | — | 97.4% F1 *(70.3% Span)* | **100.0% F1** *(**0.0% FPR, 100.0% Span, 98.0% Exact, 100.0% SynOK**)* | **`20.0 ms`** |
| **`x9-chat-ids`** (`270`, `X9` entity IDs, UUID/SHA, IBAN, single-span) | — | 69.6% F1 *(0.0% FPR)* | 75.0% F1 *(0.0% FPR)* | **97.6% F1** *(**100% Rec, 4.0% FPR\*, 97.6% Exact, 0 splits**)* | **`13.1 ms`** |
| **`x10-pairs`** (`400`, `X10` 10-class 1-to-1 contrastive pairs) | — | 77.4% F1 *(63.0% Pair)* | 87.9% F1 *(78.0% Pair)* | **98.5% F1** *(**100% Rec, 3.0% FPR, 97.0% Pair Acc, 96.2% Exact**)* | **`13.4 ms`** |
| **`public`** (`400`, CredData + Slack/Jira + 6-lang PII) | — | 36.5% F1 *(5.8% FPR)* | 48.8% F1 *(9.2% FPR)* | **87.7% F1** *(80.0% Rec, **5.8% FPR†**, 85.8% Span, **82.4% Exact**)* | **`17.9 ms`** |
| **`gold`** (`320`, 8-lang gold benchmark) | — | 60.3% F1 *(3.3% FPR)* | 64.3% F1 *(23.3% FPR)* | **97.4% F1** *(95.0% Rec, **0.0% FPR**, 86.0% Span, 85.1% Exact)* | **`17.1 ms`** |
| **`stress`** (`240`, 8-lang wild stress) | — | 19.1% F1 *(18.5% FPR)* | 34.0% F1 *(22.2% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 87.7% Span, **85.9% Exact**)* | **`18.3 ms`** |
| **`betterleaks-rules`** (`944`, 448 rules zero-shot) | — | 84.6% F1 *(28.9% FPR)* | 94.1% F1 *(28.2% FPR)* | **86.0% F1** *(88.8% Rec, 78.3% Span, 70.2% Exact)* | **`11.5 ms`** |
| **`gitleaks-rules`** (`754`, 215 rules zero-shot) | — | 97.5% F1 *(6.6% FPR)* | 95.8% F1 *(7.5% FPR)* | **88.6% F1** *(93.3% Rec, 21.9% FPR, 85.5% Span, 79.7% Exact)* | **`11.2 ms`** |

### 100% Blind Third-Party External Audit (7 Untouched Suites)

Zero rows from these seven external splits were ever seen during training (`0` SHA-256 overlap verified by `make check-leakage`):

| Blind External Benchmark (`0` Train Overlap) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.3.0` (308.3 MB CPU)** |
| :--- | :---: | :---: | :---: | :---: |
| **`X1: MongoDB Kingfisher` Official Rules** (`n=616`) | 17.2% F1 | 60.9% F1 | 63.2% F1 | **65.2% F1** *(**83.3% Rec**, `10.7 ms`)* |
| **`X2: Arthur-AI` Enterprise Prompts** (`n=588`, password spans) | 0.0% F1 | 12.1% F1 | 12.6% F1 | **91.6% F1** *(**95.2% Rec**, 12.6% FPR, **89.5% Exact**, `14.7 ms`)* |
| **`X3: Yelp detect-secrets` 27-Plugin Tests** (`n=140`) | 29.6% F1 | 40.8% F1 | 45.3% F1 | **51.5% F1** *(**52.2% Rec**, 35.6% Exact, `6.8 ms`)* |
| **`X4: UM-DLP` Public PCI-DSS & Financial PII** (`n=448`) | 2.6% F1 | 3.5% F1 | 3.5% F1 | **68.8% F1** *(**97.5% Prec, 1.3% FPR**, `15.4 ms`)* |
| **`X5: CredDetX` Official Test Split** (`n=600`, multi-KB docs) | — | — | — | **94.4% F1** *(**95.3% Rec, 6.7% FPR, 83.0% Span, 74.3% Exact**, `106.8 ms`)* |
| **`X6: egemma Context Secrets` Test Split** (`n=219`) | — | — | 39.6% F1 *(4.0% FPR)* | **99.3% F1** *(**98.6% Rec, 0.0% FPR, 95.6% Span, 93.6% Exact**, `12.1 ms`)* |
| **`X7: egemma Hard Lookalikes` Holdout** (`n=464`) | — | — | 85.7% F1 *(5.2% FPR)* | **100.0% F1** *(**100.0% Rec, 0.0% FPR, 99.0% Span, 95.2% Exact**, `19.3 ms`)* |

### Notes on Methodology & Outliers

* **\*`x9-chat-ids` & `x10-pairs`:** `v1.3.0` (`Model v9`) holds `X9` at **97.6% F1** (`100%` recall, `4.0%` FPR, `0` span splits) and sets new records on `X10` (**98.5% F1**, **97.0% Strict Pair Accuracy**, **3.0% FPR**, `100%` recall across all 10 classes), `X6` (**99.3% F1**), and **All-16 Exact Span F1 (73.30%)**, while cutting bare-shell stdout false alarms in the 52-case blind agent tool matrix from `15/22` (`v8` bare) down to **`1/22`** (`51/52` overall, `14/14` secret Bash recall, `12/12` header-bleed protection).
* **†`public` (`5.8%` raw FPR):** `eval/public_real_eval.jsonl` is kept strictly locked and unaltered. The 6 newly flagged "negative" rows (`pub_neg_0235`, `pub_neg_0237`, `pub_neg_0243`, `pub_neg_0248`, `pub_neg_0251`, `pub_neg_0272`) come from mislabeled upstream `Podric/prowl-secrets-corpus` records that contain literal hardcoded credentials (`api_key`, `password`, `secret`). Once Round 17 purged `1,404` poisoned `prowl` rows from training, `mmBERT-base` began flagging those real credentials.
* **Why Betterleaks `--confidence medium` wasn't enough:** Raising Betterleaks v2 to `--confidence medium` reduces its `edges` FPR (`17.1% → 2.4%`), but disables generic credential rules and collapses its recall on real GitHub code (`creddata`) from `53.2%` to **3.6%**.

---

## 2. Retain/Drop Ablation History (`Round 9 → v1.3.0`)

Every generation was A/B tested on the locked suites against the previous baseline, promoting only empirical winners (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for what changed in each round):

| Model Variant | Size (ONNX) | Core-4 Macro F1 (Avg FPR) | Blind-7 / Blind-4 F1 | **All-16 / All-12 F1** | All-16 Exact Span | `X8` Syntax OK | M5 Pro `p50` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Round 9` INT8 (Baseline: `Qwen3-0.6B` KD) | 136.4 MB | 95.18% (0.82%) | — / 59.45% | — / 82.73% | — | — | 7.22 ms | Baseline |
| `+ Round 10a` Multi-Teacher (`Gemma-4-E2B` + `mmBERT-base` KD) | 136.4 MB | 95.78% (2.06%) | — / 65.00% | — / 84.60% | — | — | 7.21 ms | Retained |
| `+ Round 10b` UTF-8 Byte `CharCNNFusion` (PTQ INT8) | 136.5 MB | 95.73% (1.22%) | — / 67.46% | — / 85.40% | — | — | 7.50 ms | Retained |
| `+ Round 10 QAT` Per-Channel Fake-INT8 QAT | 136.5 MB | 95.90% (1.22%) | — / 67.86% | — / 85.56% | — | — | 7.60 ms | Superseded |
| `+ Round 11 LwF-QAT` Ephemeral Contrastives | 136.5 MB | 95.98% (1.02%) | 71.45% / 68.41% | 84.65% / 86.00% | 60.45% | 67.1% | 7.52 ms | Superseded |
| `+ Round 12` UTF-8 Byte-Boundary Head + LwF-QAT | 136.5 MB | 96.64% (0.31%) | 77.66% / 66.50% | 87.69% / 85.44% | 67.25% | 100.0% | 7.35 ms | Superseded |
| `+ Round 13` Chunk-Mined + Implicit-Auth (`v1.0.0` / `v1`) | 136.5 MB | 96.80% (0.31%) | 79.51% / 67.36% | 88.58% / 85.85% | 70.06% | 100.0% | 7.08 ms | Superseded |
| `+ Cross-CPU INT8` (`reduce_range=True`, `v1.0.1` / `v2`) | 136.5 MB | 96.81% (0.31%) | 79.76% / 67.75% | 88.64% / 85.92% | 70.31% | 100.0% | 8.68 ms | Superseded |
| `+ Round 14` Entity-ID32 + Full-IBAN (`v1.0.2` / `v3`) | 136.5 MB | 96.75% (0.41%) | 80.27% / 68.26% | 88.86% / 86.07% | 70.63% | 99.3% | 8.16 ms | Superseded |
| `+ Round 15` ID/UUID/SHA + 3-Way Soup (`v1.0.3` / `v4`) | 136.5 MB | 96.98% (0.31%) | 80.32% / 68.56% | 88.95% / 86.26% | 71.51% | 100.0% | 6.77 ms | Superseded |
| `+ Round 16` UUID Secrets + L2-SP Soup (`v1.0.4` / `v5`) | 136.5 MB | 96.92% (0.31%) | 80.26% / 68.19% | 88.93% / 86.15% | 71.50% | 100.0% | 7.16 ms | Superseded |
| `+ Round 17` `mmBERT-base` Clean Retrain (`v1.1.0` / `v6`) | 298.3 MB | 95.93% (1.56%†) | 81.07% / 68.73% | 88.90% / 85.82% | 72.62% | 100.0% | 11.28 ms | Superseded |
| `+ Outlier-Safe INT8` (FP32 `mlp/Wo` + `Gemm`, `v1.1.1` / `v7`) | 308.4 MB | 95.93% (1.56%†) | 81.09% / 68.64% | 88.91% / 85.81% | 72.56% | 100.0% | 11.46 ms | Superseded |
| `+ Cross-CPU LwF-QAT Micro-Polish Soup` (`v1.1.2–1.2.0` / `v8`) | 308.4 MB | 95.88% (1.56%†) | 81.56% / 69.40% | 89.17% / 86.12% | 73.27% | 100.0% | 11.37 ms | Superseded |
| **`+ Round 18 Tool-Context LwF-QAT Soup` (`v1.3.0` / `v9`)** | **308.3 MB** | **95.93% (1.56%†)** | **81.54%** / **69.27%** | **89.16%** / **86.07%** | **73.30%** | **100.0%** | **13.07 ms** | **PROMOTED** |

### Parity & Regression Guarantees

* **Zero false positives on Lacuna's own production source files:** `0/9` FPs across FP32, ARM64 NEON, and x86_64 AVX2 per-tensor runtimes, enforced automatically by `make test` and `make gate`.
* **Cross-CPU INT8 parity:** Keeping head `Gemm` nodes and extreme activation-outlier `mlp/Wo` layers (`layers.{12,18,20,21}`) in exact FP32 maintains tight per-tensor x86_64 AVX2 parity (`max_rubric_diff_pertensor_vs_torch = 0.054`, `4.9×` tighter than `v8`), locked permanently by `test_int8_pertensor_cross_cpu_parity`.
* **Net gain in `v1.3.0` (`Model v9`) over `v8`:** `+34 fixed / -27 regressed` (`net +7`, **10 fewer FPs** across the 18 locked suites), lifting `X10` Contrastive Pairs to **98.5% F1 / 97.0% Pair Acc / 3.0% FPR**, `X6` to **99.3% F1**, `X5` Exact Span F1 to **74.3%** (`6.7%` FPR), and `X2` Arthur-AI to **91.6% F1** (`12.6%` FPR), while cutting bare-shell stdout false alarms by **3×** (`21/22` clean vs `7/22` bare `v8`) under `$ <cmd>` context.

---

## 3. How to Run & Reproduce

All 18 suites and the automated retain/drop gate are wired into [eval/run_benchmarks.py](eval/run_benchmarks.py) and [eval/regression_gate.py](eval/regression_gate.py):

```bash
# Fast core + syntax + X9 chat/IDs shootout (~20s on CPU)
make benchmark-fast

# Individual targeted suites
make benchmark-x9        # X9 chat, entity IDs, UUID/SHA, IBAN & single-span (~3s)
make benchmark-x10       # X10 10-class 1-to-1 contrastive pairs (~4s)
make benchmark-syntax    # X8 real-parser syntax preservation + hard negatives
make benchmark-blind     # All 7 blind third-party external suites (X1-X7)

# Full 18-suite benchmark + JSON output
make benchmark

# Automated Retain/Drop Regression Gate (vs eval/v9_baseline_audit.json)
make gate                # Diff existing eval/latest_benchmark.json
make gate-run            # Run all 18 suites fresh and gate

# Verify SHA-256 suite_manifest.json integrity & 0 train overlap
make check-leakage

# Run all 159 Python tests (unit, syntax, hard negatives, Bash context, cross-CPU parity, Rust parity, plugins)
make test
```

If `gitleaks` (`brew install gitleaks`) or `betterleaks` (`brew install betterleaks`) are not installed, the runner skips them automatically.

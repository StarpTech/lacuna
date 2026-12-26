# Benchmarks & Reproducibility Guide

Lacuna is evaluated head-to-head against **TruffleHog `3.100.2`** (`--no-verification`), **Betterleaks v2**, and **Gitleaks `8.30.1`** across **23 locked, zero-leakage benchmarks** (`0` SHA-256 overlap with training data across all 22 eval JSONL files, verified by [eval/suite_manifest.json](eval/suite_manifest.json)) and gated by [eval/regression_gate.py](eval/regression_gate.py).

For model architecture, quantization, and training details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 1. Verified `v1.6.0` Results (`Model v12`, 308.1 MB INT8 ONNX on CPU)

All Lacuna numbers below are measured with the default `308.1 MB` INT8 ONNX bundle (`checkpoints/v12_onnx/model_int8.onnx`, zero PyTorch, zero regex) on **Apple M5 Pro CPU** (18-core, 64 GB RAM).

### Core, Syntax, Agent-Session, Long-Context, Wild-Clean & Edge Suites (15 Suites)

| Suite (`n`) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.6.0` (308.1 MB CPU)** | M5 Pro CPU (`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`creddata`** (`500`, unseen real GitHub code) | 0.0% F1 | 57.9% F1 *(1.2% FPR)* | 67.9% F1 *(3.6% FPR)* | **99.2% F1** *(**98.4% Rec, 0.0% FPR, 97.9% Span, 95.5% Exact**)* | **`9.0 ms`** |
| **`edges`** (`76`, Betterleaks v2 edge tests) | 26.1% F1 | 23.8% F1 *(4.9% FPR)* | 88.0% F1 *(17.1% FPR)* | **97.1% F1** *(**94.3% Rec, 0.0% FPR, 94.6% Span, 94.6% Exact**)* | **`5.7 ms`** |
| **`agentic`** (`516`, 8-lang prompts, secrets-only) | 32.1% F1 | 50.0% F1 *(10.5% FPR)* | 58.3% F1 *(22.8% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 92.6% Span, **91.0% Exact**)* | **`15.1 ms`** |
| **`syntax`** (`240`, `X8` real-parser code/configs + hard negs) | — | — | 97.4% F1 *(70.3% Span)* | **100.0% F1** *(**0.0% FPR, 99.8% Span, 97.4% Exact, 100.0% SynOK**)* | **`16.9 ms`** |
| **`x9-chat-ids`** (`270`, `X9` entity IDs, UUID/SHA, IBAN, single-span) | — | 69.6% F1 *(0.0% FPR)* | 75.0% F1 *(0.0% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR\*, 100.0% Exact, 0 splits**)* | **`10.5 ms`** |
| **`x10-pairs`** (`400`, `X10` 10-class 1-to-1 contrastive pairs) | — | 77.4% F1 *(63.0% Pair)* | 87.9% F1 *(78.0% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 99.0% Exact**)* | **`12.1 ms`** |
| **`x11-agent-runtime`** (`440`, `X11` 8-surface AI agent runtime pairs) | — | 44.6% F1 *(25.4% Pair)* | 61.3% F1 *(39.1% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 98.2% Exact**)* | **`13.3 ms`** |
| **`x12-agent-sessions`** (`520`, `X12` 8-surface coding-agent session breadth) | — | 59.0% F1 *(41.9% Pair)* | 80.8% F1 *(65.0% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 95.2% Exact**)* | **`12.4 ms`** |
| **`x14-wild-clean`** (`1000`, `X14` zero-secret negative stress, 11 langs, up to 12 KB) | — | 13.80% FPR | 15.80% FPR | **8.00% FPR** *(**92.00% Clean**, 8 0-span FPs)* | **`76.4 ms`** |
| **`x15-long-haystack`** (`200`, `X15` 2–18 KB haystack pairs, seams + 10 langs) | — | 71.8% F1 *(56.0% Pair)* | 79.1% F1 *(62.0% Pair)* | **99.5% F1** *(**100% Rec, 1.0% FPR, 99.0% Pair Acc, 95.0% Exact**)* | **`329.3 ms`** |
| **`public`** (`400`, CredData + Slack/Jira + 6-lang PII) | — | 36.5% F1 *(5.8% FPR)* | 48.8% F1 *(9.2% FPR)* | **86.8% F1** *(78.6% Rec, **5.8% FPR†**, 84.8% Span, **81.3% Exact**)* | **`15.7 ms`** |
| **`gold`** (`320`, 8-lang gold benchmark) | — | 60.3% F1 *(3.3% FPR)* | 64.3% F1 *(23.3% FPR)* | **96.9% F1** *(94.0% Rec, **0.0% FPR**, 86.1% Span, **85.2% Exact**)* | **`13.9 ms`** |
| **`stress`** (`240`, 8-lang wild stress) | — | 19.1% F1 *(18.5% FPR)* | 34.0% F1 *(22.2% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 87.2% Span, **84.2% Exact**)* | **`16.4 ms`** |
| **`betterleaks-rules`** (`944`, 448 rules zero-shot) | — | 84.6% F1 *(28.9% FPR)* | 94.1% F1 *(28.2% FPR)* | **86.3% F1** *(88.8% Rec, 79.8% Span, 72.8% Exact)* | **`10.1 ms`** |
| **`gitleaks-rules`** (`754`, 215 rules zero-shot) | — | 97.5% F1 *(6.6% FPR)* | 95.8% F1 *(7.5% FPR)* | **89.7% F1** *(93.6% Rec, 18.9% FPR, 86.7% Span, 81.4% Exact)* | **`9.8 ms`** |

### 100% Blind Third-Party External Audit (8 Untouched Suites)

Zero rows from these eight external splits were ever seen during training (`0` SHA-256 overlap verified by `make check-leakage`):

| Blind External Benchmark (`0` Train Overlap) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.6.0` (308.1 MB CPU)** |
| :--- | :---: | :---: | :---: | :---: |
| **`X1: MongoDB Kingfisher` Official Rules** (`n=616`) | 17.2% F1 | 60.9% F1 | 63.2% F1 | **66.1% F1** *(**82.1% Rec**, `9.4 ms`)* |
| **`X2: Arthur-AI` Enterprise Prompts** (`n=588`, password spans) | 0.0% F1 | 12.1% F1 | 12.6% F1 | **94.4% F1** *(**94.6% Rec, 5.8% FPR**, **93.4% Exact**, `12.7 ms`)* |
| **`X3: Yelp detect-secrets` 27-Plugin Tests** (`n=140`) | 29.6% F1 | 40.8% F1 | 45.3% F1 | **50.0% F1** *(46.3% Rec, 35.6% FPR, **41.9% Exact**, `6.2 ms`)* |
| **`X4: UM-DLP` Public PCI-DSS & Financial PII** (`n=448`) | 2.6% F1 | 3.5% F1 | 3.5% F1 | **68.0% F1** *(**99.2% Prec, 0.4% FPR**, `13.6 ms`)* |
| **`X5: CredDetX` Official Test Split** (`n=600`, multi-KB docs) | — | — | — | **97.2% F1** *(**97.0% Rec, 2.7% FPR, 82.3% Span, 76.1% Exact**, `90.9 ms`)* |
| **`X6: egemma Context Secrets` Test Split** (`n=219`) | — | — | 39.6% F1 *(4.0% FPR)* | **98.9% F1** *(**97.9% Rec, 0.0% FPR, 94.9% Span, 94.2% Exact**, `9.6 ms`)* |
| **`X7: egemma Hard Lookalikes` Holdout** (`n=464`) | — | — | 85.7% F1 *(5.2% FPR)* | **100.0% F1** *(**100.0% Rec, 0.0% FPR, 97.7% Span, 94.8% Exact**, `16.6 ms`)* |
| **`X13: Tamarillo Phi-4 OOD` Agent Secrets** (`n=312`, Apache-2.0) | — | 79.7% F1 *(0.0% FPR)* | 72.0% F1 *(30.1% FPR)* | **100.0% F1** *(**100.0% Rec, 0.0% FPR, 98.8% Span, 96.6% Exact**, `40.4 ms`)* |

### Notes on Methodology & Outliers

* **\*`x9-chat-ids`, `x10-pairs`, `x11-agent-runtime`, `x12-agent-sessions` & `x13-tamarillo-ood`:** `v1.6.0` (`Model v12`, bit-exact weights with `v11`) sweeps all five contrastive and agent-session suites at a perfect **100.0% F1 / 100.0% Recall / 0.0% FPR**: **`X9`** (`100.0%` Exact Span F1, `0` splits, up from `97.6%` F1 / `4.0%` FPR in `v10`), **`X10`** (`200/200` strict pairs, `99.0%` Exact), **`X11`** (`220/220` strict pairs, `98.2%` Exact, up from `98.9%` F1 / `2.3%` FPR), the 520-row **`X12`** coding-agent breadth suite (`260/260` strict pairs across 8 real coding-agent surfaces: messy human prompts, crash logs/HTTP, dev configs, modern SaaS/AI keys, crypto private material, encoded/obfuscated, MCP/DB/browser, and bare zero-context IDs/prose, up from `93.5%` F1 / `10.8%` FPR in `v10`), and the untouched blind **`X13`** `Tamarillo/agent-pii-secrets-2026` Phi-4 OOD suite (`312` rows, `96.6%` Exact, up from `98.5%` F1 / `3.2%` FPR in `v10`).
* **†`public` (`5.8%` raw FPR):** `eval/public_real_eval.jsonl` is kept strictly locked and unaltered. The 6 newly flagged "negative" rows (`pub_neg_0235`, `pub_neg_0237`, `pub_neg_0243`, `pub_neg_0248`, `pub_neg_0251`, `pub_neg_0272`) come from mislabeled upstream `Podric/prowl-secrets-corpus` records that contain literal hardcoded credentials (`api_key`, `password`, `secret`). Once Round 17 purged `1,404` poisoned `prowl` rows from training, `mmBERT-base` began flagging those real credentials.
* **Why Betterleaks `--confidence medium` wasn't enough:** Raising Betterleaks v2 to `--confidence medium` reduces its `edges` FPR (`17.1% → 2.4%`), but disables generic credential rules and collapses its recall on real GitHub code (`creddata`) from `53.2%` to **3.6%**.

---

## 2. Retain/Drop Ablation History (`Round 9 → v1.6.0`)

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
| `+ Round 18 Tool-Context LwF-QAT Soup` (`v1.3.0` / `v9`) | 308.3 MB | 95.93% (1.56%†) | 81.54% / 69.27% | 89.16% / 86.07% | 73.30% | 100.0% | 13.07 ms | Superseded |
| `+ Round 19 Agent-Hardened LwF-QAT + 0.75 Rubric Gate` (`v1.4.0` / `v10`) | 308.3 MB | 95.82% (1.56%†) | 81.74% / 69.27% | 89.22% / 86.04% | 73.50% | 100.0% | 11.37 ms | Superseded |
| `+ Round 20 Public + Agent-Session LwF-QAT Soup` (`v1.5.0` / `v11`) | 308.3 MB | 95.76% (1.46%†) | 82.09% / 69.62% | 89.41% / 86.21% | 74.14% | 100.0% | 11.37 ms | Superseded |
| **`+ Tier-1 Bit-Exact Graph Cleanup + Wave Fail-Fast` (`v1.6.0` / `v12`)** | **308.1 MB** | **95.76% (1.46%†)** | **82.09%** / **69.62%** | **89.41%** / **86.21%** | **74.14%** | **100.0%** | **11.05 ms** | **PROMOTED** |

### Parity & Regression Guarantees

* **Zero false positives on Lacuna's own production source files:** `0/9` FPs across FP32, ARM64 NEON, and x86_64 AVX2 per-tensor runtimes, enforced automatically by `make test` and `make gate`.
* **Cross-CPU INT8 parity:** Keeping head `Gemm` nodes and extreme activation-outlier `mlp/Wo` layers (`layers.{12,18,20,21}`) in exact FP32 maintains tight per-tensor x86_64 AVX2 parity (`max_rubric_diff_pertensor_vs_torch = 0.105`), locked permanently by `test_int8_pertensor_cross_cpu_parity`.
* **Tier-1 speedups in `v1.6.0` (`Model v12`) with zero accuracy drift (`+0 fixed / -0 regressed` vs `v11`):** Replacing `CharCNNFusion`'s `(B*L)` `Conv1d` + transposes with direct `Conv2d` (`~6×` faster `CharCNN`) and fusing all **66** paired GeGLU + RoPE half-`Slice` ops into standard opset-17 `Split(axis=-1)` (pruning `1,012` dead ONNX nodes, `[0.0, 0.0, 0.0]` INT8 diff on ARM64 & x86_64 AVX2) cuts `Core-4` p50 (`11.37 → 11.05 ms`) and `X13` p50 (`44.4 → 40.4 ms`), while progressive-wave fail-fast `BLOCK` scheduling (`[0..2) → [2..8) → [8..n)` + wave-boundary seam scan) cuts 50 KB early-secret `BLOCK` latency **4.36×** in Python (`371.4 → 85.2 ms`) and **5.11×** in Rust `--serve` (`398.6 → 78.0 ms`).
* **Net gain in `v1.5.0` (`Model v11`) over `v10`:** **`+102 fixed / -25 regressed`** (`net +77`), lifting **Agent-Core (13 suites)** Macro F1 to **98.98%** (`+1.00%`) while slashing Avg FPR by **72%** (`2.32% → 0.65%`), cutting 0-span rubric-only FPs across all 21 suites by **67%** (`12 → 4`), reaching **100.0% F1 / 0.0% FPR** across `X9`, `X10`, `X11`, `X12`, and blind `X13`, cutting `CredData` FPR to **0.0%** (`99.2%` F1), lifting blind `X2` Arthur-AI to **94.4% F1 / 5.8% FPR** (`17` FPs vs `25` in `v10`), and lifting blind `X5` CredDetX to **97.2% F1 / 2.7% FPR / 76.1% Exact** (`8` FPs vs `14` in `v10`).

---

## 3. How to Run & Reproduce

All 23 suites and the automated retain/drop gate are wired into [eval/run_benchmarks.py](eval/run_benchmarks.py) and [eval/regression_gate.py](eval/regression_gate.py):

```bash
# Fast core + syntax + X9/X10/X11/X12 agent-session shootout (~35s on CPU)
make benchmark-fast

# AI-agent suite or standalone X11/X12/X13/X14/X15
make benchmark-agent
make benchmark-x11       # X11 8-surface AI agent runtime (440 rows / 220 pairs)
make benchmark-x12       # X12 8-surface coding-agent breadth (520 rows / 260 pairs)
make benchmark-x13       # X13 blind Tamarillo Phi-4 OOD (312 rows)
make benchmark-x14       # X14 wild clean negative stress (1,000 zero-secret turns, 11 langs)
make benchmark-x15       # X15 long-context haystack (100 matched 2-18 KB pairs, seams + 10 langs)

# Individual targeted suites
make benchmark-x9        # X9 chat, entity IDs, UUID/SHA, IBAN & single-span (~3s)
make benchmark-x10       # X10 10-class 1-to-1 contrastive pairs (~4s)
make benchmark-syntax    # X8 real-parser syntax preservation + hard negatives
make benchmark-blind     # All 8 blind third-party external suites (X1-X7, X13)

# Full 23-suite benchmark + JSON output
make benchmark

# Automated Retain/Drop Regression Gate (vs eval/v12_baseline_audit.json)
make gate                # Diff existing eval/latest_benchmark.json
make gate-run            # Run all 23 suites fresh and gate

# Verify SHA-256 suite_manifest.json integrity, 0 train overlap & corpus balance
make check-leakage

# Run all 178 Python tests, 8 native Rust unit tests, and 43 Bun plugin tests (Claude Code + OpenCode)
make test
make test-rust
make test-plugins
```

If `gitleaks` (`brew install gitleaks`) or `betterleaks` (`brew install betterleaks`) are not installed, the runner skips them automatically.

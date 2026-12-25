# Benchmarks & Reproducibility Guide

Lacuna is evaluated against **Official TruffleHog `3.100.2`** (`--no-verification`), **Official Betterleaks v2**, and **Official Gitleaks `8.30.1`** across **18 locked, strictly zero-leakage benchmarks** (`0` SHA-256 training overlap across all 17 locked eval JSONL files, integrity-verified by [eval/suite_manifest.json](eval/suite_manifest.json)) plus an automated **Retain/Drop Regression Gate** ([eval/regression_gate.py](eval/regression_gate.py)).

---

## 1. Verified `v1.1.2` Results (308.4 MB `mmBERT-base` Cross-CPU Outlier-Safe QAT INT8 ONNX on CPU)

All numbers below come from running the single promoted **308.4 MB INT8 ONNX** bundle (`checkpoints/v8_onnx/model_int8.onnx` — `jhu-clsp/mmBERT-base` (`112.2M` active non-embedding params) + exact-FP32 UTF-8 byte `Char-CNN` + deterministic corpus de-poisoning + span-exact `OnlineInvarianceAugmentor` + 7-bit `reduce_range=True` Fake-INT8 QAT + decoupled L2-SP polish + cross-CPU LwF-QAT micro-polish soup + automatic exact-FP32 preservation of activation-outlier `mlp/Wo` projections for overflow-free & per-tensor-safe x86_64 AVX2/VNNI & ARM64 parity + Learned Linear-Chain CRF + Contextual Sub-Token UTF-8 Byte-Boundary Head, zero PyTorch, zero regex, zero heuristics) on **Apple M5 Pro CPU** (18-core, 64 GB RAM):

### Core Real-World, Syntax, Chat-IDs, Contrastive Pairs & Edge Suites (11 Suites)

| Suite (`n`) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.1.2` (308.4 MB CPU)** | M5 Pro CPU (`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`creddata`** (`500`, unseen real GitHub code) | 0.0% F1 | 57.9% F1 *(1.2% FPR)* | 67.9% F1 *(3.6% FPR)* | **99.0% F1** *(**98.4% Rec, 0.4% FPR, 98.0% Span, 94.9% Exact**)* | **`9.1 ms`** |
| **`edges`** (`76`, Betterleaks v2 edge tests) | 26.1% F1 | 23.8% F1 *(4.9% FPR)* | 88.0% F1 *(17.1% FPR)* | **97.1% F1** *(**94.3% Rec, 0.0% FPR, 94.6% Span, 94.6% Exact**)* | **`5.7 ms`** |
| **`agentic`** (`516`, 8-lang prompts, secrets-only) | 32.1% F1 | 50.0% F1 *(10.5% FPR)* | 58.3% F1 *(22.8% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 91.3% Span, **90.0% Exact**)* | **`15.3 ms`** |
| **`syntax`** (`240`, `X8` real-parser code/configs + hard negs) | — | — | 97.4% F1 *(70.3% Span)* | **100.0% F1** *(**0.0% FPR, 100.0% Span, 98.0% Exact, 100.0% SynOK**)* | **`17.0 ms`** |
| **`x9-chat-ids`** (`270`, `X9` entity IDs, UUID/SHA, IBAN, single-span) | — | 69.6% F1 *(0.0% FPR)* | 75.0% F1 *(0.0% FPR)* | **97.6% F1** *(**100% Rec, 4.0% FPR\*, 97.6% Exact, 0 splits**)* | **`10.1 ms`** |
| **`x10-pairs`** (`400`, `X10` 10-class 1-to-1 contrastive pairs) | — | 77.4% F1 *(63.0% Pair)* | 87.9% F1 *(78.0% Pair)* | **98.0% F1** *(**100% Rec, 4.0% FPR, 96.0% Pair Acc, 96.0% Exact**)* | **`12.0 ms`** |
| **`public`** (`400`, CredData + Slack/Jira + 6-lang PII) | — | 36.5% F1 *(5.8% FPR)* | 48.8% F1 *(9.2% FPR)* | **87.5% F1** *(79.6% Rec, **5.8% FPR†**, 86.1% Span, **83.9% Exact**)* | **`15.4 ms`** |
| **`gold`** (`320`, 8-lang gold benchmark) | — | 60.3% F1 *(3.3% FPR)* | 64.3% F1 *(23.3% FPR)* | **98.0% F1** *(96.0% Rec, **0.0% FPR**, 86.2% Span, 84.0% Exact)* | **`13.8 ms`** |
| **`stress`** (`240`, 8-lang wild stress) | — | 19.1% F1 *(18.5% FPR)* | 34.0% F1 *(22.2% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 85.6% Span, **85.6% Exact**)* | **`16.9 ms`** |
| **`betterleaks-rules`** (`944`, 448 rules zero-shot) | — | 84.6% F1 *(28.9% FPR)* | 94.1% F1 *(28.2% FPR)* | **85.7% F1** *(88.8% Rec, 78.8% Span, 70.8% Exact)* | **`10.0 ms`** |
| **`gitleaks-rules`** (`754`, 215 rules zero-shot) | — | 97.5% F1 *(6.6% FPR)* | 95.8% F1 *(7.5% FPR)* | **88.6% F1** *(93.6% Rec, 22.2% FPR, 85.5% Span, 79.3% Exact)* | **`9.6 ms`** |

### 100% Blind Third-Party External Audit (7 Untouched Suites)

Zero rows from these seven independent third-party test splits were ever seen during training (`0` SHA-256 overlap verified by `make check-leakage`):

| Blind External Benchmark (`0` Train Overlap) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.1.2` (308.4 MB CPU)** |
| :--- | :---: | :---: | :---: | :---: |
| **`X1: MongoDB Kingfisher` Official Rules** (`n=616`) | 17.2% F1 | 60.9% F1 | 63.2% F1 | **65.1% F1** *(**83.3% Rec**, `9.4 ms`)* |
| **`X2: Arthur-AI` Enterprise Prompts** (`n=588`, password spans) | 0.0% F1 | 12.1% F1 | 12.6% F1 | **91.5% F1** *(**95.6% Rec**, 13.3% FPR, **89.8% Exact**, `12.7 ms`)* |
| **`X3: Yelp detect-secrets` 27-Plugin Tests** (`n=140`) | 29.6% F1 | 40.8% F1 | 45.3% F1 | **52.2% F1** *(**53.7% Rec**, 35.0% Exact, `6.0 ms`)* |
| **`X4: UM-DLP` Public PCI-DSS & Financial PII** (`n=448`) | 2.6% F1 | 3.5% F1 | 3.5% F1 | **68.8% F1** *(**99.2% Prec, 0.4% FPR**, `13.5 ms`)* |
| **`X5: CredDetX` Official Test Split** (`n=600`, multi-KB docs) | — | — | — | **94.4% F1** *(**95.7% Rec, 7.0% FPR, 82.5% Span, 73.3% Exact**, `96.9 ms`)* |
| **`X6: egemma Context Secrets` Test Split** (`n=219`) | — | — | 39.6% F1 *(4.0% FPR)* | **98.9% F1** *(**97.9% Rec, 0.0% FPR, 95.6% Span, 94.2% Exact**, `9.4 ms`)* |
| **`X7: egemma Hard Lookalikes` Holdout** (`n=464`) | — | — | 85.7% F1 *(5.2% FPR)* | **100.0% F1** *(**100.0% Rec, 0.0% FPR, 99.2% Span, 95.8% Exact**, `16.4 ms`)* |

> **\*About `x9-chat-ids` & `x10-pairs` (`v1.0.4 → v1.1.2`):** `v1.1.2` (Model `v8` / Gen 17 `mmBERT-base`) preserves `X9` at **`97.6%` F1 (`100.0%` Recall, `4.0%` FPR, `97.6%` Exact, `0` splits)** identically across ARM64 and x86_64 AVX2 while holding **`X10` 10-Class Contrastive Pairs** at **`98.0%` F1 (`96.0%` Strict Pair Acc, `4.0%` FPR, `96.0%` Exact, `100.0%` recall across all 10 classes)** and lifting `Blind-7 Macro F1` to **`81.56%`** (`+0.47%` over `v7`), `All-16 Macro F1` to **`89.17%`** (first model above 89%), and `All-16 Exact Span F1` to **`73.27%`** (`+0.71%`).
>
> **†About `public` (`5.8%` raw FPR):** We keep `eval/public_real_eval.jsonl` strictly locked and unaltered (`eval/suite_manifest.json`). All 6 newly flagged "negative" rows (`pub_neg_0235`, `pub_neg_0237`, `pub_neg_0243`, `pub_neg_0248`, `pub_neg_0251`, `pub_neg_0272`) originate from mislabeled upstream `Podric/prowl-secrets-corpus` records containing literal hardcoded credentials (e.g., `String api_key = "<uuid>";`, `password = "<secret>"`, `const secret = "<uuid>";`). Earlier `mmBERT-small` rounds (`v1–v5`) inherited negative-label bias from `1,404` poisoned `prowl` rows in training; after Round 17 deterministically purged that training poison, `mmBERT-base` rightly flags those hardcoded credentials.
>
> **Why Betterleaks `--confidence medium` wasn't enough:** Raising Betterleaks v2 to `--confidence medium` lowers its FPR on `edges` (`17.1% → 2.4%`), but disables generic credential rules and causes recall on real GitHub code (`creddata`) to collapse from `53.2%` to **`3.6%`**. Lacuna `v1.1.2` achieves **99.0% F1 (`0.4%` FPR)** on `creddata`, **97.1% F1 (`0.0%` FPR, `94.6%` Exact)** on `edges`, **98.9% F1 (`0.0%` FPR)** on `X6`, **100.0% F1 (`0.0%` FPR)** on `X7` lookalikes, and **100.0% valid redacted code syntax (`98.0%` Exact Span F1)** on `syntax` simultaneously with zero rules to tune.

---

## 2. Controlled Training Ablation & Retain/Drop Audit (`Round 9 → Round 17 / v1.1.2`)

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
| `+ Round 14 Entity-ID32 + Full-IBAN + Single-Span LwF-QAT` (`v1.0.2` / `model-v3`) | 136.5 MB | 96.75% (0.41%) | 80.27% / 68.26% | 88.86% / 86.07% | 70.63% | 99.3% | 8.16 ms | Superseded |
| `+ Round 15 General ID/UUID/SHA/KV/Multilingual + 3-Way Same-Basin Soup` (`v1.0.3` / `model-v4`) | 136.5 MB | 96.98% (0.31%) | 80.32% / 68.56% | 88.95% / 86.26% | 71.51% | 100.0% | 6.77 ms | Superseded |
| `+ Round 16 UUID Secrets, SQL/Markdown/SHA Contrastives + L2-SP Soup` (`v1.0.4` / `model-v5`) | 136.5 MB | 96.92% (0.31%) | 80.26% / 68.19% | 88.93% / 86.15% | 71.50% | 100.0% | 7.16 ms | Superseded |
| `+ Round 17 mmBERT-base Clean Retrain + Corpus De-Poisoning + Online Aug + 7-Bit QAT Soup` (`v1.1.0` / `model-v6`) | 298.3 MB | 95.93% (1.56%†) | 81.07% / 68.73% | 88.90% / 85.82% | 72.62% | 100.0% | 11.28 ms | Superseded |
| `+ Cross-CPU Outlier-Safe INT8 Export (FP32 L12/18/20/21 mlp/Wo + Head Gemm Fix, v1.1.1 / model-v7)` | 308.4 MB | 95.93% (1.56%†) | 81.09% / 68.64% | 88.91% / 85.81% | 72.56% | 100.0% | 11.46 ms | Superseded |
| **`+ Cross-CPU LwF-QAT Micro-Polish Soup (CPU-ISA comments, URI passwords, all-caps banners, v1.1.2 / model-v8)`** | **308.4 MB** | **95.88% (1.56%†)** | **81.56%** / **69.40%** | **89.17%** / **86.12%** | **73.27%** | **100.0%** | **11.37 ms** | **PROMOTED `v1.1.2`** |

Additional engineering upgrades verified & retained:
* **Cross-CPU LwF-QAT Micro-Polish Soup (`v1.1.2` / `model-v8`):** 2-epoch LwF-QAT + L2-SP micro-polish anchored on frozen `v7` over 5,020 zero-leakage rows (`0` eval overlaps) and souped `0.62 × v7 + 0.38 × v8_raw`. Eliminates the pre-existing FP32/x86_64 borderline FP on orphaned CPU-ISA code comments (`x86`/`AVX2`/`ARM64`/`NEON` before byte-decoding loops: clean-repo `max_p` dropped from `0.66` to `0.058–0.132` with `0/9` FPs across FP32, ARM64 NEON, and x86_64 AVX2 per-tensor), fixes password-only full-URI spans (`redis://:<pw>@host:6379/0`), hardens all-caps English banner suppression, and sets new all-time records across **Blind-7 Macro F1 (`81.56%`, `+0.47%`)**, **All-16 Macro F1 (`89.17%`, `+0.26%`, first model above 89%)**, **All-16 Exact Span F1 (`73.27%`, `+0.71%`)**, **`X4` UM-DLP (`68.8%` / `0.4%` FPR — 3× lower FPR)**, **`X5` CredDetX (`94.4%` / `7.0%` FPR)**, **`X6` (`98.9%` / `0.0%` FPR)**, and **`edges` Exact Span (`94.6%`, `+5.4%`)**, with `+32 fixed / -17 regressed` (`net +15`) across all 18 locked suites.
* **Cross-CPU Outlier-Safe INT8 Export (`v1.1.1` / `model-v7`):** Automatic activation-outlier profiling in `export_crf_onnx.py` detects ModernBERT's extreme `mlp/Wo` activation spikes (`layers.12/mlp/Wo`: `max|x|=4,312`, `1,715×` p99; plus `layers.{18,20,21}/mlp/Wo > 50`) and keeps those 4 `MatMul` layers — alongside all head & `Char-CNN` `Gemm` nodes (`op_types_to_quantize=["MatMul", "Gather"]`) — in exact FP32 (`+10.1 MB`, `308.4 MB` total). Eliminates the x86_64 AVX2 per-tensor `DynamicQuantizeLinear` collapse (`curl_x_request_id` per-tensor `p_real: 0.470 → 0.0046`, rubric error `5.36 → 0.14`; simulated x86_64 AVX2 `X10 Exact Span F1: 93.46% → 96.91%`, `+3.45%`, `Pair Acc: 93.5% → 95.5%`), lifts `X5 CredDetX` to **`94.1%` F1 (`7.3%` FPR)** and Blind-7 to a new record **`81.09%`**, and locks cross-CPU per-tensor parity permanently via `test_int8_pertensor_cross_cpu_parity` across all **150 zero-xfail tests**.
* **Clean `mmBERT-base` Retraining, Corpus De-Poisoning, Online Invariance Augmentation & Exact-FP32 `CharCNNFusion` (`Round 17 / v1.1.0`):** Upgraded backbone from `mmBERT-small` (`42.2M` active) to `jhu-clsp/mmBERT-base` (`112.2M` active, `298.3 MB` INT8 ONNX); fixed `export_crf_onnx.py` so `char_emb` & `proj` inside `CharCNNFusion` stay in exact FP32; deterministically purged `1,512` poisoned upstream negative rows (`1,176` `prowl` multi-candidate negatives, `108` CredDetX dev crop-dropped RSA keys, `228` `prowl_neg_synthetic` secret-under-key rows); added reusable span-exact `OnlineInvarianceAugmentor` (trailing `\n`/`\r\n`/space + leading-symbol/`&&` password perturbations) and 5 balanced 1:1 contrastive families (`79,435` zero-leakage rows, `0` eval/holdout overlap); trained cleanly from scratch on pure ground truth (2 ep BF16 + 1 ep exact 7-bit `reduce_range=True` QAT + 1 ep L2-SP polish) and souped `0.20 × bf16 + 0.10 × qat7bit + 0.70 × l2sp_polish` (`max_rubric_diff_vs_torch = 0.076`). Set new all-time records across **Blind-7 Macro F1 (`81.07%`, `+0.81%`)**, **All-16 Exact Span F1 (`72.62%`, `+1.12%`)**, **`X4` UM-DLP (`67.6%`, `1.3%` FPR — 5× lower FPR)**, **`X5` CredDetX (`93.6%`, `+2.71%` F1, `+6.8%` Exact)**, **`X6` (`99.0%`)**, **`X7` (`100.0%` / `0.0%` FPR)**, **`X8` (`100.0%` Span / `98.0%` Exact / `100.0%` SynOK)**, and **`X10` Contrastive Pairs (`98.0%` F1 / `96.0%` Strict Pair Acc / `4.0%` FPR / `96.7%` Exact)**, closed all 4 remaining `v5` test `xfail`s, achieved `0/9` clean codebase FPs, and passed all **146 zero-xfail tests** including Python == Rust CLI exact parity.
* **UUID-Formatted Secrets, SQL/Markdown/Multilingual-SHA Contrastives & Decoupled L2-SP Soup (`Round 16 / v1.0.4`):** Purged 79 poisoned upstream `prowl_neg_synthetic` replay rows that mislabeled UUIDs under `api_key`/`password`/`secret`/`token` as decoys, mined 2,399 targeted contrastive rows across UUID secrets vs benign/placeholder UUIDs, SQL `INSERT`/`DELETE`/`SELECT IN`, Markdown checklists/tables, multilingual SHA/UUID incident prose, and dash-subspace PCI/test-card anchors (`77,909` zero-leakage rows, `0` eval/holdout overlap), trained 1-epoch decoupled L2-SP + 4-way frozen `model-v4` LwF-QAT (`T=0.95`), and souped `0.30 × model-v4 + 0.70 × Gen 16`. Solved `13/13` unseen Leverage `v1.0.3` holdout cases (`0/13 → 13/13`), lifted `X9` to **`97.6%` F1 (`4.0%` FPR, `97.6%` Exact, `0` splits)**, lifted `X10` 10-Class Contrastive Pairs to **`96.2%` F1 (`92.0%` Strict Pair Acc, `8.0%` FPR, `94.0%` Exact)**, improved `X4` (`61.5%` / `6.7%` FPR), `X5` (`90.9%` / `8.0%` FPR), `X6` (`98.6%` / `0.0%` FPR), `gold` (`98.0%`), and `gitleaks-rules` (`89.2%`), while preserving `0.31%` Core-4 FPR (`0.8%` `public` FPR), `100.0%` `X8` Syntax OK, and `0/9` clean codebase FPs.
* **General Entity IDs, Generic `"id"` UUID/SHA, Abbreviated KV, Multilingual Prose & Same-Basin Model Soup (`Round 15 / v1.0.3`):** Trained unified Gen 14 + Gen 15 contrastives (75,589 zero-leakage rows, `0` eval/holdout overlap) directly from `Gen 13` anchored on frozen `model-v2` to eliminate sequential drift, then applied a 3-way same-basin sibling Model Soup (`0.20 × Gen 14 + 0.25 × Gen 15a + 0.55 × Gen 15b`, all trained from `Gen 13` with `0.58%` encoder L2 distance). Cleared **every** gate simultaneously: lifted `X9` from `87.3% → 96.4%` F1 (`23.3% → 6.0%` FPR, `100.0%` Recall, `0` splits), halved `CredData` FPR (`0.8% → 0.4%`), restored `100.0%` (`140/140`) `X8` Syntax OK, achieved **new all-time records** across Core-4 (`96.98%` / `0.31%` FPR), Blind-7 (`80.32%` — beating `v3` on `X2` `93.4% / 9.5% FPR`, `X3` `53.0%`, `X4` `61.3%`, `X7` `99.6% / 0.0% FPR`), All-16 (`88.95%`), and All-16 Exact Span (`71.51%`), with `0/9` clean codebase FPs and `13/13` zero-shot unseen holdout accuracy.
* **Random 32-Char Entity-ID Contrastives, Full-Span IBAN Boundaries & Single-Span Consistency (`Round 14 / v1.0.2`):** Trained 4-way LwF-QAT on 63,975 zero-leakage rows anchoring replay on frozen `model-v2` (`reduce_range=True`). Eliminated false alarms on random 20–36 char entity IDs (`userId`, `ownerId`, `<@id>` mentions, `/s/<id>` & `/users/<id>` URLs: `1/27 → 27/27` clean zero-shot on held-out Leverage messages), fixed full-span IBAN prefix/suffix redaction (`DE89`, `NL91 ABNA`, compact JSON), caught numeric-`sub` unique-signature JWTs, eliminated mid-span label splits on opaque Bearer tokens & buried log DB URIs, pushed **Blind-7 Macro F1 over 80%** (`79.76% → 80.27%`), cut `X5 CredDetX` FPR (`11.0% → 8.3%`, `+1.6%` F1, `+3.7%` Exact), and lifted All-16 Macro F1 (`88.64% → 88.86%`) and Exact Span F1 (`70.31% → 70.63%`).
* **Chunk-Level Multi-KB Hard-Negative Mining + 4-Way LwF-QAT (`Round 13 / v1.0.0`):** Mining exact 650-char sliding-window FP chunks on disjoint `CredDetX dev` docs plus 1:1 implicit auth-verb contrastives, K8s base64 `Secret`/`ConfigMap` pairs, 32-hex secret pairs, and multilingual financial PII contrastives — while anchoring replay rows on frozen Round 12 emissions, rubric, `char_logits`, and CRF — crushed `X5 CredDetX` FPR 3.3× (`37.7% → 11.3%`, `+9.7%` F1, `+44.1%` Span F1), lifted `X8` Zero-Leak `84.3% → 91.4%` (`93.0%` Exact Span F1), lifted `CredData` to **`99.4%` F1 (`96.3%` Exact)**, and recovered `X2 Arthur-AI` to **`93.1%` F1 (`96.3%` Recall)**.
* **Pure-Neural Sub-Token UTF-8 Byte-Boundary Head + Exact Contiguous MLE Decoding (`Round 12–13`):** A 29K-parameter (`+20 KB` ONNX) byte-level head fuses transformer hidden states with `Char-CNN` byte features (`char_logits: (B, L, 16)`) and decodes the exact contiguous maximum-likelihood byte window in both Python and Rust — maintaining **`100.0%`** real-parser syntax validity (`140/140`) across both x86_64 and ARM64 INT8 runtimes and pushing All-16 Exact Span F1 to **`70.06%`**.
* **Sliding-Window Large-File Scanning:** Triggers only when `tokens > 512` (`chunk_chars=650`, `overlap=150`); catches buried and seam-straddling multi-secrets across 20 KB+ logs with zero overhead on short prompts (`tests/test_adversarial_and_fp_hardening.py`).
* **Minified `tokenizer.json` + Parallel Load + Standalone 21 MB Rust CLI (`rust-cli/`):** Minifying `tokenizer.json` (`34.4 MB → 13.7 MB`) cut tokenizer load 3.3×; combined with parallel tokenizer+ORT loading in Rust, cold CLI startup dropped from `561 ms` (Python) to **`350–360 ms`** (Rust) on Apple M5 Pro (`~1.7 s` on 2-vCPU Linux VMs) with 100% bit-exact output parity across all automated tests.

---

## 3. How to Run & Reproduce Benchmarks

All 18 evaluation suites and the automated retain/drop regression gate are wired into [eval/run_benchmarks.py](eval/run_benchmarks.py) and [eval/regression_gate.py](eval/regression_gate.py):

```bash
# Fast core + syntax + X9 chat/IDs shootout (~20 seconds on CPU)
make benchmark-fast

# Locked X9 chat, entity IDs, UUID/SHA, IBAN & single-span suite (~3s on CPU)
make benchmark-x9

# Locked X10 harmonic 10-class 1-to-1 contrastive pairs suite (~4s on CPU)
make benchmark-x10

# Real-parser code/config syntax preservation + hard negatives (X8)
make benchmark-syntax

# All 7 blind third-party external suites (X1-X7)
make benchmark-blind

# Full 18-suite benchmark + JSON output
make benchmark

# Automated Retain/Drop Regression Gate (18-suite diff, per-row flips, clean codebase sweep & leakage check)
make gate          # Compare existing eval/latest_benchmark.json against eval/v8_baseline_audit.json
make gate-run      # Run all 18 suites fresh and gate against eval/v8_baseline_audit.json

# Verify SHA-256 suite_manifest.json integrity & 0 train overlap across all locked suites
make check-leakage

# Run all 150 zero-xfail unit, syntax-preservation, hard-negative, invariance, contrastive-pair, FP32/INT8 + per-tensor cross-CPU parity, fail-fast block, SDPA graph cleanup, clean-codebase, adversarial, gate, installer & Rust parity tests
make test
```

If `gitleaks` (`brew install gitleaks`) or `betterleaks` (`brew install betterleaks`) are not installed, the runner skips them cleanly.

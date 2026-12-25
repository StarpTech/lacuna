# Architecture & Iterative Adversarial Training

## Why a Small Neural Model Beats Static Regex Scanners

Traditional scanners (`Gitleaks`, `Betterleaks`, `TruffleHog`) inspect text with hundreds of independent regexes and Shannon entropy thresholds. They lack semantic understanding of surrounding prose, code structure, negation, financial PII context, or non-English developer messages.

Lacuna replaces static rules entirely with **one compact pure-neural model** (`jhu-clsp/mmBERT-base`, `112.2M` active non-embedding parameters + `~0.14M` byte `Char-CNN` & byte-boundary heads) trained end-to-end across **10 secret/PII classes** and **8+ languages** (`EN, DE, FR, ES, PT, JA, ZH, KO`).

---

## Model Design (`v1.1.2` Single-Tier `mmBERT-base` QAT INT8 ONNX + Char-CNN + Learned CRF + Byte-Boundary Head)

1. **Bidirectional Multilingual Encoder (`jhu-clsp/mmBERT-base`):**
   22-layer, 768-hidden, 12-head bidirectional encoder (`112.2M` active non-embedding params; `2.63×` the active capacity of `mmBERT-small`) reading full left-and-right context natively across 1,800+ languages in a single pass. Inputs exceeding 512 tokens automatically switch to overlapping newline-aligned sliding windows (`chunk_chars=650, overlap=150`) so arbitrarily large files and logs are scanned without truncation or overhead on short prompts.
2. **UTF-8 Byte `CharCNNFusion` Side-Branch (Exact FP32, `+0.2 MB` ONNX):**
   Extracts up to 16 UTF-8 bytes per subword token (`first 8 + last 8`) through parallel `k=3` and `k=5` 1D convolutions + global max-pool + learned residual gate fused directly into encoder hidden states. Gives sub-token visibility into character entropy, prefix signatures, casing transitions, Luhn-style digit groupings, and punctuation boundaries (`#`, `:`, `@`, `$`, `/`, `!`, `&`). Both `char_emb` and `proj` nodes are explicitly kept in exact FP32 during ONNX export.
3. **Three Learned Heads (Exact FP32):**
   * **Span Emission Head + Learned Linear-Chain CRF (`21 × 21` transition matrix):** Scores whole BIO tag sequences and runs exact **Viterbi decoding in pure NumPy or pure Rust (`<0.2 ms`)**, producing tight sequence-level boundaries with zero heuristic snapping.
   * **Contextual Sub-Token UTF-8 Byte-Boundary Head (`~54K` params, `Gen 12–17`):** Fuses each token's contextual transformer state with its per-byte `Char-CNN` features to output `char_logits: (B, L, 16)`. When BPE merges a secret's edge with adjacent code punctuation (such as `!",`, `";`, `"""`, or `</`), this head predicts the exact UTF-8 byte boundary inside the first and last token of every span — preserving **100.0%** valid syntax (`140/140`, `98.0%` Exact Span F1) across JSON, YAML, TOML, Python, XML, INI, JS, SQL, and HCL without a single regex or hardcoded character list.
   * **Attention + Max-Pooled Sequence Rubric Head:** Jointly predicts `HAS_REAL_SECRET`, `PLACEHOLDER_OR_BENIGN_DECOY`, `OBFUSCATED_SECRET`, and `CRITICAL_BLOCK_TRIGGER` to suppress false positives on placeholders, lockfile digests, password hashes (`bcrypt`/`argon2`/PBKDF2/LDAP), Stripe `4242` test cards, Git SHAs, resource UUIDs, boolean/shell expressions, Kubernetes `ConfigMap` payloads, and template URIs.
4. **7-Bit `reduce_range=True` Fake-INT8 QAT & Outlier-Safe Cross-CPU ONNX Export (`308.4 MB`):**
   Encoder `Linear` layers are fine-tuned with straight-through 7-bit (`[-64, 63]`) per-channel weight + dynamic activation fake quantization (`FakeInt8Linear(..., reduce_range=True)`) while keeping `char_cnn` (including `char_emb` & `proj`), `span_head`, `char_boundary_head`, `attn_pool`, `rubric_head`, and `crf` in exact FP32. Dynamic ONNX quantization uses `QuantType.QInt8`, `per_channel=True`, `reduce_range=True`, and `op_types_to_quantize=["MatMul", "Gather"]` (keeping all `Gemm` heads in FP32) plus automatic calibration-based FP32 preservation of extreme activation-outlier `mlp/Wo` `MatMul` layers (`max|x| > 50`, specifically `layers.{12,18,20,21}/mlp/Wo` where `layers.12` hits `4,312×`). This prevents both 16-bit `VPMADDUBSW` overflow and x86_64 AVX2 per-tensor `DynamicQuantizeLinear` collapse (`max_rubric_diff_vs_torch = 0.027`, `max_rubric_diff_pertensor_vs_torch = 0.264`), achieving tight ARM64 + x86_64 AVX2/VNNI parity. The exported `308.4 MB` INT8 ONNX model runs warm in **~6–15 ms p50 on Apple M5 Pro CPU** (`11.4 ms` Core-4 median) with zero PyTorch and bit-for-bit parity between Python and the standalone Rust CLI.

---

## How Iterative Adversarial Training & Clean `mmBERT-base` Retraining Built `v1.1.2`

Rather than hand-writing regex patches whenever a failure appeared, we ran **17 iterative training rounds** on an Apple M5 Pro (64 GB) — enforcing a **strict SHA-256 zero-overlap lock** against all 18 evaluation suites (`eval/suite_manifest.json`) at every step:

1. **Multi-Family Local MoE Red-Teaming (`Rounds 1–4`):** Offline Apple MLX sparring partners (`Qwen3-Coder-30B-A3B` + `Gemma-4-26B-A4B`) actively generated adversarial obfuscated secrets, multilingual prompts, and decoys targeting the current guard's failures.
2. **Live Failure Mining (`Rounds 5–10`):** Each round scored thousands of strictly disjoint unseen real code snippets, developer threads, financial PII rows, and contrastive edge cases, automatically harvesting and upweighting its own false negatives and false positives.
3. **Multi-Family Offline Teacher Ensemble (`Round 10`):** Two completely different model families were trained offline on the 33,060-row corpus and never loaded at runtime:
   * **Teacher #1 (`google/gemma-4-E2B-it` text backbone + LoRA `r=16`):** Deep 35-layer causal semantic judge (`val_loss=0.1658`) supplying soft rubric probability targets.
   * **Teacher #2 (`jhu-clsp/mmBERT-base + CRF`, 110M active params):** Same-tokenizer bidirectional teacher supplying **token-level BIO emission KL distillation** + `0.35`-weighted ensemble rubric logits (`0.65 × Gemma-4-E2B-it + 0.35 × mmBERT-base`).
4. **4-Way LwF-QAT + Chunk-Level Mining & Byte-Boundary Anchoring (`Rounds 11–16`):** Using the previous round's INT8 ONNX model as a frozen teacher anchor, Rounds 11–16 added the UTF-8 Byte-Boundary Head, CredDetX dev sliding-window hard negatives, general entity IDs/UUIDs/SHAs, full-span IBANs, and UUID-formatted secrets on `mmBERT-small`.
5. **Clean `mmBERT-base` Retraining + Corpus De-Poisoning + Online Invariance Augmentation (`Round 17 / v1.1.0 / Model v6`):** Audited the entire training pool and deterministically purged **1,512 upstream poisoned negative rows** (`1,176` `prowl` multi-candidate negatives from positive docs, `108` CredDetX dev crop-dropped RSA keys, and `228` `prowl_neg_synthetic` secret-under-key rows); introduced reusable `OnlineInvarianceAugmentor` (`src/training/augmentations.py`) applying span-exact trailing `\n`/`\r\n`/space and leading-symbol/`&&` password perturbations each epoch; added 5 balanced 1:1 contrastive families (closing symbol-leading secrets vs boolean/shell expressions, casual 8-lang chat secrets, clean `CLOUD_KEY`, all 3 remaining `X10` asymmetries, and password-reset notices); trained `jhu-clsp/mmBERT-base` cleanly on pure verified ground truth with strict hash-disjoint 95/5 splitting, exact 7-bit `reduce_range=True` QAT, 1-epoch L2-SP polish, and 3-way same-basin souping (`0.20 × bf16 + 0.10 × qat7bit + 0.70 × l2sp_polish`) — setting new all-time records on **Blind-7 (`81.07%`)**, **All-16 Exact Span (`72.62%`)**, **`X8` Exact (`98.0%`, `100.0%` Syntax OK)**, **`X10` Contrastive Pairs (`98.0%` F1 / `96.0%` Strict Pair Acc / `4.0%` FPR)**, **`X4` UM-DLP (`67.6%` / `1.3%` FPR)**, **`X5` CredDetX (`93.6%` / `74.0%` Exact)**, and **`X7` Lookalikes (`100.0%` / `0.0%` FPR)** with zero `xfail`s across 146 tests.

| Round | Key Milestone | Agentic / Gold FPR | Unseen `CredData` F1 | Betterleaks Edges F1 | Blind Macro F1 (`B4` / `B7`) | `X8` Syntax OK |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Round 0** | Initial synthetic seed | 70.8% | — | — | — | — |
| **Round 3** | Hard-negative mining + balanced loss | 3.3% | — | — | — | — |
| **Round 4** | Multi-family MoE sparring (`Qwen3-30B` + `Gemma-4-26B`) | 0.0% | — | — | — | — |
| **Round 6** | 100% Pure-Neural shift: Learned CRF + Teacher KD | 0.0% | 97.0% | — | — | — |
| **Round 7** | Live `CredData` failure mining + masked contrastives | 0.0% | 98.2% | 66.7% | — | — |
| **Round 8** | Betterleaks v2 contrastive curriculum (2-tier) | 0.0% | 99.4% | 90.9% | — | — |
| **Round 9** | Single-Tier Distilled → `136.4 MB` INT8 ONNX (`Qwen3-0.6B` KD) | 0.0%–0.4% | 98.6% | 95.7% | 59.45% / — | — |
| **Round 10** | `Gemma-4-E2B-it` + `mmBERT-base` KD + `Char-CNN` + QAT INT8 | 0.0% | 98.4% | 97.1% | 67.86% / — | — |
| **Round 11** | LwF-QAT anchored polish on ephemeral developer edge cases | 0.0% | 99.2% | 97.1% | 68.41% / 71.45% | 67.1% |
| **Round 12** | UTF-8 Byte-Boundary Head + Multi-Corpus LwF-QAT | 0.0% | 99.2% (`0.4%` FPR) | 100.0% (`0.0%` FPR) | 66.50% / 77.66% | 100.0% |
| **Round 13 (`v1.0.0` / `v1.0.1`)** | Chunk-Mined + Implicit-Auth + Cross-CPU `reduce_range=True` INT8 | 0.0% | 99.2% (`0.4%` FPR) | 100.0% (`0.0%` FPR) | 67.75% / 79.76% | 100.0% |
| **Round 14 (`v1.0.2`)** | Entity-ID32 + Full-IBAN + Single-Span 4-Way LwF-QAT | 0.0% | 99.2% (`0.8%` FPR) | 100.0% (`0.0%` FPR) | 68.26% / 80.27% | 99.3% |
| **Round 15 (`v1.0.3`)** | General ID/UUID/SHA/KV/Multilingual + 3-Way Same-Basin Soup | 0.0% | 99.2% (`0.4%` FPR) | 100.0% (`0.0%` FPR) | 68.56% / 80.32% | 100.0% |
| **Round 16 (`v1.0.4`)** | UUID Secrets, SQL/Markdown/SHA Contrastives + L2-SP Soup (`mmBERT-small`) | 0.0% | 99.2% (`0.4%` FPR) | 100.0% (`0.0%` FPR) | 68.19% / 80.26% | 100.0% |
| **Round 17 (`v1.1.1` / `v7`)** | `mmBERT-base` + De-Poisoning + Online Aug + 7-Bit QAT Soup + Outlier-Safe INT8 | 0.0% | 99.0% (`0.4%` FPR) | 97.1% (`0.0%` FPR) | 68.64% / 81.09% | 100.0% |
| **Round 17+ (`v1.1.2` / `v8`)** | **`+ Cross-CPU LwF-QAT Micro-Polish Soup (ISA comments, URI passwords, banners)`** | **0.0%** | **99.0% (`0.4%` FPR)** | **97.1% (`0.0%` FPR)** | **69.40%** / **81.56%** | **100.0%** |

---

## Repository Structure

```text
.
├── src/
│   ├── lacuna/            # Zero-PyTorch runtime, NumPy CRF, byte-boundary trimmer, CLI & ONNX exporter
│   │   ├── cli.py                # `lacuna` Unix-pipeable Python CLI
│   │   ├── fast_bpe.py           # Zero-regex mmap `LTOK` binary BPE tokenizer cache & LRU cache pruner
│   │   ├── onnx_crf_engine.py    # Zero-PyTorch ONNX + NumPy CRF + byte-boundary + parallel sliding-window engine
│   │   ├── export_crf_onnx.py    # PyTorch -> 308.4 MB outlier-safe INT8 ONNX (3-output, exact FP32 heads/Char-CNN/outlier Wo) + crf_params.{npz,json} exporter
│   │   ├── crf_model.py          # mmBERT-base + CharCNNFusion + ByteBoundaryHead + 7-bit FakeInt8Linear QAT + CRF
│   │   ├── gemma4_teacher.py     # Offline google/gemma-4-E2B-it LoRA teacher
│   │   ├── redactor.py           # Reversible redactor, RedactionVault & SHA-256 auditor
│   │   ├── taxonomy.py           # 10 span classes (21 BIO tags), 4 rubric flags & PolicyConfig
│   │   └── pure_neural_engine.py # Optional PyTorch GPU/MPS backend
│   └── training/                 # Clean mmBERT-base pipeline, OnlineInvarianceAugmentor & iterative training scripts
├── rust-cli/                     # Standalone 21 MB native Rust CLI (`lacuna`, mmap `.ort` + `LTOK` cache, exact Python parity)
├── eval/                         # 18 locked zero-leakage eval suites, suite_manifest.json, regression_gate.py & runners
├── tests/                        # 156 zero-xfail tests: unit, real-parser syntax preservation, 40+ hard negs, newline invariance, symbol contrastives, 10-class contrastive pairs, FP32/INT8 & per-tensor cross-CPU parity, fail-fast block, SDPA graph cleanup, clean-codebase sweep, 20 KB seams, gate, installer & Rust parity
├── website/                      # Static landing page (https://getlacuna.dev/)
├── checkpoints/v8_onnx/          # Exported v8 mmBERT-base outlier-safe QAT INT8 ONNX model bundle (308.4 MB, gitignored)
├── docs/                         # Detailed usage & architecture guides
├── Formula/lacuna.rb             # Homebrew Tap formula template
├── .pre-commit-hooks.yaml        # Git pre-commit hook manifest
├── Dockerfile                    # Slim zero-PyTorch CPU CLI container
├── Makefile                      # Install, Rust build, export, dist, test & benchmark shortcuts
├── AGENTS.md                     # Architectural invariants, LwF-QAT discipline & immutable release rules
└── BENCHMARKS.md                 # Full 18-suite methodology, X9/X10 regression gates & retain/drop ablation audit
```

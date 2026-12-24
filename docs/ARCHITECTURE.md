# Architecture & Iterative Adversarial Training

## Why a Small Neural Model Beats Static Regex Scanners

Traditional scanners (`Gitleaks`, `Betterleaks`, `TruffleHog`) inspect text with hundreds of independent regexes and Shannon entropy thresholds. They lack semantic understanding of surrounding prose, code structure, negation, financial PII context, or non-English developer messages.

Lacuna replaces static rules entirely with **one compact distilled neural model** (`42.2M` active non-embedding parameters + `~0.07M` byte `Char-CNN` & byte-boundary heads) trained end-to-end across **10 secret/PII classes** and **8+ languages** (`EN, DE, FR, ES, PT, JA, ZH, KO`).

---

## Model Design (`v1.0.4` Single-Tier QAT INT8 ONNX + Char-CNN + Learned CRF + Byte-Boundary Head)

1. **Bidirectional Multilingual Encoder (`jhu-clsp/mmBERT-small`):**
   Reads full left-and-right context natively across 1,800+ languages in a single pass. Inputs exceeding 512 tokens automatically switch to overlapping newline-aligned sliding windows (`chunk_chars=650, overlap=150`) so arbitrarily large files and logs are scanned without truncation or overhead on short prompts.
2. **UTF-8 Byte `CharCNNFusion` Side-Branch (`~0.04M` params, `+0.1 MB` ONNX):**
   Extracts up to 16 UTF-8 bytes per subword token (`first 8 + last 8`) through parallel `k=3` and `k=5` 1D convolutions + global max-pool + learned residual gate fused directly into encoder hidden states. Gives sub-token visibility into character entropy, prefix signatures, casing transitions, Luhn-style digit groupings, and punctuation boundaries (`#`, `:`, `@`, `$`, `/`).
3. **Three Learned Heads (Exact FP32):**
   * **Span Emission Head + Learned Linear-Chain CRF (`21 × 21` transition matrix):** Scores whole BIO tag sequences and runs exact **Viterbi decoding in pure NumPy or pure Rust (`<0.2 ms`)**, producing tight sequence-level boundaries with zero heuristic snapping.
   * **Contextual Sub-Token UTF-8 Byte-Boundary Head (`~29K` params, `+20 KB` ONNX, `Gen 12`):** Fuses each token's contextual transformer state with its per-byte `Char-CNN` features to output `char_logits: (B, L, 16)`. When BPE merges a secret's edge with adjacent code punctuation (such as `!",`, `";`, `"""`, or `</`), this head predicts the exact UTF-8 byte boundary inside the first and last token of every span — preserving **100.0%** valid syntax across JSON, YAML, TOML, Python, XML, INI, JS, SQL, and HCL without a single regex or hardcoded character list.
   * **Attention + Max-Pooled Sequence Rubric Head:** Jointly predicts `HAS_REAL_SECRET`, `PLACEHOLDER_OR_BENIGN_DECOY`, `OBFUSCATED_SECRET`, and `CRITICAL_BLOCK_TRIGGER` to suppress false positives on placeholders, lockfile digests, password hashes (`bcrypt`/`argon2`/PBKDF2/LDAP), Stripe `4242` test cards, Git SHAs, resource UUIDs, and template URIs.
4. **Per-Channel Fake-INT8 LwF-QAT & Cross-CPU ONNX Export (`136.5 MB`):**
   Encoder `Linear` layers are fine-tuned with straight-through per-channel INT8 weight + dynamic activation fake quantization (QAT) while keeping `char_cnn`, `span_head`, `char_boundary_head`, `attn_pool`, `rubric_head`, and `crf` in exact FP32. Dynamic ONNX quantization uses `QuantType.QInt8` with `per_channel=True` and `reduce_range=True` (7-bit weights `[-64, 63]`) so `U8S8` `MatMulInteger` stays mathematically overflow-free on non-VNNI x86_64 AVX2/AVX-512 CPUs (`VPMADDUBSW` 16-bit accumulator) as well as VNNI and ARM64 CPUs. The exported `136.5 MB` INT8 ONNX model runs warm in **4–11 ms p50 on Apple M5 Pro CPU** (`9–13 ms` on 2-vCPU Linux VMs) with zero PyTorch and bit-for-bit parity between Python and the standalone Rust CLI.

---

## How Iterative Adversarial Training & Distillation Built `v1.0.4`

Rather than hand-writing regex patches whenever a failure appeared, we ran **16 iterative training rounds** on an Apple M5 Pro (64 GB) combining adversarial red-teaming, live hard-example mining, multi-teacher knowledge distillation, Learning-without-Forgetting QAT (LwF-QAT) + decoupled L2-SP, and same-basin model souping — enforcing a **strict SHA-256 zero-overlap lock** against all 18 evaluation suites (`eval/suite_manifest.json`) at every step:

1. **Multi-Family Local MoE Red-Teaming (`Rounds 1–4`):** Offline Apple MLX sparring partners (`Qwen3-Coder-30B-A3B` + `Gemma-4-26B-A4B`) actively generated adversarial obfuscated secrets, multilingual prompts, and decoys targeting the current guard's failures.
2. **Live Failure Mining (`Rounds 5–10`):** Each round scored thousands of strictly disjoint unseen real code snippets, developer threads, financial PII rows, and contrastive edge cases, automatically harvesting and upweighting its own false negatives and false positives.
3. **Multi-Family Offline Teacher Ensemble (`Round 10`):** Two completely different model families were trained offline on the 33,060-row corpus and never loaded at runtime:
   * **Teacher #1 (`google/gemma-4-E2B-it` text backbone + LoRA `r=16`):** Deep 35-layer causal semantic judge (`val_loss=0.1658`) supplying soft rubric probability targets.
   * **Teacher #2 (`jhu-clsp/mmBERT-base + CRF`, 110M active params):** Same-tokenizer bidirectional teacher supplying **token-level BIO emission KL distillation** + `0.35`-weighted ensemble rubric logits (`0.65 × Gemma-4-E2B-it + 0.35 × mmBERT-base`).
4. **4-Way LwF-QAT + Chunk-Level Mining & Byte-Boundary Anchoring (`Rounds 11–13`):** Using the previous round's INT8 ONNX model as a frozen teacher anchor (token-level emission KL + 4-dim rubric KL + per-byte `char_logits` KL + gentle CRF anchoring), the `v1.0.0` model trained on a `54,008`-row zero-leakage corpus combining disjoint `CredDetX dev` sliding-window FP/FN chunks, `egemma-pii-secrets-synthetic`, `Nemotron-PII`, `Gretel` multilingual finance, 1:1 implicit auth-verb contrastives across 8 languages, K8s base64 `Secret`/`ConfigMap` pairs, and 32-hex secret contrastives — cutting `X5 CredDetX` FPR 3.3× (`37.7% → 11.3%`), holding Core-4 FPR at **`0.31%`**, and pushing All-16 Macro F1 to **`88.58%`** with **`100.0%`** valid redacted code syntax (`93.0%` Exact Span F1).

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
| **Round 16 (`v1.0.4`)** | **UUID Secrets, SQL/Markdown/SHA Contrastives + L2-SP Soup** | **0.0%** | **99.2% (`0.4%` FPR)** | **100.0% (`0.0%` FPR)** | **68.19%** / **80.26%** | **100.0%** |

---

## Repository Structure

```text
.
├── src/
│   ├── lacuna/            # Zero-PyTorch runtime, NumPy CRF, byte-boundary trimmer, CLI & ONNX exporter
│   │   ├── cli.py                # `lacuna` Unix-pipeable Python CLI
│   │   ├── fast_bpe.py           # Zero-regex mmap `LTOK` binary BPE tokenizer cache & LRU cache pruner
│   │   ├── onnx_crf_engine.py    # Zero-PyTorch ONNX + NumPy CRF + byte-boundary + parallel sliding-window engine
│   │   ├── export_crf_onnx.py    # PyTorch -> 136.5 MB INT8 ONNX (3-output) + crf_params.{npz,json} exporter
│   │   ├── crf_model.py          # mmBERT-small + CharCNNFusion + ByteBoundaryHead + FakeInt8Linear QAT + CRF
│   │   ├── gemma4_teacher.py     # Offline google/gemma-4-E2B-it LoRA teacher
│   │   ├── redactor.py           # Reversible redactor, RedactionVault & SHA-256 auditor
│   │   ├── taxonomy.py           # 10 span classes (21 BIO tags), 4 rubric flags & PolicyConfig
│   │   └── pure_neural_engine.py # Optional PyTorch GPU/MPS backend
│   └── training/                 # Iterative adversarial training, 4-way LwF-QAT & multi-corpus pipelines
├── rust-cli/                     # Standalone 21 MB native Rust CLI (`lacuna`, ~220 ms cached cold start & ~66 MB peak RAM on Apple M5 Pro)
├── eval/                         # 18 locked zero-leakage eval suites, suite_manifest.json, regression_gate.py & runners
├── tests/                        # 120 tests: unit, real-parser syntax preservation, 40+ hard negs, 10-class contrastive pairs, clean-codebase sweep, 20 KB seams, cache pruning, gate, installer & Rust parity
├── website/                      # Static landing page (https://getlacuna.dev/)
├── checkpoints/v5_onnx/          # Exported v5 QAT INT8 ONNX model bundle (136.5 MB, gitignored)
├── docs/                         # Detailed usage & architecture guides
├── Formula/lacuna.rb             # Homebrew Tap formula template
├── .pre-commit-hooks.yaml        # Git pre-commit hook manifest
├── Dockerfile                    # Slim zero-PyTorch CPU CLI container
├── Makefile                      # Install, Rust build, export, dist, test & benchmark shortcuts
├── AGENTS.md                     # Architectural invariants, LwF-QAT discipline & immutable release rules
└── BENCHMARKS.md                 # Full 18-suite methodology, X9/X10 regression gates & retain/drop ablation audit
```

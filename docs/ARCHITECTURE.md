# Architecture & Training

Lacuna replaces static regex rules and entropy thresholds with a single pure-neural model (`jhu-clsp/mmBERT-base`, `112.2M` active non-embedding parameters + `~0.14M` byte `Char-CNN` & byte-boundary heads) trained end-to-end across **10 secret/PII classes**, leveraging `mmBERT-base`'s shared cross-lingual encoder (1,800+ languages) plus balanced multilingual replay and script-level UTF-8 byte-boundary coverage rather than per-language rule sets.

For full 23-suite benchmark numbers and quantitative ablations, see [BENCHMARKS.md](../BENCHMARKS.md).

---

## 1. Model Design (`v1.6.0` / Model `v12`)

1. **Bidirectional Multilingual Encoder (`jhu-clsp/mmBERT-base`):**
   22-layer, 768-hidden, 12-head encoder (`112.2M` active non-embedding params; `2.63×` the active capacity of `mmBERT-small`) reading full left-and-right context across 1,800+ languages in a single pass. Inputs longer than 512 tokens automatically switch to overlapping newline-aligned sliding windows (`chunk_chars=650`, `overlap=150`) so multi-KB files and logs are scanned without truncation or overhead on short prompts.
2. **UTF-8 Byte `CharCNNFusion` Side-Branch (Exact FP32, `+0.2 MB` ONNX):**
   Extracts up to 16 UTF-8 bytes per subword token (`first 8 + last 8`) through parallel `k=3` and `k=5` convolutions (`Conv2d` over `(B, D, L, C)` sharing the exact `conv3`/`conv5` weights without `B*L` flatten/transpose overhead) + global max-pool + learned residual gate fused into encoder hidden states. Provides sub-token visibility into character entropy, prefix shapes, casing transitions, digit groupings, and punctuation boundaries (`#`, `:`, `@`, `$`, `/`, `!`, `&`). Both `char_emb` and `proj` stay in exact FP32.
3. **Three Learned Heads (Exact FP32):**
   * **Span Emission Head + Learned Linear-Chain CRF (`21 × 21` transition matrix):** Scores full BIO tag sequences via exact **Viterbi decoding in pure NumPy or pure Rust (`<0.2 ms`)**, producing tight sequence boundaries with zero heuristic snapping.
   * **Contextual Sub-Token UTF-8 Byte-Boundary Head (`~54K` params):** Fuses each token's contextual state with its per-byte `Char-CNN` features to emit `char_logits: (B, L, 16)` and decode the exact contiguous maximum-likelihood byte window. When BPE merges a secret's edge with adjacent syntax (`!",`, `";`, `"""`, `</`), this head trims to the exact byte without a single regex or character list.
   * **Attention + Max-Pooled Sequence Rubric Head:** Jointly predicts `HAS_REAL_SECRET`, `PLACEHOLDER_OR_BENIGN_DECOY`, `OBFUSCATED_SECRET`, and `CRITICAL_BLOCK_TRIGGER` to suppress false positives on placeholders, lockfile digests, password hashes (`bcrypt`/`argon2`/PBKDF2/LDAP), test cards, Git SHAs, resource UUIDs, boolean/shell expressions, and template URIs. Whenever the CRF localizes spans (`>= 1` span), detection fires cleanly; when `0` spans are localized, 0-span rubric-only fallback requires `HAS_REAL_SECRET >= 0.75` (`min_rubric_only_prob = 0.75`, mirrored in Rust and Python), eliminating noisy multi-KB document false alarms without losing recall.
4. **7-Bit Cross-CPU Outlier-Safe INT8 Export (`308.1 MB`):**
   Encoder `Linear` layers train with straight-through 7-bit (`[-64, 63]`) per-channel weight + dynamic activation fake quantization (`FakeInt8Linear(..., reduce_range=True)`), while keeping `char_cnn`, `span_head`, `char_boundary_head`, `attn_pool`, `rubric_head`, and `crf` in exact FP32. Dynamic ONNX quantization uses `QuantType.QInt8`, `per_channel=True`, `reduce_range=True`, and `op_types_to_quantize=["MatMul", "Gather"]` (keeping all `Gemm` heads in FP32), runs bit-exact ONNX graph cleanup (removing redundant SDPA NaN guards, deduplicating attention-mask casts, and fusing all 66 paired GeGLU + RoPE half-`Slice` ops into standard opset-17 `Split(axis=-1)` to prune `1,012` dead nodes with `[0.0, 0.0, 0.0]` INT8 drift), and applies automatic calibration-based FP32 preservation of extreme activation-outlier `mlp/Wo` `MatMul` layers (`max|x| > 50`, specifically `layers.{12,18,20,21}/mlp/Wo` where `layers.12` reaches `4,312×`), paired with validation-NLL rubric temperature calibration (`T = 1.70`). This prevents both non-VNNI 16-bit `VPMADDUBSW` overflow and x86_64 AVX2 per-tensor `DynamicQuantizeLinear` collapse (`max_rubric_diff_vs_torch = 0.063`, `max_rubric_diff_pertensor_vs_torch = 0.105`), maintaining tight ARM64 and x86_64 AVX2/VNNI parity.
5. **Runtime & Startup Engineering (Python == Rust Parity):**
   * **Derived runtime cache:** First load writes a pre-optimized FlatBuffers `.ort` graph and a compact binary BPE table (`LTOK` v1, cutting tokenizer load to `~0.5 ms`) into `~/.cache/lacuna/runtime_cache/` (LRU-pruned to 4 entries per type).
   * **Standalone Rust CLI (`21 MB`):** Statically linked ONNX Runtime + parallel tokenizer/ORT loading (`~350 ms` cold on Apple M5 Pro) + parallel multi-chunk scanning + progressive-wave fail-fast `BLOCK` short-circuiting (`[0..2) → [2..8) → [8..n)` + wave-boundary seam scan, cutting 50 KB early-secret `BLOCK` latency `4.4–5.1×`), verified for exact parity with the zero-PyTorch Python runtime.
   * **Warm NDJSON worker (`lacuna --serve`) & Bash Context:** Keeps ONNX loaded in memory across agent turns (`~6–15 ms` per scan) for the native Claude Code, Codex, and OpenCode plugins and custom harnesses. Accepts an optional 1-line `"context"` header (e.g. `"$ git rev-parse HEAD"`, sent only for shell/`Bash` tool outputs) so the encoder disambiguates bare shell stdout (`uuidgen`, `shasum`, `kubectl`, `printenv`), with automatic bare-scan fallback whenever a span hits the command header so secrets inside commands never bleed into clean stdout.

---

## 2. Iterative Training Pipeline (`Rounds 0–20`)

Rather than patching failures with regexes, Lacuna was trained across **20 iterative rounds** on a single Apple M5 Pro (64 GB), enforcing a strict **0 SHA-256 overlap** lock against all 23 evaluation suites (`eval/suite_manifest.json`) at every step:

1. **Multi-Family Local MoE Red-Teaming (`Rounds 1–4`):** Offline Apple MLX sparring models (`Qwen3-Coder-30B-A3B` + `Gemma-4-26B-A4B`) generated obfuscated secrets, multilingual prompts, and decoys targeting the active model's failures.
2. **Live Failure Mining (`Rounds 5–10`):** Each round scored unseen disjoint code, developer threads, financial PII, and contrastive edge cases to harvest and upweight false negatives and false positives.
3. **Offline Multi-Family Teacher Ensemble (`Round 10`):** Trained two distinct offline teachers (never loaded at runtime): `google/gemma-4-E2B-it` + LoRA `r=16` (soft rubric targets) and `mmBERT-base + CRF` (token-level BIO emission KL + ensemble rubric logits).
4. **4-Way LwF-QAT + Byte-Boundary & Chunk Mining (`Rounds 11–16`):** Anchoring replay rows on the previous promoted INT8 ONNX model prevented catastrophic forgetting while adding the UTF-8 Byte-Boundary Head, sliding-window hard-negative mining (`CredDetX dev`), entity IDs, UUID/SHA/IBAN contrastives, and same-basin model souping.
5. **Clean `mmBERT-base` Retrain + Corpus De-Poisoning + Online Invariance (`Round 17 / v1.1.0 → v1.1.2`):**
   * Audited the corpus and deterministically purged **1,512 poisoned upstream negative rows** (`1,176` `prowl` multi-candidate negatives, `108` CredDetX dev crop-dropped RSA keys, `228` `prowl_neg_synthetic` secret-under-key rows).
   * Added `OnlineInvarianceAugmentor` (`src/training/augmentations.py`) for span-exact trailing `\n`/`\r\n`/space and leading-symbol/`&&` password perturbations plus 5 balanced 1:1 contrastive families.
   * Trained `jhu-clsp/mmBERT-base` cleanly from scratch (BF16 → exact 7-bit `reduce_range=True` QAT → decoupled L2-SP polish → 3-way same-basin soup), added automatic FP32 preservation for activation-outlier `mlp/Wo` layers (`v1.1.1`), and ran a 2-epoch cross-CPU LwF-QAT micro-polish soup (`v1.1.2` / Model `v8`) fixing ISA code comments, password-only URI spans, and all-caps English banners.

6. **Shell Tool-Context 4-Way LwF-QAT + 50% Context Dropout (`Round 18 / v1.3.0` / Model `v9`):**
   * Trained a 2-epoch 7-bit `reduce_range=True` LwF-QAT + decoupled L2-SP (`wd_sp=1.5`) polish on `19,400` zero-leakage rows (`8,000` bare replay + `8,000` prefixed replay with 50% context dropout across neutral, adversarial `tests/fixtures/*`, and `deploy/prod/*` paths + `3,400` 1:1 bare-shell command contrastives) and merged a `50/50` same-basin soup with `v8`.
   * Cut bare `Bash` stdout false alarms by `3×` (`21/22` clean vs `7/22` bare `v8`) while holding `14/14` secret recall, tightening per-tensor x86_64 AVX2 parity `4.9×` (`0.264 → 0.054`), and setting new records on `X10` (`98.5%` F1 / `97.0%` Pair Acc / `3.0%` FPR), `X6` (`99.3%` F1), and All-16 Exact Span F1 (`73.30%`).

7. **AI-Agent Runtime Hardening + 0-Span Rubric Gating (`Round 19 / v1.4.0` / Model `v10`):**
   * Built the locked 440-row `X11` AI Agent Runtime suite (`eval/build_x11_agent_runtime.py`) spanning 8 real agent surfaces (`Bash` commands & header bleed, `Read` line-number gutters, `Grep`/`git diff`, JSON-escaped `MCP`/`WebFetch`, noisy multi-KB docs, prompt traps, and PFX/shell-fallback/URL recall edges) plus `Agent-Core` aggregate gating.
   * Trained a 2-epoch 7-bit `reduce_range=True` LwF-QAT + decoupled L2-SP (`wd_sp=1.5`) model on `21,409` zero-leakage rows (`13,416` `v9` teacher-anchored replay + `7,993` strictly balanced 1:1 agent contrastives across minified JS, TLS/lockfiles, 8-language public vendor IDs `OAUTH_CLIENT_ID`/`pi_3`/`prj_`/`chatcmpl-`/`WALLET_ADDRESS`/doc JWTs, prompt reset traps, Bash edge commands, Read/Grep/MCP tool wrappers, headerless Base64 PFX bundles, `${VAR:-fallback}` defaults, and Azure `AccountKey` spans), paired with `min_rubric_only_prob = 0.75` across Python and Rust.
   * Cut `Agent-Core` average FPR by `34%` (`2.67% → 1.76%`), lifted `X10` to **100.0% F1 / 0.0% FPR / 100.0% Pair Acc**, lifted `X11` from `87.5%` / `22.3%` FPR to **98.9% F1 / 2.3% FPR**, lifted blind `X2` Arthur-AI from `91.6%` (`12.6%` FPR) to **93.5% F1 (`8.5%` FPR)**, and lifted blind `X5` CredDetX from `94.4%` (`6.7%` FPR) to **96.5% F1 (`4.7%` FPR, `97.7%` Rec)**.

8. **Public Corpus Hardening + Agent-Session Breadth + Soup Calibration (`Round 20 / v1.5.0` / Model `v11`):**
   * Built two new locked benchmarks (`eval/build_x12_agent_sessions.py` and `eval/build_x13_tamarillo_ood.py`): **`X12`** (520 rows / 260 1:1 pairs spanning 8 real coding-agent surfaces: messy human prompts, crash logs/HTTP, dev configs, modern SaaS/AI keys, crypto private material, encoded/obfuscated, MCP/DB/browser, and bare zero-context IDs/prose) and blind **`X13`** (312 untouched rows from `Tamarillo/agent-pii-secrets-2026` `phi4_ood_test.jsonl`, Apache-2.0, secrets-only), expanding the regression gate to **21 locked suites** (`0` overlaps across `10,245` hashes).
   * Trained a 2-epoch 7-bit `reduce_range=True` LwF-QAT + decoupled L2-SP (`wd_sp=1.5`) model (`src/training/run_gen20_public_fp.py`) on `25,575` zero-leakage rows (`15,500` `v10` teacher-anchored replay + `10,075` new rows combining `Tamarillo/qwen3_train`, full multi-KB sliding-window `CredDetX dev` chunks, hard-mined `UltraChat 200k` + fresh `Nemotron-PII` positives/negatives paired 1:1 against standard dummy PCI test cards, `qwalora/secret-scanner-blind-spots`, and 8 targeted contrastive families covering bare zero-context UUID/SHA/crypto addresses, OAuth callbacks & analytics cookies, Turkish passwords, lowercase JSON passwords, inline-comment keys, and exact DB URI / trailing-symbol / Google OAuth refresh token boundaries), then merged an **`80/20` same-basin soup** (`0.80 × gen_20e + 0.20 × v10`) with validation-NLL rubric temperature calibration (`T = 1.70`).
   * Cut `Agent-Core` (13 suites) average FPR by **72%** (`2.32% → 0.65%`) while lifting Macro F1 to **98.98%** (`+1.00%`), drove `CredData` to **99.2% F1 / 0.0% FPR**, swept `X9`, `X10`, `X11`, `X12`, and blind `X13` at **100.0% F1 / 0.0% FPR**, cut 0-span rubric-only FPs by **67%** (`12 → 4`), and set new highs on `Blind-7` (**82.09%**, with `X2` Arthur-AI at `94.4%` F1 / `5.8%` FPR and `X5` CredDetX at `97.2%` F1 / `2.7%` FPR), `All-16` Macro F1 (**89.41%**), and `All-16` Exact Span F1 (**74.14%**).

| Round / Release | Architectural & Training Milestone |
| :--- | :--- |
| **Rounds 0–4** | Synthetic seed → hard-negative mining → multi-family MLX MoE red-teaming |
| **Rounds 6–8** | Pure-neural shift (Learned CRF + teacher KD) + `CredData` & Betterleaks contrastive curriculum |
| **Round 9** | Single-tier distilled `mmBERT-small` INT8 ONNX (`136.4 MB`) |
| **Round 10** | `Gemma-4-E2B-it` + `mmBERT-base` teacher ensemble + UTF-8 `CharCNNFusion` + Fake-INT8 QAT |
| **Round 11** | 4-way LwF-QAT anchored polish on ephemeral developer edge cases |
| **Round 12** | Sub-token UTF-8 Byte-Boundary Head (exact contiguous MLE byte trimming; `100%` syntax valid) |
| **Round 13 (`v1.0.0–1.0.1`)** | Multi-KB sliding-window chunk mining + implicit-auth contrastives + `reduce_range=True` cross-CPU INT8 |
| **Round 14 (`v1.0.2`)** | Random 32-char entity-ID contrastives, full-span IBAN boundaries, single-span consistency |
| **Round 15 (`v1.0.3`)** | General ID/UUID/SHA/KV/multilingual prose contrastives + 3-way same-basin Model Soup |
| **Round 16 (`v1.0.4`)** | UUID-formatted secrets, SQL/Markdown/SHA contrastives + decoupled L2-SP soup |
| **Round 17 (`v1.1.0–1.1.1`)** | Clean `mmBERT-base` retrain, 1,512-row corpus de-poisoning, online invariance aug, outlier-safe FP32 `mlp/Wo` export (`308.4 MB`) |
| **Round 17+ (`v1.1.2–1.2.0` / `v8`)** | Cross-CPU LwF-QAT micro-polish soup (`0.62 × v7 + 0.38 × v8_raw`) across ARM64 & x86_64 AVX2 |
| **Round 18 (`v1.3.0` / `v9`)** | Tool-context 4-way LwF-QAT (50% context dropout + bare shell contrastives + 50/50 L2-SP soup) & `--serve` Bash context |
| **Round 19 (`v1.4.0` / `v10`)** | AI-agent runtime 4-way LwF-QAT (public vendor IDs, minified JS, prompt traps, PFX/fallback/Azure recall) + `0.75` 0-span rubric gate + `X11` suite |
| **Round 20 (`v1.5.0` / `v11`)** | Public-dataset + coding-agent breadth 4-way LwF-QAT (`Tamarillo`, `CredDetX`, `UltraChat`, `Nemotron-PII`, `qwalora`, 8 contrastive families) + `80/20` soup + NLL temperature calibration (`T=1.70`) + `X12`/`X13` suites |
| **Tier-1 Opts (`v1.6.0` / `v12`)** | Bit-exact ONNX graph cleanup (`CharCNNFusion` `Conv2d` + 66 GeGLU/RoPE half-`Split` fusions pruning 1,012 dead nodes, `308.1 MB`), progressive-wave fail-fast `BLOCK` (`4.4–5.1×` faster 50 KB early-secret blocking), and `@file`/MCP plugin upgrades |

---

## 3. Repository Structure

```text
.
├── src/
│   ├── lacuna/                   # Zero-PyTorch runtime, NumPy CRF, byte-boundary trimmer, CLI & ONNX exporter
│   │   ├── cli.py                # Unix-pipeable Python CLI + `--serve` warm NDJSON worker
│   │   ├── fast_bpe.py           # Zero-regex mmap `LTOK` binary BPE tokenizer cache & LRU pruner
│   │   ├── onnx_crf_engine.py    # ONNX + NumPy CRF + byte-boundary + parallel sliding-window engine
│   │   ├── export_crf_onnx.py    # PyTorch -> outlier-safe INT8 ONNX + crf_params.{npz,json} exporter
│   │   ├── crf_model.py          # mmBERT-base + CharCNNFusion + ByteBoundaryHead + 7-bit QAT + CRF
│   │   ├── gemma4_teacher.py     # Offline google/gemma-4-E2B-it LoRA teacher
│   │   ├── redactor.py           # Reversible redactor, RedactionVault & SHA-256 auditor
│   │   ├── taxonomy.py           # 10 span classes (21 BIO tags), 4 rubric flags & PolicyConfig
│   │   └── pure_neural_engine.py # Optional PyTorch GPU/MPS backend
│   └── training/                 # Shared LwF-QAT library (`common.py`, `trainer.py`), `OnlineInvarianceAugmentor` & Gen 20 recipe
├── rust-cli/                     # Standalone 21 MB native Rust CLI (`lacuna`, `--serve`, Python parity, `cargo test` unit suite)
├── plugins/                      # Native pre-inference plugins (all using warm `lacuna --serve`)
│   ├── claude-code/              # Claude Code Mod (CLI, Claude Desktop Code tab, VS Code) + 24 Bun CI tests
│   ├── codex/                    # OpenAI Codex plugin + zero-dep Python stdio MCP server (CLI & Desktop)
│   └── opencode/                 # OpenCode v2 Server + CLI TUI + Desktop GUI + RPC plugin + 19 Bun CI tests
├── .claude-plugin/               # Claude Code plugin marketplace catalog
├── .agents/plugins/              # OpenAI Codex plugin marketplace catalog
├── eval/                         # 23 locked zero-leakage suites (incl. X14 wild-clean & X15 2-18 KB haystack), suite_manifest.json & regression_gate.py
├── tests/                        # 178 zero-xfail Python tests (unit, syntax, agent runtime, X12-X15, Bash context, cross-CPU parity, cross-lingual canary, Rust parity, Codex plugin)
├── website/                      # Static landing page (https://getlacuna.dev/)
├── docs/                         # Usage & architecture guides
├── checkpoints/v12_onnx/         # Exported v12 ONNX bundle (308.1 MB, gitignored)
├── Formula/lacuna.rb             # Homebrew Tap formula
├── Dockerfile                    # Slim zero-PyTorch CPU container
├── Makefile                      # Install, build, export, test, benchmark & gate targets
├── AGENTS.md                     # Architectural invariants, LwF-QAT discipline & release rules
└── BENCHMARKS.md                 # Full 23-suite results, ablations & reproduction commands
```

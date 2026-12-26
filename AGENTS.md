# AGENTS.md — Engineering & Release Rules for Lacuna

This file defines non-negotiable architectural invariants, ML training discipline, and release/versioning rules for AI agents and contributors working in this repository.

---

## 1. Core Architectural & Engineering Invariants

1. **100% Pure Neural Runtime (Zero Regex, Zero Heuristics, Zero Allowlists):**
   - Never add regex patterns, prefix lists, entropy rules, hardcoded allowlists, or post-hoc emission-logit hacks (`emissions[:, 0] -= ...`) to `src/lacuna/` or `rust-cli/src/main.rs`.
   - Every detection, decoy suppression, and exact byte-level span boundary must come purely from learned neural weights (`mmBERT-base` + exact-FP32 UTF-8 byte `Char-CNN` + Learned 21-state Linear-Chain CRF + Contextual Sub-Token UTF-8 Byte-Boundary Head `char_logits`).
2. **Ultra-Slim Zero-PyTorch Runtime:**
   - Core Python dependencies in `pyproject.toml` are strictly `onnxruntime`, `tokenizers>=0.21.0,<1.0.0` (`tokenizers==1.0.0` breaks `.no_truncation()`/`.encode()`), `numpy`, and `huggingface-hub`.
   - Keep `torch`, `transformers`, `datasets`, `onnx`, and `mlx` strictly under `[project.optional-dependencies]` (`torch` / `train`), and keep training imports lazy so `lacuna` CLI and `lacuna benchmark --check-leakage` work with zero PyTorch installed.
3. **Python & Native Rust CLI Parity:**
   - Any behavioral change to scanning, sliding-window chunking, redaction placeholders, exit codes, or CLI flags in `src/lacuna/` must be mirrored in `rust-cli/src/main.rs` and verified by `tests/test_end_to_end.py::test_rust_cli_exact_parity_if_built`.
   - Keep `allow_hyphen_values = true` on `-t`/`--text` in `rust-cli/src/main.rs` so inline inputs starting with dashes (e.g. `-----BEGIN OPENSSH PRIVATE KEY-----`) are never misparsed as flags.
4. **Zero Raw Secret Logging:**
   - Block alerts and `--json` audit findings must only ever emit the 16-char SHA-256 prefix (`secret_sha256_prefix`), never raw secret text.
5. **Cross-CPU INT8 Quantization Safety (`reduce_range=True` + Outlier-Safe FP32 Preservation):**
   - Always pass `reduce_range=True` alongside `weight_type=QuantType.QInt8`, `per_channel=True`, and `op_types_to_quantize=["MatMul", "Gather"]` (omitting `"Gemm"` so head/`Char-CNN` `Gemm` nodes stay in exact FP32) in `src/lacuna/export_crf_onnx.py`. Non-VNNI x86_64 CPUs (AVX2 / pre-VNNI AVX-512) execute `U8S8` `MatMulInteger` via 16-bit `VPMADDUBSW`, which overflows with full 8-bit weights (`255×127×2 > 32767`) but is mathematically overflow-free with 7-bit weights (`32640 < 32767`).
   - Always keep extreme activation-outlier encoder `MatMul` layers (`max|x| > 50`, detected automatically via `_find_activation_outlier_matmuls` — e.g. ModernBERT `layers.{12,18,20,21}/mlp/Wo`) in exact FP32. ARM64 ONNX Runtime uses per-row `DynamicQuantizeMatMul`, hiding `[CLS]` activation spikes locally, while x86_64 AVX2 falls back to per-tensor `DynamicQuantizeLinear` where a `~4,000` spike wipes out 99% of normal tokens. Keep `tests/test_adversarial_and_fp_hardening.py::test_int8_pertensor_cross_cpu_parity` (`ORT_DISABLE_ALL`) passing locally before every push.
6. **Regression-Safe Improvements & Permanent Case Locking:**
   - Every codebase improvement, bug fix, or newly handled edge case must be strictly regression-safe: never trade away existing coverage, false-positive rate, syntax validity, latency, or Python/Rust parity to fix a new case.
   - Lock every new behavior or edge case permanently with deterministic regression coverage:
     - Runtime, CLI, redaction, chunking, or syntax changes: add tests in `tests/` (including hard-negative / parity tests where applicable) and pass `make test`.
     - Model or scanning edge cases: add locked eval cases (updating `eval/suite_manifest.json` and re-verifying zero leakage via `lacuna benchmark --check-leakage`) and pass `make gate` with zero regressions against the locked baseline audit.
   - Whenever scanning, tokenization, chunking, redaction, or model weights are touched, run both `make test` and `make gate` before committing.
7. **Docs & Website Sync on Every User-Facing Change:**
   - Treat documentation and the website as part of the definition of done—do not wait for a model release to update them.
   - Whenever a change alters CLI flags, redaction behavior, supported formats/languages, installation steps, suite/test counts, versions, or benchmark numbers, update every affected surface in the same commit:
     - Website: `website/index.html` (copy, stats, benchmark callouts, links, and JSON-LD `softwareVersion` / `featureList`), `website/main.js`, and `website/style.css` as needed.
     - Docs: `README.md`, `BENCHMARKS.md`, `docs/USAGE.md`, `docs/ARCHITECTURE.md`, and `AGENTS.md` (when invariants or workflows change).

---

## 2. ML Training, Zero-Leakage & Retain/Drop Discipline

1. **Strict Zero-Leakage Across All Locked Eval Suites:**
   - Every training corpus must hash-filter and hard-assert `0` SHA-256 overlap against ALL `eval/*.jsonl` files (including raw dumps).
   - Verify before promotion with:
     ```bash
     lacuna benchmark --check-leakage --train-file data/<train_file>.jsonl
     ```
2. **Prevent Catastrophic Forgetting with LwF-QAT:**
   - When polishing an existing promoted generation on newly discovered edge cases, **do not** run un-anchored multi-epoch fine-tuning without teacher distillation (it erases placeholder calibration on blind suites like `X4_um_dlp_pci` and `X2_arthur_sec`).
   - Instead, use **Learning-without-Forgetting (LwF) Fake-INT8 QAT** (built on the shared primitives in `src/training/common.py`, see `src/training/run_gen20_public_fp.py`): run the previous promoted INT8 ONNX model as a frozen teacher providing token-level emission KL + 4-dim rubric KL + per-byte `char_logits` KL + gentle CRF transition anchoring on all replay rows, while training newly mined contrastives on pure ground truth.
3. **Concept-First Contrastives & Cross-Lingual Generalization (No Per-Language Template Whack-a-Mole):**
   - Do **not** hand-author repetitive per-language phrasing tables to patch individual missed phrases; rely on `mmBERT-base`'s shared cross-lingual encoder and fix the underlying semantic boundary with diverse, natural minimal pairs that flip one semantic axis at a time (e.g., auth target + out-of-domain literal value vs. in-domain mechanism, non-auth verb, and non-digital domain) so recall gains never trade away generic-prose false positives.
   - Guard multilingual replay balance across generations: avoid English-heavy negative dumps that push non-English share below `25%` and shift the shared prose threshold across other languages (`lacuna benchmark --check-leakage` reports language balance and warns on drift).
   - Keep **script/byte-boundary coverage** separate from semantic rules: only structurally distinct script/tokenization typologies (spaced Latin, space-less CJK, agglutinative attached particles, non-ASCII quote delimiters) need coverage for the UTF-8 `Char-CNN` and byte-boundary head (`char_logits`).
   - Treat unseen languages (e.g. `nl`, `pl`) as held-out zero-shot eval canaries (`eval/regression_gate.py` cross-lingual prose canary) to confirm transfer stayed intact rather than adding them as per-language training targets.
4. **Empirical 21-Suite & Automated Retain/Drop Regression Gate (`make gate`):**
   - Never promote a new model generation without passing the automated Retain/Drop Regression Gate (`eval/regression_gate.py` via `make gate` / `make gate-run`) against the locked baseline audit (`eval/v12_baseline_audit.json`).
   - The gate diffs every candidate across all **21 locked suites** (`Agent-Core` (13 suites), `Core-4`, `Blind-7`, `X8 Syntax Code`, `All-16`, **`X9 Chat/IDs/UUID/SHA/IBAN/Single-Span`** (270 rows), **`X10 10-Class Contrastive Pairs`** (400 rows / 200 pairs), **`X11 AI Agent Runtime`** (440 rows / 220 pairs across 8 agent surfaces), **`X12 Agent-Session Prompts & Breadth`** (520 rows / 260 pairs across 8 coding-agent surfaces), and blind **`X13 Tamarillo Phi-4 OOD`** (312 rows)), enforces aggregate & per-suite circuit breakers (F1, FPR, Exact Span F1, real-parser `Syntax OK`, zero-increase `X9` single-span splits, `X10`/`X11`/`X12` Strict Pair Accuracy, 0-span rubric-only FP tracking, CPU latency), prints exact per-row `+fixed / -regressed` IDs, runs the cross-lingual generic-prose zero-FP canary (`0` benign FPs allowed + zero-shot recall diagnostics), and sweeps Lacuna's own clean production source files for `0` false positives.
   - Always run `make test` (all 174 zero-xfail tests: unit, real-parser syntax preservation across JSON/YAML/TOML/Python/XML/INI/JS/SQL/HCL, 40+ hard-negative zero-FP checks, bare German SHA wide-margin check, Gen 16 UUID secret regressions, Gen 17 newline/whitespace metamorphic invariance & symbol-leading/boolean contrastives, Gen 18 Bash `$ <cmd>` context disambiguation & header-bleed guard, Gen 19 AI-agent runtime regression & 0-span rubric-only gating (`0.75`) tests, Gen 20 agent-session FP hardening, Turkish/lowercase/DB-URI/boundary & `X12`/`X13` tests, FP32 vs INT8 & per-tensor x86_64 AVX2 cross-CPU parity, 10-class contrastive minimal pairs & surgical mixed-context tests + all closed v5/v6 asymmetries, `CharCNNFusion` `Conv2d` equivalence, progressive-wave fail-fast multi-chunk block short-circuit & SDPA + 66 half-`Split` graph cleanup bit-exact parity, clean repo source-file zero-FP sweep, cross-lingual generic-prose canary, metamorphic invariance, 20 KB chunk-seam straddling, Unicode UTF-8 alignment, X9/X10/X11/X12/X13 builders & regression gate checks, shared `training.common`, corpus language-balance audit, training augmentation & 7-bit QAT unit tests, `file_fingerprint16` interior-probe & `prune_cache_dir` checks, installer Intel Mac safety, and single- + multi-chunk Python == Rust CLI parity in `--redact`, `--context`, `--serve`, and progressive-wave fail-fast block modes).
   - Keep `eval/suite_manifest.json` SHA-256 checksums intact (`lacuna benchmark --check-leakage` verifies both manifest integrity and 0 training-eval overlap across all 20 locked JSONL files / 21 suites).

---

## 3. Immutable Model & CLI Release Versioning Protocol

> **Critical Rule:** Whenever model weights change, **always upload and immutably tag the new model on Hugging Face (`leverage-computer/lacuna`, tag `v<N>`) before cutting or pushing any `vX.Y.Z` release tag**, and pin its exact 40-char commit SHA + `model_int8.onnx` SHA-256 alongside a new cache directory (`v<N>_onnx`). Never push a `vX.Y.Z` release tag until the Hugging Face upload and `v<N>` tag are live.
>
> **Why:** Lacuna is 100% offline at runtime, and `install.sh` skips downloading weights if `${MODEL_DIR}/model_int8.onnx` already exists on disk. If you release without uploading to Hugging Face first—or push new weights to `main` without bumping `v<N>_onnx` and pinning the new commit SHA—**fresh installs break or existing users who re-run `install.sh` silently stay on the old cached weights**, and older CLI releases (`v1.0.0`, etc.) lose reproducibility.

Whenever a new model version **`v<N>_onnx`** is promoted, follow this exact checklist:

### Step 1 — Update the Model Card & Publish an Immutable Model Tag (`v<N>`) on Hugging Face (`leverage-computer/lacuna`)
First update the Hugging Face Model Card (`checkpoints/v<N>_onnx/README.md`) with the new model version, verified benchmark numbers, and usage snippets. Then stage the ONNX runtime bundle (`model_int8.onnx`, `model.onnx`, `crf_params.npz`, `crf_params.json`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `checksums.txt`, `README.md`) plus optional BF16 SafeTensors (`model_bf16.safetensors`, `lacuna_config.json`), upload to `leverage-computer/lacuna`, tag `v<N>`, and capture the exact 40-char commit SHA:

```bash
STAGE="$(mktemp -d /tmp/lacuna-hf-v<N>.XXXXXX)"
cp checkpoints/v<N>_onnx/{model_int8.onnx,model.onnx,crf_params.npz,crf_params.json,tokenizer.json,tokenizer_config.json,config.json,README.md} \
   checkpoints/gen_<G>_single_tier_crf/{model_bf16.safetensors,lacuna_config.json} "$STAGE/"
(cd "$STAGE" && shasum -a 256 config.json crf_params.json crf_params.npz lacuna_config.json model.onnx model_bf16.safetensors model_int8.onnx tokenizer.json tokenizer_config.json > checksums.txt)

hf upload leverage-computer/lacuna "$STAGE" . --commit-message "Upload Lacuna v<N> (Gen <G>)"
.venv/bin/python -c "from huggingface_hub import HfApi; api=HfApi(); sha=api.repo_info('leverage-computer/lacuna').sha; api.create_tag('leverage-computer/lacuna', tag='v<N>', revision=sha); print(sha)"
rm -rf "$STAGE"
```

### Step 2 — Bump Both the Model Version & Semver CLI Version (`vX.Y.Z`)
Update every version and default model path in one atomic commit so existing users who re-run `install.sh` automatically receive **both** the new binary and the new `~/.cache/lacuna/v<N>_onnx` model directory:

- **CLI / Package Version (`X.Y.Z`):**
  - `pyproject.toml` (`version = "X.Y.Z"`)
  - `src/lacuna/__init__.py` (`__version__ = "X.Y.Z"`)
  - `rust-cli/Cargo.toml` (`version = "X.Y.Z"`; `rust-cli/src/main.rs` uses `#[command(version)]` to read `CARGO_PKG_VERSION` automatically)
  - `rust-cli/Cargo.lock` (refreshed by `make build-rust`)
  - `Formula/lacuna.rb` (`url` version)
  - `.claude-plugin/marketplace.json` & `plugins/claude-code/.claude-plugin/plugin.json` (`version`)
  - `.agents/plugins/marketplace.json`, `plugins/codex/plugin.json`, & `plugins/codex/server/lacuna_mcp.py` (`version` / `SERVER_VERSION`)
  - `plugins/opencode/package.json` & `plugins/opencode/gui/plugin.toml` (`version`)
- **Model Bundle (`leverage-computer/lacuna` @ pinned SHA / `v<N>_onnx`):**
  - `install.sh` (`DEFAULT_HF_REV`, `DEFAULT_MODEL_INT8_SHA256`, `MODEL_DIR`, help text)
  - `src/lacuna/onnx_crf_engine.py` (`DEFAULT_HF_REVISION`, `default_cache_dir()`, `default_onnx_bundle_dir()`)
  - `rust-cli/src/main.rs` (`v<N>_onnx` in `resolve_model_dir()`)
  - `src/lacuna/cli.py` & `src/lacuna/export_crf_onnx.py`
  - `.github/workflows/ci.yml` (`~/.cache/lacuna/v<N>_onnx` cache key) & `.github/workflows/release.yml` (release body text)
  - `Dockerfile` & `.dockerignore`
- **Website, Benchmarks, Docs & Specs (never leave stale version numbers):**
  - `eval/v<N>_baseline_audit.json` (save the promoted 21-suite audit JSON and update default `--baseline` in `Makefile` and `eval/regression_gate.py`)
  - `website/index.html` (false-alarm callout, CredData / Arthur-AI / Agentic chart bars, total suite count, redaction copy)
  - `README.md` (verified benchmark table, suite count, concise layout without em-dashes)
  - `BENCHMARKS.md` (all 21 suites, retain/drop ablation row for the new version, reproduction commands)
  - `docs/ARCHITECTURE.md` (model architecture details, iterative training evolution table, repository structure)
  - `docs/USAGE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `PUBLISHING.md` (version tags, `v<N>_onnx` paths, test/suite counts)

### Step 3 — Verify Locally Before Tagging
```bash
sh -n install.sh
make build-rust
make test
lacuna benchmark --check-leakage --train-file data/gen<N>_pure_train.jsonl
make gate
make benchmark-fast
```
Confirm `rust-cli/target/release/lacuna --version` outputs `lacuna X.Y.Z`.

### Step 4 — Push `main`, Tag `vX.Y.Z`, and Verify Live Install
```bash
git push origin main
git tag vX.Y.Z && git push origin vX.Y.Z
```
1. Watch `.github/workflows/release.yml` complete green across the Linux CI platforms (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`) and confirm `vX.Y.Z` is marked **Latest** on GitHub Releases.
2. **Build & attach macOS Apple Silicon (`aarch64-apple-darwin`) locally (NEVER add a macOS GitHub Actions runner job):** GitHub's macOS runner minute cap is constantly tight, so macOS builds and tests intentionally run locally. After the Linux release publishes, package `rust-cli/target/release/lacuna` + `LICENSE` + `README.md` into `lacuna-vX.Y.Z-aarch64-apple-darwin.tar.gz`, download & append its SHA-256 to `checksums.txt`, and attach both with `gh release upload vX.Y.Z --clobber`.
3. Live-test the real installer end-to-end into a temporary directory (and clean up afterwards):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
     sh -s -- --install-dir /tmp/lacuna-verify-bin --model-dir /tmp/lacuna-verify-model
   /tmp/lacuna-verify-bin/lacuna --version
   LACUNA_MODEL_DIR=/tmp/lacuna-verify-model /tmp/lacuna-verify-bin/lacuna --redact -t 'smtp.login(user, "hunter2")'
   rm -rf /tmp/lacuna-verify-bin /tmp/lacuna-verify-model
   ```

---

## 4. Repository Hygiene & GitHub Push Protection

- Never commit files in `checkpoints/`, `data/`, or `eval/*.jsonl` (gitignored; large binaries and upstream test fixtures).
- Avoid putting provider-regex-matching literals (e.g., `sk_live_...`, real AWS keys) in tracked code, docs, or tests so GitHub Secret Scanning Push Protection stays clean.
- Keep `AGENTS.md` updated whenever release steps, build targets, or core invariants change.

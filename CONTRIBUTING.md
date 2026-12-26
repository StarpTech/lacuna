# Contributing to Lacuna

Thank you for helping make pure-neural secret scanning and redaction faster, simpler, and more accurate!

---

## Development Setup

### Minimal Runtime / Test Setup (Zero PyTorch — macOS, Linux, Windows)
```bash
make install
make test
```

### Full Apple Silicon Training Setup (PyTorch MPS + MLX)
```bash
make install-train
make test
```

---

## Architecture Principles (Please Read Before Submitting a PR)

1. **100% Pure-Neural Detection (No Heuristics or Static Regex Patches):**
   Do **not** add runtime regex filters, hardcoded vendor prefix lists, placeholder string blocklists, or hand-coded span-boundary snapping to `src/lacuna/`. Detection improvements must come from architecture, loss design, or contrastive training data.
2. **Strict Zero-Leakage Discipline:**
   Never copy text from `eval/*.jsonl` into any training script or dataset. Every training pipeline must pass:
   ```bash
   make check-leakage
   ```
   confirming **0 exact SHA-256 overlaps** across all locked evaluation suites.
3. **Keep the Runtime Minimal & CLI-First:**
   The live runtime serves a **single `308.1 MB` outlier-safe QAT INT8 `mmBERT-base` ONNX model** (`checkpoints/v12_onnx`, including the exact-FP32 `Char-CNN`, Learned CRF, Sub-Token UTF-8 Byte-Boundary Head, and outlier `mlp/Wo` layers, quantized with `reduce_range=True` for cross-CPU x86_64 AVX2/VNNI & ARM64 parity) with 4 core Python packages (zero PyTorch) plus a standalone `21 MB` native Rust binary (`rust-cli/`), exposing a Unix-pipeable CLI (fail-fast exit `1` by default; `--redact` for sanitized `stdout`). Do not introduce HTTP servers or heavy runtime frameworks into core dependencies—keep training-only tools under `[project.optional-dependencies].train`.

---

## How to Contribute

### 1. Add a Missing Edge Case or Regression Test
Found a false positive (benign snippet mistakenly blocked/redacted) or a false negative (real-looking synthetic secret missed)?
1. **Never use real production secrets**—always synthesize realistic fake tokens.
2. Add a unit test in [tests/test_syntax_preservation.py](tests/test_syntax_preservation.py), [tests/test_adversarial_and_fp_hardening.py](tests/test_adversarial_and_fp_hardening.py), or [tests/test_end_to_end.py](tests/test_end_to_end.py) (use split prefixes for synthetic vendor tokens so GitHub Push Protection stays clean).
3. Run `make test`, `make benchmark-fast`, and `make benchmark-syntax`, and include the before/after Markdown table in your PR description.

### 2. Run a Local Iterative Training & Hard-Example Mining Cycle
On an Apple Silicon Mac (32 GB+ recommended; 64 GB runs a full cycle in ~20 min):
```bash
# 1. Build a strictly eval-disjoint, de-poisoned dataset
PYTHONPATH=src:. .venv/bin/python -u src/training/run_gen20_public_fp.py --phase data

# 2. Verify SHA-256 suite_manifest.json integrity & 0 eval overlap across all 21 locked suites
lacuna benchmark --check-leakage --train-file data/gen20_agent_v11_train.jsonl

# 3. Train 7-bit LwF-QAT public + agent-session polish & export to v12_onnx
PYTHONPATH=src:. .venv/bin/python -u src/training/run_gen20_public_fp.py --phase all

# 4. Run full 21-suite benchmark & automated retain/drop regression gate (vs eval/v12_baseline_audit.json)
make gate-run
```

---

## Pull Request Checklist

- [ ] `make test` passes (all 174 zero-xfail unit, syntax-preservation, hard-negative, newline-invariance, symbol-contrastive, 10-class contrastive-pair, AI-agent runtime, Gen 20 FP-hardening & X12/X13, Bash context & header-bleed, FP32/INT8 & per-tensor cross-CPU parity, fail-fast block, SDPA graph cleanup, clean-codebase, cross-lingual canary, adversarial, regression-gate, installer & Rust parity tests)
- [ ] `make benchmark-fast` and `make benchmark-x9` (or `make gate` for model changes) show no accuracy, syntax, or latency regressions
- [ ] `make check-leakage` passes (`0 overlaps` + valid `eval/suite_manifest.json`) if any training data or eval suite was modified
- [ ] No real secrets, credentials, or large checkpoint/dataset blobs are committed (check `git status`)
- [ ] All docs and specs (`README.md`, `BENCHMARKS.md`, `website/index.html`, `docs/ARCHITECTURE.md`, `AGENTS.md`) updated if CLI flags, model generation, or benchmark results changed

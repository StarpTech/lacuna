# Usage, Installation & Integrations

## Installation

### 1. Prebuilt Standalone Binary Installer (macOS & Linux — Zero Python)
Installs the native `lacuna` binary (`~21 MB`, `~220 ms` cached cold start and `~66 MB` peak RAM on Apple M5 Pro) into `~/.local/bin` and downloads the `136.5 MB` v4 QAT INT8 ONNX model bundle from Hugging Face ([`leverage-computer/lacuna`](https://huggingface.co/leverage-computer/lacuna), pinned `v4` revision) into `~/.cache/lacuna/v4_onnx` with SHA-256 verification:
```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
```
Supported prebuilt binary targets: macOS Apple Silicon (`aarch64-apple-darwin`), Linux `x86_64` (`x86_64-unknown-linux-gnu`), Linux `arm64` (`aarch64-unknown-linux-gnu`). On Intel Macs (`x86_64-apple-darwin`), use the zero-PyTorch Python CLI or Docker below.

Common installer flags:
```bash
# Pin an exact release tag and install system-wide
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
  sh -s -- --version v1.0.3 --install-dir /usr/local/bin

# Install binary only (manage model weights separately via LACUNA_MODEL_DIR)
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
  sh -s -- --no-model

# Uninstall binary and cached model weights (add --keep-model to preserve weights)
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | \
  sh -s -- --uninstall
```

### 2. Local Checkout (Zero PyTorch — macOS, Linux, Windows CPU)
Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/). Core runtime dependencies are only **~35 MB** (`onnxruntime`, Rust `tokenizers`, `numpy`, `huggingface-hub`):
```bash
git clone https://github.com/leverage-computer/lacuna.git && cd lacuna
make install
```

### 3. Build Standalone Native Rust CLI From Source (`~220 ms` Cached Cold Start on Apple M5 Pro, Zero Python)
Requires Rust (`cargo`). Compiles the self-contained **21 MB** binary (`rust-cli/target/release/lacuna`) with statically linked ONNX Runtime, zero-copy `mmap` `.ort` + binary `LTOK` tokenizer cache, parallel multi-chunk scanning, and pure-Rust Linear-Chain CRF Viterbi decoding:
```bash
make build-rust
echo 'smtp.login(user, "hunter2") # dev' | rust-cli/target/release/lacuna --redact
```

### 4. Python CLI (`uv tool` / `pipx`)
Install directly from GitHub today (works on macOS Apple Silicon & Intel, Linux, and Windows CPU):
```bash
uv tool install git+https://github.com/leverage-computer/lacuna.git
# or: pipx install git+https://github.com/leverage-computer/lacuna.git

# Pre-download the ~136.5 MB QAT INT8 ONNX model once for offline / CI use
lacuna download
```
Once published to PyPI (see [PUBLISHING.md](../PUBLISHING.md)), the PyPI distribution name is **`lacuna-scanner`** (the `lacuna` name on PyPI belongs to an unrelated package):
```bash
uv tool install lacuna-scanner        # or: pipx install lacuna-scanner
```

### 5. Homebrew *(macOS & Linux — see [Formula/lacuna.rb](../Formula/lacuna.rb))*
```bash
brew install leverage-computer/tap/lacuna
```

### 6. Docker (Zero Local Python, Hardened Non-Root CPU Container)
```bash
docker build -t lacuna:latest .

# Fail-fast check mode (exits 1 on secret)
echo 'DATABASE_URL=postgres://admin:Sup3rS3cret!9@db.prod.io:5432/app' | docker run --rm -i lacuna:latest

# Pipeable redaction mode (exits 0, outputs redacted text)
echo 'DATABASE_URL=postgres://admin:Sup3rS3cret!9@db.prod.io:5432/app' | docker run --rm -i lacuna:latest --redact
```

### 7. Git `pre-commit` Hook
Add Lacuna to any repository's `.pre-commit-config.yaml` (backed by [.pre-commit-hooks.yaml](../.pre-commit-hooks.yaml)):
```yaml
repos:
  - repo: https://github.com/leverage-computer/lacuna
    rev: v1.0.3
    hooks:
      - id: lacuna
```

### 8. Full Apple Silicon Training Setup (Optional)
Includes PyTorch MPS + Apple MLX for local adversarial red-teaming, `google/gemma-4-E2B-it` distillation, and LwF-QAT retraining:
```bash
make install-train
```

---

## CLI Reference

Both `lacuna` (Python) and `lacuna` (native Rust) support the same Unix-pipeable flags and exit codes:

| Command | Behavior | Exit Code |
| :--- | :--- | :---: |
| `echo '...' \| lacuna` | **Default fail-fast check:** exits immediately if any secret is found (SHA-256 alert to `stderr`, empty `stdout`). Passes clean text to `stdout`. | `0` clean / `1` secret found |
| `lacuna -q file1.py file2.env` | **Quiet fail-fast file check** (CI / pre-commit): stops on the first secret across files without printing clean file contents. | `0` clean / `1` secret found |
| `cat huge.log \| lacuna --redact` | **Pipeable redaction (`-r`):** automatically uses overlapping sliding windows on large files (`>512` tokens) and prints surgically redacted text (`<REDACTED_LABEL_N>`) to `stdout`. | `0` |
| `echo '...' \| lacuna -r --json` | **Structured JSON output:** returns `action`, `sanitized_text`, `latency_ms`, and SHA-256 `findings` (never raw secrets). | `0` (or `1` if blocked without `-r`) |
| `lacuna -t "inline text" -r` | Scan an inline string directly instead of stdin/files. | `0` |
| `lacuna --onnx-file model.onnx` | Use exact FP32 ONNX weights (`538.5 MB`) instead of default `136.5 MB` QAT INT8. | `0` / `1` |
| `lacuna --backend torch --device mps` | Use optional PyTorch GPU/MPS backend (requires `lacuna-scanner[torch]`). | `0` / `1` |
| `lacuna download` | Pre-download SHA-256-verified ONNX + CRF bundle from Hugging Face (`leverage-computer/lacuna`, pinned `v4` revision; pass `--variant fp32` for exact FP32 weights) into `~/.cache/lacuna/v4_onnx`. | `0` |
| `lacuna benchmark --suites fast --compare betterleaks,gitleaks` | Run reproducible benchmarks against static scanners. | `0` |

### Environment Variables
* `LACUNA_MODEL_DIR` — Custom path to an ONNX + CRF model bundle directory.
* `LACUNA_ONNX_FILE` — Override ONNX filename (`model_int8.onnx` or `model.onnx`).
* `LACUNA_HF_REPO` / `LACUNA_HF_REVISION` — Hugging Face Hub repo & pinned revision SHA for auto-download.

---

## Python Library (In-Process ~4–10 ms on Apple M5 Pro, ~9–13 ms on 2-vCPU Linux + Reversible Vault)

For tight AI agent loops — especially on smaller 2-vCPU containers where cold CLI startup takes ~1.7 s — keep one `Lacuna` instance warm in memory to avoid reloading ONNX Runtime and the tokenizer on every prompt:

```python
from lacuna import Lacuna, PolicyConfig, ActionMode

shield = Lacuna()  # Zero-PyTorch QAT INT8 ONNX + Char-CNN + NumPy CRF (~136.5 MB)

# 1. Surgical reversible redaction
original = 'DATABASE_URL="postgresql://alice:p%40ssword@db.internal/app"'
decision = shield.redact(original)

print(decision.sanitized_text)
# -> DATABASE_URL="<REDACTED_DB_CONNECTION_URI_1>"

# Restore original secrets locally after the LLM responds:
restored = decision.vault.restore(decision.sanitized_text)
assert restored == original

# 2. Hard block or passive SHA-256 audit
blocked = shield.scan(original, PolicyConfig(mode=ActionMode.BLOCK))
assert blocked.action == "block"
```

---

## Runtime Cache & Environment Variables

On first load, Lacuna automatically writes a pre-optimized FlatBuffers `.ort` graph and a shared binary BPE table (`LTOK` v1) to `~/.cache/lacuna/runtime_cache/` (auto-pruned to the 4 newest entries per type), cutting CLI cold start to **~190–220 ms** on Apple M5 Pro (`~0.5 ms` tokenizer load).

| Variable | Effect |
| :--- | :--- |
| `LACUNA_MODEL_DIR` | Override the model bundle directory (`v4_onnx`). |
| `LACUNA_CACHE_DIR` | Override the derived runtime cache directory (default: `${XDG_CACHE_HOME:-~/.cache}/lacuna/runtime_cache`). |
| `LACUNA_NO_CACHE=1` | Disable derived `.ort` / `LTOK` runtime caching and load `model_int8.onnx` + `tokenizer.json` directly. |
| `LACUNA_TIMING=1` | Print cold-load phase timings to `stderr` (native Rust CLI). |

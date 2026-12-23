# Publishing & Release Checklist

This checklist covers publishing new Lacuna model bundles and CLI releases across GitHub Releases, Hugging Face Hub, PyPI, Homebrew, and GHCR. See [AGENTS.md](AGENTS.md) for the immutable `model-v<N>` + `vX.Y.Z` versioning protocol.

---

## Step 1: Upload Model Weights to Hugging Face Hub (~136 MB INT8 + optional FP32)

We keep large model weights out of Git and PyPI. Your ready-to-upload bundle is already generated in `checkpoints/v2_onnx/` (complete with `model_int8.onnx`, `crf_params.npz`, `crf_params.json`, minified `tokenizer.json`, `config.json` SHA-256 manifest, and Model Card `README.md`):

```bash
# 1. Authenticate locally (one time)
hf auth login

# 2. Create a public Apache-2.0 model repo and upload the bundle
hf repo create leverage-computer/lacuna-v2 --type model
hf upload leverage-computer/lacuna-v2 checkpoints/v2_onnx .
```

After uploading, copy the exact commit SHA from Hugging Face Hub and pin it in [src/lacuna/onnx_crf_engine.py](src/lacuna/onnx_crf_engine.py):
```python
DEFAULT_HF_REPO = "leverage-computer/lacuna-v2"
DEFAULT_HF_REVISION = "<exact-40-char-commit-sha>"
```

---

## Step 2: Publish macOS & Linux Binaries via GitHub Actions Release

1. Update the default `REPO` constant at the top of [install.sh](install.sh) (and `leverage-computer` in [README.md](README.md)) to your real `owner/repo`.
2. In your GitHub repository **Settings → Secrets and variables → Actions → Variables**, optionally set:
   * `HF_MODEL_REPO` = `leverage-computer/lacuna-v2` (so [.github/workflows/release.yml](.github/workflows/release.yml) automatically verifies & attaches `lacuna-model-v2.tar.gz` to every GitHub Release for one-command `install.sh` installs).
   * `HF_MODEL_REVISION` = `<exact-40-char-commit-sha>` (optional pinned revision; defaults to `main`).
   * `ENABLE_PYPI_PUBLISH` = `true` (optional; enables the PyPI Trusted Publishing job in the same workflow).
3. Push a version tag to build all 3 binaries (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`), generate `checksums.txt`, and publish the GitHub Release automatically:

```bash
git tag v1.0.1 && git push origin v1.0.1
```

Users on macOS and Linux can then install directly with:
```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
```

---

## Step 3: Build & Publish Python Package to PyPI (Optional)

> The name `lacuna` on PyPI belongs to an unrelated project. Choose a free package name in `pyproject.toml` before you publish. Until then, users install from this repository.

Our PyPI package is tiny (~57 KB wheel) with **zero PyTorch dependencies** (`onnxruntime` + `tokenizers` + `numpy` + `huggingface-hub`):

```bash
# Build wheel + sdist cleanly into dist/
make build-dist

# Option A: Publish directly with uv (requires PyPI API token)
uv publish

# Option B: Set Actions variable ENABLE_PYPI_PUBLISH=true and push a v* tag
```

Until then, anyone can install with `uv`:
```bash
uv tool install --python 3.12 git+https://github.com/leverage-computer/lacuna
echo 'smtp.login(user, "hunter2") # dev' | lacuna --redact
```

---

## Step 4: Publish Homebrew Tap (Optional, macOS & Linux)

1. Compute the SHA-256 of the PyPI `.tar.gz` sdist:
   ```bash
   shasum -a 256 dist/lacuna-1.0.1.tar.gz
   ```
2. Update `url`, `sha256`, and `homepage` in [Formula/lacuna.rb](Formula/lacuna.rb).
3. Copy `Formula/lacuna.rb` into a `github.com/leverage-computer/homebrew-tap` repo so users can install via:
   ```bash
   brew install leverage-computer/tap/lacuna
   ```

---

## Step 5: Publish Docker Image to GHCR (Optional)

```bash
docker build -t ghcr.io/leverage-computer/lacuna:1.0.1 -t ghcr.io/leverage-computer/lacuna:latest .
docker push ghcr.io/leverage-computer/lacuna:1.0.1
docker push ghcr.io/leverage-computer/lacuna:latest
```

---

## Pre-Release Verification Commands (All Local)

```bash
make test             # All 56 unit, syntax-preservation, hard-negative, 20 KB sliding-window & Rust parity tests
make check-leakage    # Verify suite_manifest.json integrity & 0 SHA-256 overlap across all 16 locked eval suites
make benchmark-fast   # Verify live QAT INT8 ONNX accuracy, 100% syntax validity & ~4-10ms latency vs Betterleaks
make build-rust       # Verify standalone 21 MB native Rust CLI compiles cleanly
make build-dist       # Verify wheel + sdist build cleanly into dist/
```

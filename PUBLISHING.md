# Publishing & Release Checklist

This checklist covers publishing new Lacuna model bundles and CLI releases across GitHub Releases, Hugging Face Hub, PyPI, Homebrew, and GHCR. See [AGENTS.md](AGENTS.md) for the immutable `model-v<N>` + `vX.Y.Z` versioning protocol.

---

## Step 1: Upload Model Weights to Hugging Face Hub (`leverage-computer/lacuna`)

We keep large model weights out of Git and PyPI. Model weights are hosted on **[`leverage-computer/lacuna`](https://huggingface.co/leverage-computer/lacuna)** with immutable `v<N>` tags and pinned commit SHAs (complete with `model_int8.onnx`, optional FP32 `model.onnx`, `model_bf16.safetensors`, `crf_params.{npz,json}`, minified `tokenizer.json`, `config.json`, `checksums.txt`, and Model Card `README.md`):

```bash
# 1. Authenticate locally (one time)
hf auth login

# 2. Upload the promoted bundle and tag immutably (see AGENTS.md Step 1 for checksums.txt staging)
hf upload leverage-computer/lacuna checkpoints/v9_onnx .
```

After uploading, tag `v<N>` on Hugging Face and pin the exact 40-char commit SHA in [install.sh](install.sh) (`DEFAULT_HF_REV`, `DEFAULT_MODEL_INT8_SHA256`) and [src/lacuna/onnx_crf_engine.py](src/lacuna/onnx_crf_engine.py):
```python
DEFAULT_HF_REPO = os.environ.get("LACUNA_HF_REPO", "leverage-computer/lacuna")
DEFAULT_HF_REVISION = os.environ.get("LACUNA_HF_REVISION", "17e755a3c32bfcd91415d17cbf02279afaa4c1f6")
```

---

## Step 2: Publish Linux & macOS Binaries via GitHub Releases

1. Update the default `REPO` constant at the top of [install.sh](install.sh) (and `leverage-computer` in [README.md](README.md)) to your real `owner/repo`.
2. In your GitHub repository **Settings → Secrets and variables → Actions → Variables**, optionally set:
   * `HF_MODEL_REPO` = `leverage-computer/lacuna` (optional; only needed if you also want [.github/workflows/release.yml](.github/workflows/release.yml) to mirror a `.tar.gz` bundle onto GitHub Releases alongside Hugging Face).
   * `HF_MODEL_REVISION` = `17e755a3c32bfcd91415d17cbf02279afaa4c1f6` (optional pinned revision; defaults to `main`).
   * `ENABLE_PYPI_PUBLISH` = `true` (optional; enables the PyPI Trusted Publishing job in the same workflow).
3. Push a version tag to build the Linux binaries (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`) on GitHub Actions, generate `checksums.txt`, and publish the GitHub Release automatically:

```bash
git tag v1.3.0 && git push origin v1.3.0
```

4. Build and attach the macOS Apple Silicon (`aarch64-apple-darwin`) binary locally (macOS builds & tests run locally rather than on GitHub Actions runners):

```bash
make build-rust
TMP_MAC="$(mktemp -d /tmp/lacuna-mac.XXXXXX)"
mkdir -p "$TMP_MAC/stage"
cp rust-cli/target/release/lacuna LICENSE README.md "$TMP_MAC/stage/"
tar -czf "$TMP_MAC/lacuna-v1.3.0-aarch64-apple-darwin.tar.gz" -C "$TMP_MAC/stage" .
gh release download v1.3.0 -R leverage-computer/lacuna -p 'checksums.txt' -D "$TMP_MAC"
(cd "$TMP_MAC" && shasum -a 256 lacuna-v1.3.0-aarch64-apple-darwin.tar.gz >> checksums.txt && sort -k2 -u checksums.txt -o checksums.txt)
gh release upload v1.3.0 "$TMP_MAC/lacuna-v1.3.0-aarch64-apple-darwin.tar.gz" "$TMP_MAC/checksums.txt" -R leverage-computer/lacuna --clobber
rm -rf "$TMP_MAC"
```

Users on macOS and Linux can then install directly with:
```bash
curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
```

---

## Step 3: Build & Publish Python Package to PyPI (`lacuna-scanner`, Optional)

Our PyPI package (`lacuna-scanner`, installing the `lacuna` CLI and Python `lacuna` module — the `lacuna` PyPI name is taken by an unrelated project) is tiny (~57 KB wheel) with **zero PyTorch dependencies** (`onnxruntime` + `tokenizers` + `numpy` + `huggingface-hub`):

```bash
# Build wheel + sdist cleanly into dist/
make build-dist

# Option A: Publish directly with uv (requires PyPI API token)
uv publish

# Option B: Set Actions variable ENABLE_PYPI_PUBLISH=true and push a v* tag
```

Once published, anyone can install via Python tooling:
```bash
uv tool install lacuna-scanner
echo 'smtp.login(user, "hunter2") # dev' | lacuna --redact
```

---

## Step 4: Publish Homebrew Tap (Optional, macOS & Linux)

1. Compute the SHA-256 of the PyPI `.tar.gz` sdist:
   ```bash
   shasum -a 256 dist/lacuna_scanner-1.3.0.tar.gz
   ```
2. Update `url`, `sha256`, and `homepage` in [Formula/lacuna.rb](Formula/lacuna.rb).
3. Copy `Formula/lacuna.rb` into a `github.com/leverage-computer/homebrew-tap` repo so users can install via:
   ```bash
   brew install leverage-computer/tap/lacuna
   ```

---

## Step 5: Publish Docker Image to GHCR (Optional)

```bash
docker build -t ghcr.io/leverage-computer/lacuna:1.3.0 -t ghcr.io/leverage-computer/lacuna:latest .
docker push ghcr.io/leverage-computer/lacuna:1.3.0
docker push ghcr.io/leverage-computer/lacuna:latest
```

---

## Pre-Release Verification Commands (All Local)

```bash
make test             # All 159 zero-xfail unit, syntax-preservation, hard-negative, invariance, contrastive-pair, Bash context, FP32/INT8 & per-tensor cross-CPU parity, clean-codebase, 20 KB sliding-window, gate, installer & Rust parity tests
make check-leakage    # Verify suite_manifest.json integrity & 0 SHA-256 overlap across all 18 locked eval suites
make gate             # Verify automated retain/drop regression gate passes against eval/v9_baseline_audit.json
make benchmark-fast   # Verify live QAT INT8 ONNX accuracy, 100% syntax validity & ~6-15ms latency vs Betterleaks
make build-rust       # Verify standalone 21 MB native Rust CLI compiles cleanly
make build-dist       # Verify wheel + sdist build cleanly into dist/
```

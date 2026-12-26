export PATH := $(HOME)/.local/bin:$(HOME)/.bun/bin:/opt/homebrew/bin:$(PATH)
.PHONY: install install-train export-onnx build-rust build-dist test test-rust test-plugins test-syntax benchmark-fast benchmark-agent benchmark-syntax benchmark-blind benchmark-x9 benchmark-x10 benchmark-x11 benchmark-x12 benchmark-x13 benchmark-x14 benchmark-x15 benchmark gate gate-run check-leakage docker-build

PYTHON := .venv/bin/python
LACUNA := .venv/bin/lacuna

# Ultra-slim zero-PyTorch install (~35 MB dependencies: onnxruntime + tokenizers + numpy)
install:
	uv venv --python 3.12
	uv pip install --python $(PYTHON) -e ".[dev]"

# Full Mac Apple Silicon install including PyTorch, MLX red-teaming & iterative training dependencies
install-train:
	uv sync --extra train --extra dev

# Export promoted PyTorch checkpoint to ~308 MB INT8 ONNX + CRF + Byte-Boundary bundle
export-onnx:
	PYTHONPATH=src $(PYTHON) -u src/lacuna/export_crf_onnx.py

# Build standalone ~21 MB native Rust CLI binary (rust-cli/target/release/lacuna)
build-rust:
	cd rust-cli && cargo build --release

# Build PyPI wheel + sdist locally into dist/ (does not publish)
build-dist:
	rm -rf dist/
	uv build

test:
	PYTHONPATH=src:. .venv/bin/pytest -v tests/

test-rust:
	cd rust-cli && cargo test

test-plugins:
	cd plugins/claude-code && bun test --preload ./tests/bun_preload.ts ./tests/lacuna.test.ts
	cd plugins/opencode && bun test

test-syntax:
	PYTHONPATH=src:. .venv/bin/pytest -v tests/test_syntax_preservation.py tests/test_adversarial_and_fp_hardening.py

benchmark-fast:
	$(LACUNA) benchmark --suites fast --compare betterleaks,gitleaks

benchmark-agent:
	$(LACUNA) benchmark --suites agent

benchmark-syntax:
	$(LACUNA) benchmark --suites syntax --compare betterleaks,gitleaks

benchmark-blind:
	$(LACUNA) benchmark --suites blind

benchmark-x9:
	$(LACUNA) benchmark --suites x9

benchmark-x10:
	$(LACUNA) benchmark --suites x10 --compare betterleaks,gitleaks

benchmark-x11:
	$(LACUNA) benchmark --suites x11

benchmark-x12:
	$(LACUNA) benchmark --suites x12

benchmark-x13:
	$(LACUNA) benchmark --suites x13

benchmark-x14:
	$(LACUNA) benchmark --suites x14

benchmark-x15:
	$(LACUNA) benchmark --suites x15

benchmark:
	$(LACUNA) benchmark --suites all --compare betterleaks,gitleaks --json-out eval/latest_benchmark.json

# Compare eval/latest_benchmark.json against promoted baseline (eval/v12_baseline_audit.json)
gate:
	PYTHONPATH=src:. $(PYTHON) -m eval.regression_gate --baseline eval/v12_baseline_audit.json --candidate eval/latest_benchmark.json

# Run full 23-suite benchmark on the active checkpoint and gate it against promoted baseline
gate-run:
	PYTHONPATH=src:. $(PYTHON) -m eval.regression_gate --baseline eval/v12_baseline_audit.json --run

check-leakage:
	$(LACUNA) benchmark --check-leakage

docker-build:
	docker build -t lacuna:latest .

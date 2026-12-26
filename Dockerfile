# Ultra-slim, zero-PyTorch CPU CLI container for Lacuna (~308 MB INT8 ONNX mmBERT-base model, zero open ports)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LACUNA_MODEL_DIR=/app/checkpoints/v12_onnx \
    LACUNA_ONNX_FILE=model_int8.onnx

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/lacuna ./src/lacuna
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Copy ONLY the 308.1 MB QAT INT8 ONNX model + CRF params + minified Rust tokenizer
COPY checkpoints/v12_onnx/model_int8.onnx \
     checkpoints/v12_onnx/crf_params.npz \
     checkpoints/v12_onnx/crf_params.json \
     checkpoints/v12_onnx/tokenizer.json \
     checkpoints/v12_onnx/config.json \
     ./checkpoints/v12_onnx/

# Hardened non-root user
RUN useradd --create-home --shell /bin/bash lacuna && \
    chown -R lacuna:lacuna /app
USER lacuna

ENTRYPOINT ["lacuna"]

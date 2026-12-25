#!/bin/sh
# Lacuna standalone native binary installer for macOS & Linux.
#
# Quick install:
#   curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh
#
# Quick uninstall:
#   curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh -s -- --uninstall
#
# Options (CLI flags or environment variables):
#   --repo <owner/repo>       GitHub repo hosting releases      (env: LACUNA_REPO)
#   --version <vX.Y.Z|latest> Release tag to install            (env: LACUNA_VERSION, default: latest)
#   --install-dir <dir>       Binary install directory          (env: LACUNA_INSTALL_DIR, default: ~/.local/bin)
#   --model-dir <dir>         ONNX model cache directory        (env: LACUNA_MODEL_DIR, default: ~/.cache/lacuna/v8_onnx)
#   --hf-repo <org/repo>      Hugging Face model repo           (env: LACUNA_HF_REPO, default: leverage-computer/lacuna)
#   --hf-rev <rev>            Pinned Hugging Face revision/tag  (env: LACUNA_HF_REVISION, default: v8 pinned SHA)
#   --no-model                Install binary only (skip ~308 MB model download)
#   --force-model             Re-download model weights even if already cached
#   --uninstall               Remove installed binary and cached model bundle
#   --keep-model              With --uninstall, keep cached model weights on disk
#   --local-dist <dir>        Install from a local release directory (offline / CI verification)
#   -h, --help                Show this help

set -eu

REPO="${LACUNA_REPO:-leverage-computer/lacuna}"
VERSION="${LACUNA_VERSION:-latest}"
MODEL_TAG="${LACUNA_MODEL_TAG:-model-v8}"
INSTALL_DIR="${LACUNA_INSTALL_DIR:-${HOME}/.local/bin}"
XDG_CACHE_BASE="${XDG_CACHE_HOME:-${HOME}/.cache}"
MODEL_DIR="${LACUNA_MODEL_DIR:-${XDG_CACHE_BASE}/lacuna/v8_onnx}"
DEFAULT_HF_REPO="leverage-computer/lacuna"
DEFAULT_HF_REV="ba0235d82833b3745834cd544a99ca4f11fecf90"
DEFAULT_MODEL_INT8_SHA256="f02244c7981debfb81a29934af87cd7559db08d83e2802caf0b36e6303810f96"
HF_REPO="${LACUNA_HF_REPO:-${DEFAULT_HF_REPO}}"
HF_REV="${LACUNA_HF_REVISION:-${DEFAULT_HF_REV}}"
INSTALL_MODEL="1"
FORCE_MODEL="0"
UNINSTALL="0"
KEEP_MODEL="0"
LOCAL_DIST=""
MODEL_ARCHIVE="lacuna-model-v8.tar.gz"

usage() {
    cat <<'EOF'
Lacuna standalone native binary installer for macOS & Linux.

Quick install:
  curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh

Quick uninstall:
  curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh -s -- --uninstall

Options (CLI flags or environment variables):
  --repo <owner/repo>       GitHub repo hosting releases      (env: LACUNA_REPO)
  --version <vX.Y.Z|latest> Release tag to install            (env: LACUNA_VERSION, default: latest)
  --install-dir <dir>       Binary install directory          (env: LACUNA_INSTALL_DIR, default: ~/.local/bin)
  --model-dir <dir>         ONNX model cache directory        (env: LACUNA_MODEL_DIR, default: ~/.cache/lacuna/v8_onnx)
  --hf-repo <org/repo>      Hugging Face model repo           (env: LACUNA_HF_REPO, default: leverage-computer/lacuna)
  --hf-rev <rev>            Pinned Hugging Face revision/tag  (env: LACUNA_HF_REVISION, default: v8 pinned SHA)
  --no-model                Install binary only (skip ~308 MB model download)
  --force-model             Re-download model weights even if already cached
  --uninstall               Remove installed binary and cached model bundle
  --keep-model              With --uninstall, keep cached model weights on disk
  --local-dist <dir>        Install from a local release directory (offline / CI verification)
  -h, --help                Show this help
EOF
}

log() {
    printf '[lacuna] %s\n' "$*"
}

err() {
    printf '[lacuna] Error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "Required command not found: $1"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --repo)        [ $# -ge 2 ] || err "--repo requires a value"; REPO="$2"; shift 2 ;;
        --version)     [ $# -ge 2 ] || err "--version requires a value"; VERSION="$2"; shift 2 ;;
        --model-tag)   [ $# -ge 2 ] || err "--model-tag requires a value"; MODEL_TAG="$2"; shift 2 ;;
        --install-dir) [ $# -ge 2 ] || err "--install-dir requires a value"; INSTALL_DIR="$2"; shift 2 ;;
        --model-dir)   [ $# -ge 2 ] || err "--model-dir requires a value"; MODEL_DIR="$2"; shift 2 ;;
        --hf-repo)     [ $# -ge 2 ] || err "--hf-repo requires a value"; HF_REPO="$2"; shift 2 ;;
        --hf-rev)      [ $# -ge 2 ] || err "--hf-rev requires a value"; HF_REV="$2"; shift 2 ;;
        --no-model)    INSTALL_MODEL="0"; shift ;;
        --force-model) FORCE_MODEL="1"; shift ;;
        --uninstall)   UNINSTALL="1"; shift ;;
        --keep-model)  KEEP_MODEL="1"; shift ;;
        --local-dist)  [ $# -ge 2 ] || err "--local-dist requires a value"; LOCAL_DIST="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)             err "Unknown option: $1 (run with --help for usage)" ;;
    esac
done

uninstall_lacuna() {
    removed="0"
    bin_path="${INSTALL_DIR}/lacuna"
    if [ -e "$bin_path" ] || [ -L "$bin_path" ]; then
        rm -f "$bin_path"
        log "Removed binary -> ${bin_path}"
        removed="1"
    else
        log "Binary not found at ${bin_path} (already removed)."
    fi

    if [ "$KEEP_MODEL" = "1" ]; then
        log "Keeping cached model bundle at ${MODEL_DIR} (--keep-model)."
    else
        case "$MODEL_DIR" in
            ""|"/"|"$HOME"|"$XDG_CACHE_BASE")
                err "Refusing to remove unsafe model directory: ${MODEL_DIR}"
                ;;
        esac
        if [ -d "$MODEL_DIR" ]; then
            rm -rf "$MODEL_DIR"
            log "Removed model bundle -> ${MODEL_DIR}"
            removed="1"
        else
            log "Model bundle not found at ${MODEL_DIR} (already removed)."
        fi
        parent_cache="${XDG_CACHE_BASE}/lacuna"
        if [ -d "$parent_cache" ]; then
            rmdir "$parent_cache" 2>/dev/null || true
        fi
    fi

    if [ "$removed" = "1" ]; then
        log "Lacuna uninstalled."
    else
        log "Nothing to remove."
    fi
    exit 0
}

if [ "$UNINSTALL" = "1" ]; then
    uninstall_lacuna
fi

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Darwin) os_part="apple-darwin" ;;
        Linux)  os_part="unknown-linux-gnu" ;;
        *)      err "Unsupported operating system: ${os} (supported: macOS, Linux)" ;;
    esac

    case "$arch" in
        arm64|aarch64)  arch_part="aarch64" ;;
        x86_64|amd64)
            if [ "$os" = "Darwin" ]; then
                err 'Prebuilt Intel macOS (x86_64-apple-darwin) binaries are not published by ORT 1.31. Use Docker or install the zero-PyTorch Python CLI from GitHub: uv tool install git+https://github.com/leverage-computer/lacuna.git'
            fi
            arch_part="x86_64"
            ;;
        *)              err "Unsupported CPU architecture: ${arch} (supported: arm64/aarch64 on macOS/Linux, x86_64 on Linux)" ;;
    esac

    printf '%s-%s' "$arch_part" "$os_part"
}

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        err "Neither sha256sum nor shasum found for checksum verification."
    fi
}

verify_checksum() {
    checksums_file="$1"
    asset_name="$2"
    asset_path="$3"

    expected="$(awk -v f="$asset_name" '$2 == f || $2 == ("*" f) {print $1; exit}' "$checksums_file")"
    if [ -z "$expected" ]; then
        log "Warning: ${asset_name} not listed in checksums.txt — skipping checksum verification."
        return 0
    fi
    actual="$(sha256_file "$asset_path")"
    if [ "$actual" != "$expected" ]; then
        err "SHA-256 mismatch for ${asset_name}! expected=${expected} actual=${actual}"
    fi
    log "Verified SHA-256 for ${asset_name}"
}

fetch_file() {
    url="$1"
    dest="$2"
    curl -fsSL --retry 3 --retry-delay 2 "$url" -o "$dest"
}

fetch_with_progress() {
    url="$1"
    dest="$2"
    if [ -t 2 ]; then
        curl -fL --progress-bar --retry 3 --retry-delay 2 "$url" -o "$dest"
    else
        curl -fsSL --retry 3 --retry-delay 2 "$url" -o "$dest"
    fi
}

url_exists() {
    curl -fsSL --range 0-0 -o /dev/null "$1" 2>/dev/null
}

resolve_latest_tag() {
    # Resolve latest tag via HTTP redirect (avoids unauthenticated GitHub API rate limits)
    latest_url="https://github.com/${REPO}/releases/latest"
    final_url="$(curl -fsSL -o /dev/null -w '%{url_effective}' "$latest_url")" \
        || err "Could not resolve latest release from ${latest_url}. Set --repo <owner/repo> or --version <vX.Y.Z>."
    tag="$(printf '%s' "$final_url" | sed 's#.*/tag/##')"
    if [ -z "$tag" ] || [ "$tag" = "$final_url" ]; then
        err "No GitHub Release found at ${latest_url}. Publish a v* tag first or pass --version."
    fi
    printf '%s' "$tag"
}

need_cmd tar
if [ -z "$LOCAL_DIST" ]; then
    need_cmd curl
    case "$REPO" in
        *\<*|*\>*)
            err "Repository placeholder '${REPO}' is not configured yet. Pass --repo <owner/repo> or update REPO in install.sh."
            ;;
    esac
fi

TARGET="$(detect_target)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lacuna-install.XXXXXX")"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

if [ -n "$LOCAL_DIST" ]; then
    [ -d "$LOCAL_DIST" ] || err "Local dist directory not found: ${LOCAL_DIST}"
    if [ "$VERSION" = "latest" ]; then
        first_tar="$(find "$LOCAL_DIST" -maxdepth 1 -name "lacuna-*-${TARGET}.tar.gz" | head -n 1)"
        [ -n "$first_tar" ] || err "No archive matching lacuna-*-${TARGET}.tar.gz in ${LOCAL_DIST}"
        ARCHIVE_NAME="$(basename "$first_tar")"
    else
        ARCHIVE_NAME="lacuna-${VERSION}-${TARGET}.tar.gz"
    fi
    log "Installing from local dist (${ARCHIVE_NAME})..."
    cp "${LOCAL_DIST}/${ARCHIVE_NAME}" "${TMP_DIR}/${ARCHIVE_NAME}"
    if [ -f "${LOCAL_DIST}/checksums.txt" ]; then
        cp "${LOCAL_DIST}/checksums.txt" "${TMP_DIR}/checksums.txt"
        verify_checksum "${TMP_DIR}/checksums.txt" "$ARCHIVE_NAME" "${TMP_DIR}/${ARCHIVE_NAME}"
    fi
else
    if [ "$VERSION" = "latest" ]; then
        log "Resolving latest release for ${REPO}..."
        VERSION="$(resolve_latest_tag)"
    fi
    ARCHIVE_NAME="lacuna-${VERSION}-${TARGET}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

    log "Downloading ${ARCHIVE_NAME} (${TARGET})..."
    fetch_with_progress "${BASE_URL}/${ARCHIVE_NAME}" "${TMP_DIR}/${ARCHIVE_NAME}" \
        || err "Failed to download ${BASE_URL}/${ARCHIVE_NAME}"

    if fetch_file "${BASE_URL}/checksums.txt" "${TMP_DIR}/checksums.txt" 2>/dev/null; then
        verify_checksum "${TMP_DIR}/checksums.txt" "$ARCHIVE_NAME" "${TMP_DIR}/${ARCHIVE_NAME}"
    fi
fi

mkdir -p "${TMP_DIR}/extract"
tar -xzf "${TMP_DIR}/${ARCHIVE_NAME}" -C "${TMP_DIR}/extract"

BIN_SRC=""
if [ -f "${TMP_DIR}/extract/lacuna" ]; then
    BIN_SRC="${TMP_DIR}/extract/lacuna"
else
    BIN_SRC="$(find "${TMP_DIR}/extract" -maxdepth 2 -type f -name 'lacuna' | head -n 1)"
fi
[ -n "$BIN_SRC" ] || err "Archive ${ARCHIVE_NAME} did not contain a 'lacuna' binary."

mkdir -p "$INSTALL_DIR"
cp "$BIN_SRC" "${INSTALL_DIR}/lacuna.tmp"
chmod 755 "${INSTALL_DIR}/lacuna.tmp"
mv -f "${INSTALL_DIR}/lacuna.tmp" "${INSTALL_DIR}/lacuna"
log "Installed binary -> ${INSTALL_DIR}/lacuna"

# Install v8 outlier-safe QAT INT8 ONNX model bundle (~308 MB, mmBERT-base) from Hugging Face Hub unless --no-model was passed
if [ "$INSTALL_MODEL" = "1" ]; then
    if [ "$FORCE_MODEL" != "1" ] && [ -f "${MODEL_DIR}/model_int8.onnx" ] && [ -f "${MODEL_DIR}/crf_params.json" ] && [ -f "${MODEL_DIR}/tokenizer.json" ]; then
        log "Model bundle already present at ${MODEL_DIR} (skipping download; pass --force-model to refresh)."
    else
        mkdir -p "$MODEL_DIR"
        if [ -n "$LOCAL_DIST" ] && [ -f "${LOCAL_DIST}/${MODEL_ARCHIVE}" ]; then
            log "Installing model bundle from local dist (${MODEL_ARCHIVE})..."
            cp "${LOCAL_DIST}/${MODEL_ARCHIVE}" "${TMP_DIR}/${MODEL_ARCHIVE}"
            if [ -f "${TMP_DIR}/checksums.txt" ]; then
                verify_checksum "${TMP_DIR}/checksums.txt" "$MODEL_ARCHIVE" "${TMP_DIR}/${MODEL_ARCHIVE}"
            fi
            tar -xzf "${TMP_DIR}/${MODEL_ARCHIVE}" -C "$MODEL_DIR"
            log "Installed model bundle -> ${MODEL_DIR}"
        elif [ -z "$LOCAL_DIST" ]; then
            hf_ok="0"
            if [ -n "$HF_REPO" ]; then
                HF_STAGE="${TMP_DIR}/hf-model"
                mkdir -p "$HF_STAGE"
                HF_BASE="https://huggingface.co/${HF_REPO}/resolve/${HF_REV}"
                log "Downloading ${MODEL_TAG} ONNX model bundle (~308 MB) from Hugging Face (${HF_REPO}@${HF_REV})..."
                hf_dl_ok="1"
                for fname in config.json crf_params.json crf_params.npz tokenizer_config.json tokenizer.json model_int8.onnx; do
                    if [ "$fname" = "model_int8.onnx" ] || [ "$fname" = "tokenizer.json" ]; then
                        log "  -> ${fname}"
                        if ! fetch_with_progress "${HF_BASE}/${fname}" "${HF_STAGE}/${fname}"; then
                            hf_dl_ok="0"
                            break
                        fi
                    else
                        if ! fetch_file "${HF_BASE}/${fname}" "${HF_STAGE}/${fname}"; then
                            hf_dl_ok="0"
                            break
                        fi
                    fi
                done

                if [ "$hf_dl_ok" = "1" ]; then
                    if [ "$HF_REPO" = "$DEFAULT_HF_REPO" ] && [ "$HF_REV" = "$DEFAULT_HF_REV" ]; then
                        actual_int8="$(sha256_file "${HF_STAGE}/model_int8.onnx")"
                        if [ "$actual_int8" != "$DEFAULT_MODEL_INT8_SHA256" ]; then
                            err "SHA-256 mismatch for model_int8.onnx! expected=${DEFAULT_MODEL_INT8_SHA256} actual=${actual_int8}"
                        fi
                        log "Verified pinned SHA-256 for model_int8.onnx"
                    fi
                    if fetch_file "${HF_BASE}/checksums.txt" "${HF_STAGE}/checksums.txt" 2>/dev/null; then
                        for fname in config.json crf_params.json crf_params.npz tokenizer_config.json tokenizer.json model_int8.onnx; do
                            verify_checksum "${HF_STAGE}/checksums.txt" "$fname" "${HF_STAGE}/${fname}"
                        done
                    fi
                    for fname in config.json crf_params.json crf_params.npz tokenizer_config.json tokenizer.json model_int8.onnx; do
                        mv -f "${HF_STAGE}/${fname}" "${MODEL_DIR}/${fname}"
                    done
                    log "Installed model bundle -> ${MODEL_DIR}"
                    hf_ok="1"
                else
                    log "Warning: Hugging Face download failed; falling back to GitHub Releases (${MODEL_TAG})..."
                fi
            fi

            if [ "$hf_ok" != "1" ]; then
                MODEL_URL="${BASE_URL}/${MODEL_ARCHIVE}"
                MODEL_BASE_URL="https://github.com/${REPO}/releases/download/${MODEL_TAG}"
                log "Downloading v6 ONNX model bundle (~300 MB) from GitHub Releases..."
                use_release_model="0"
                if [ -f "${TMP_DIR}/checksums.txt" ]; then
                    if awk -v f="$MODEL_ARCHIVE" '$2 == f || $2 == ("*" f) {found=1; exit} END {exit !found}' "${TMP_DIR}/checksums.txt"; then
                        use_release_model="1"
                    fi
                elif url_exists "$MODEL_URL"; then
                    use_release_model="1"
                fi

                if [ "$use_release_model" = "1" ] && fetch_with_progress "$MODEL_URL" "${TMP_DIR}/${MODEL_ARCHIVE}"; then
                    if [ -f "${TMP_DIR}/checksums.txt" ]; then
                        verify_checksum "${TMP_DIR}/checksums.txt" "$MODEL_ARCHIVE" "${TMP_DIR}/${MODEL_ARCHIVE}"
                    fi
                    tar -xzf "${TMP_DIR}/${MODEL_ARCHIVE}" -C "$MODEL_DIR"
                    log "Installed model bundle -> ${MODEL_DIR}"
                elif fetch_with_progress "${MODEL_BASE_URL}/${MODEL_ARCHIVE}" "${TMP_DIR}/${MODEL_ARCHIVE}"; then
                    if fetch_file "${MODEL_BASE_URL}/checksums.txt" "${TMP_DIR}/model_checksums.txt" 2>/dev/null; then
                        verify_checksum "${TMP_DIR}/model_checksums.txt" "$MODEL_ARCHIVE" "${TMP_DIR}/${MODEL_ARCHIVE}"
                    fi
                    tar -xzf "${TMP_DIR}/${MODEL_ARCHIVE}" -C "$MODEL_DIR"
                    log "Installed model bundle -> ${MODEL_DIR}"
                else
                    err "Failed downloading v6 model bundle from Hugging Face (${HF_REPO}@${HF_REV}) or GitHub Releases (${MODEL_TAG})."
                fi
            fi
        fi
    fi
fi

# Verify installed binary runs cleanly
VERSION_OUT="$("${INSTALL_DIR}/lacuna" --version 2>&1)" || err "Installed binary failed --version check."
log "Ready: ${VERSION_OUT}"

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        printf '\nAdd %s to your PATH to run `lacuna` anywhere:\n' "$INSTALL_DIR"
        printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
        ;;
esac

printf '\nTry it now:\n'
printf "  echo 'smtp.login(user, \"hunter2\") # dev' | lacuna --redact\n"

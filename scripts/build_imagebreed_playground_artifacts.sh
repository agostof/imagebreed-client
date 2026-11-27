#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WITH_R_KERNEL=0
SKIP_BUILD=0
NO_INSTALL=0
OUTPUT_DIR=""
USE_VENV=1
VENV_PATH=""
TEMP_VENV=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-r-kernel)
      WITH_R_KERNEL=1
      EXTRA_ARGS+=("--with-r-kernel")
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      EXTRA_ARGS+=("--skip-build")
      shift
      ;;
    --no-install)
      NO_INSTALL=1
      shift
      ;;
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "[imagebreed-playground] ERROR: --output-dir requires a path argument." >&2
        exit 1
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --no-venv)
      USE_VENV=0
      shift
      ;;
    --venv-path)
      if [[ $# -lt 2 ]]; then
        echo "[imagebreed-playground] ERROR: --venv-path requires a path argument." >&2
        exit 1
      fi
      VENV_PATH="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

REQ_FILE="imagebreed-playground/requirements.txt"
DIST_DIR="imagebreed-playground/dist"
if [[ "$WITH_R_KERNEL" -eq 1 ]]; then
  REQ_FILE="imagebreed-playground/requirements-r-kernel.txt"
  DIST_DIR="imagebreed-playground/dist-r"
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  source "$ROOT_DIR/scripts/playground-build-tools.sh"
  missing_tools="$(missing_playground_build_tools)"
  if [[ -n "$missing_tools" ]]; then
    printf '[imagebreed-playground] Local build tools missing or unusable:\n%s\n' "$missing_tools" >&2
    docker_args=("${EXTRA_ARGS[@]}")
    if [[ -n "$OUTPUT_DIR" ]]; then
      docker_args+=(--output-dir "$OUTPUT_DIR")
    fi
    docker_output="${OUTPUT_DIR:-build/imagebreed-playground}"
    docker_output="${docker_output%/}"
    printf 'Add these tools to PATH or run: scripts/build-jupyterlite-container.sh' >&2
    if (( ${#docker_args[@]} )); then
      printf ' %q' "${docker_args[@]}" >&2
    fi
    printf '\nThe Docker build will produce the following outputs:\n' >&2
    printf '  - Static site: %s/%s/\n' "$docker_output" "${DIST_DIR##*/}" >&2
    printf '  - Deployment archive: %s/artifacts/imagebreed-playground-<timestamp>.tar.gz\n' \
      "$docker_output" >&2
    exit 1
  fi
fi

source "$ROOT_DIR/scripts/playground-python.sh"
BUILD_PYTHON="$(find_playground_python)"

if [[ "$USE_VENV" -eq 1 ]]; then
  if [[ -z "$VENV_PATH" ]]; then
    VENV_PATH="$(mktemp -d)"
    TEMP_VENV=1
  fi

  if [[ "$TEMP_VENV" -eq 1 ]]; then
    trap 'rm -rf "$VENV_PATH"' EXIT
  fi

  echo "[imagebreed-playground] Creating build venv at: $VENV_PATH"
  if ! "$BUILD_PYTHON" -m venv "$VENV_PATH"; then
    if ! command -v uv >/dev/null 2>&1; then
      echo '[imagebreed-playground] ERROR: Could not create a build venv. Install Python venv support or uv.' >&2
      exit 1
    fi
    uv venv --allow-existing --seed --python "$BUILD_PYTHON" "$VENV_PATH"
  fi
  BUILD_PYTHON="$VENV_PATH/bin/python"
  "$BUILD_PYTHON" -m pip install --upgrade pip setuptools wheel
fi

echo "[imagebreed-playground] Refreshing generated Lite files before dependency install (--skip-build)"
"$BUILD_PYTHON" scripts/build_imagebreed_playground.py \
  --vendor-mode copy \
  --patch-threadpool \
  --skip-build \
  "${EXTRA_ARGS[@]}"

if [[ "$NO_INSTALL" -eq 0 ]]; then
  echo "[imagebreed-playground] Installing build dependencies from $REQ_FILE"
  if ! "$BUILD_PYTHON" -m pip --version >/dev/null 2>&1 && command -v uv >/dev/null 2>&1; then
    uv pip install --python "$BUILD_PYTHON" -r "$REQ_FILE" build
  else
    "$BUILD_PYTHON" -m pip install -r "$REQ_FILE" build
  fi
else
  echo "[imagebreed-playground] --no-install enabled; skipping dependency installation."
fi

echo "[imagebreed-playground] Building Lite artifacts (vendor copy + threadpool patch)"
"$BUILD_PYTHON" scripts/build_imagebreed_playground.py \
  --vendor-mode copy \
  --patch-threadpool \
  "${EXTRA_ARGS[@]}"

if [[ "$SKIP_BUILD" -eq 1 ]]; then
  echo "[imagebreed-playground] --skip-build enabled; no static artifacts created."
  exit 0
fi

if [[ ! -d "$DIST_DIR" ]]; then
  echo "[imagebreed-playground] ERROR: expected build output directory '$DIST_DIR' was not created." >&2
  exit 1
fi

ARTIFACTS_DIR="imagebreed-playground/artifacts"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -n "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR_ABS="$("$BUILD_PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$OUTPUT_DIR")"
  mkdir -p "$OUTPUT_DIR_ABS/artifacts"
  ARCHIVE="$OUTPUT_DIR_ABS/artifacts/imagebreed-playground-${STAMP}.tar.gz"
else
  mkdir -p "$ARTIFACTS_DIR"
  ARCHIVE="$ARTIFACTS_DIR/imagebreed-playground-${STAMP}.tar.gz"
fi

tar -C "$DIST_DIR" -czf "$ARCHIVE" .

SITE_OUTPUT="$ROOT_DIR/$DIST_DIR"
ARCHIVE_OUTPUT="$ROOT_DIR/$ARCHIVE"
if [[ -n "$OUTPUT_DIR" ]]; then
  DIST_BASENAME="${DIST_DIR##*/}"
  SITE_OUTPUT="$OUTPUT_DIR_ABS/$DIST_BASENAME"
  ARCHIVE_OUTPUT="$ARCHIVE"
  rm -rf "$SITE_OUTPUT"
  cp -a "$DIST_DIR" "$SITE_OUTPUT"
  if [[ "$OUTPUT_DIR_ABS" == /out && -n "${IMAGEBREED_PLAYGROUND_HOST_OUTPUT:-}" ]]; then
    SITE_OUTPUT="$IMAGEBREED_PLAYGROUND_HOST_OUTPUT/$DIST_BASENAME"
    ARCHIVE_OUTPUT="$IMAGEBREED_PLAYGROUND_HOST_OUTPUT/${ARCHIVE#/out/}"
  fi
fi

printf '\n[imagebreed-playground] Build complete. Deployment artifacts:\n'
printf '  - Static site: %s/\n' "$SITE_OUTPUT"
printf '  - Deployment archive: %s\n' "$ARCHIVE_OUTPUT"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WITH_RUNTIME_BUNDLE=0
RUNTIME_OUTPUT_DIR=""
RUNTIME_REQUIREMENTS="imagebreed-playground/pyodide-bundle-packages.txt"
ALLOW_NONPURE=0
STEP_SLEEP_SECONDS="${STEP_SLEEP_SECONDS:-3}"
EXTRA_ARGS=()
HAS_ARTIFACT_OUTPUT_DIR=0
SKIP_BUILD=0

announce_step() {
  local msg="$1"
  echo
  echo "[imagebreed-playground-runtime] >>> $msg"
  sleep "$STEP_SLEEP_SECONDS"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-runtime-bundle)
      WITH_RUNTIME_BUNDLE=1
      shift
      ;;
    --runtime-output-dir)
      if [[ $# -lt 2 ]]; then
        echo "[imagebreed-playground-runtime] ERROR: --runtime-output-dir requires a path argument." >&2
        exit 1
      fi
      RUNTIME_OUTPUT_DIR="$2"
      shift 2
      ;;
    --runtime-requirements)
      if [[ $# -lt 2 ]]; then
        echo "[imagebreed-playground-runtime] ERROR: --runtime-requirements requires a path argument." >&2
        exit 1
      fi
      RUNTIME_REQUIREMENTS="$2"
      shift 2
      ;;
    --runtime-allow-nonpure|--allow-nonpure)
      ALLOW_NONPURE=1
      shift
      ;;
    --step-sleep-seconds)
      if [[ $# -lt 2 ]]; then
        echo "[imagebreed-playground-runtime] ERROR: --step-sleep-seconds requires a numeric value." >&2
        exit 1
      fi
      STEP_SLEEP_SECONDS="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      EXTRA_ARGS+=("$1")
      shift
      ;;
    *)
      if [[ "$1" == "--output-dir" ]]; then
        HAS_ARTIFACT_OUTPUT_DIR=1
      fi
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if ! [[ "$STEP_SLEEP_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "[imagebreed-playground-runtime] ERROR: --step-sleep-seconds must be a non-negative number." >&2
  exit 1
fi

MISSING_BUILD_TOOLS=""
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  source "$ROOT_DIR/scripts/playground-build-tools.sh"
  MISSING_BUILD_TOOLS="$(missing_playground_build_tools)"
fi

build_artifacts() {
  if [[ -z "$MISSING_BUILD_TOOLS" ]]; then
    scripts/build_imagebreed_playground_artifacts.sh "${EXTRA_ARGS[@]}"
  elif command -v docker >/dev/null 2>&1; then
    printf '[imagebreed-playground-runtime] Using Docker because local build tools are missing or unusable:\n%s\n' "$MISSING_BUILD_TOOLS"
    scripts/build-jupyterlite-container.sh "${EXTRA_ARGS[@]}"
  else
    printf '[imagebreed-playground-runtime] Local build tools missing or unusable:\n%s\n' "$MISSING_BUILD_TOOLS" >&2
    return 1
  fi
}

if [[ "$WITH_RUNTIME_BUNDLE" -eq 0 ]]; then
  announce_step "Runtime bundle disabled. Next step: standard Lite artifact build."
  build_artifacts
  exit 0
fi

source "$ROOT_DIR/scripts/playground-python.sh"
RUNTIME_PYTHON="$(find_playground_python)"

if [[ -z "$RUNTIME_OUTPUT_DIR" ]]; then
  RUNTIME_OUTPUT_DIR="$(mktemp -d)"
fi

RUNTIME_OUTPUT_DIR_ABS="$("$RUNTIME_PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$RUNTIME_OUTPUT_DIR")"
RUNTIME_REQ_ABS="$("$RUNTIME_PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$RUNTIME_REQUIREMENTS")"

if [[ "$HAS_ARTIFACT_OUTPUT_DIR" -eq 0 ]]; then
  EXTRA_ARGS+=("--output-dir" "$RUNTIME_OUTPUT_DIR_ABS")
fi

ALLOW_NONPURE_FLAG=()
if [[ "$ALLOW_NONPURE" -eq 1 ]]; then
  ALLOW_NONPURE_FLAG=(--allow-nonpure)
fi

for arg in "${EXTRA_ARGS[@]}"; do
  if [[ "$arg" == "--with-xeus-python" ]]; then
    echo "[imagebreed-playground-runtime] ERROR: --with-xeus-python is not supported with --with-runtime-bundle yet." >&2
    exit 1
  fi
done

TARGET_RUNTIME_DIR="imagebreed-playground/content/pypi-runtime"
TARGET_RUNTIME_DIR_ABS="$("$RUNTIME_PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$TARGET_RUNTIME_DIR")"
JSON_FRAGMENT="$RUNTIME_OUTPUT_DIR_ABS/piplite-runtime-urls.generated.json"
RUNTIME_WHEELS_DIR="$RUNTIME_OUTPUT_DIR_ABS/pypi-runtime"

TMP_RUNTIME_BAK="$(mktemp -d)"
RESTORE_RUNTIME=0
if [[ -d "$TARGET_RUNTIME_DIR_ABS" ]]; then
  RESTORE_RUNTIME=1
  cp -a "$TARGET_RUNTIME_DIR_ABS/." "$TMP_RUNTIME_BAK/"
fi

cleanup() {
  if [[ -d "$TARGET_RUNTIME_DIR_ABS" ]]; then
    rm -rf "$TARGET_RUNTIME_DIR_ABS"
  fi
  if [[ "$RESTORE_RUNTIME" -eq 1 ]]; then
    mkdir -p "$TARGET_RUNTIME_DIR_ABS"
    cp -a "$TMP_RUNTIME_BAK/." "$TARGET_RUNTIME_DIR_ABS/"
  fi
  rm -rf "$TMP_RUNTIME_BAK"
}
trap cleanup EXIT

if ! command -v docker >/dev/null 2>&1; then
  echo "[imagebreed-playground-runtime] ERROR: docker is required for --with-runtime-bundle mode." >&2
  exit 1
fi

announce_step "Next step: build runtime bundle"
if [[ "$ALLOW_NONPURE" -eq 1 ]]; then
  echo "[imagebreed-playground-runtime] Runtime bundle non-pure wheels are allowed (--allow-nonpure)."
fi
scripts/build-pyodide-runtime-container.sh \
  --output-dir "$RUNTIME_OUTPUT_DIR_ABS" \
  --requirements "$RUNTIME_REQ_ABS" \
  "${ALLOW_NONPURE_FLAG[@]}"

if [[ ! -f "$JSON_FRAGMENT" ]]; then
  echo "[imagebreed-playground-runtime] ERROR: expected runtime JSON fragment missing: $JSON_FRAGMENT" >&2
  exit 1
fi
if [[ ! -d "$RUNTIME_WHEELS_DIR" ]]; then
  echo "[imagebreed-playground-runtime] ERROR: expected runtime wheels dir missing: $RUNTIME_WHEELS_DIR" >&2
  exit 1
fi

announce_step "Next step: sync runtime wheels into $TARGET_RUNTIME_DIR"
rm -rf "$TARGET_RUNTIME_DIR_ABS"
mkdir -p "$TARGET_RUNTIME_DIR_ABS"
cp -a "$RUNTIME_WHEELS_DIR/." "$TARGET_RUNTIME_DIR_ABS/"

EXTRA_ARGS+=(--runtime-wheels-dir "$TARGET_RUNTIME_DIR")
announce_step "Next step: build JupyterLite distribution with runtime wheels"
build_artifacts

printf '\n[imagebreed-playground-runtime] Additional runtime bundle artifacts:\n'
printf '  - Runtime wheels: %s/\n' "$RUNTIME_WHEELS_DIR"
printf '  - Piplite configuration: %s\n' "$JSON_FRAGMENT"

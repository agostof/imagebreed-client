#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="imagebreed-pyodide-runtime-builder:latest"
DOCKERFILE_PATH="$ROOT_DIR/scripts/pyodide-runtime-builder.Dockerfile"
OUTPUT_DIR="$ROOT_DIR/build/pyodide-runtime"
REQ_FILE="$ROOT_DIR/imagebreed-playground/pyodide-bundle-packages.txt"
ALLOW_NONPURE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "[pyodide-runtime] ERROR: --output-dir requires a path argument." >&2
        exit 1
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --requirements)
      if [[ $# -lt 2 ]]; then
        echo "[pyodide-runtime] ERROR: --requirements requires a path argument." >&2
        exit 1
      fi
      REQ_FILE="$2"
      shift 2
      ;;
    --allow-nonpure)
      ALLOW_NONPURE=1
      shift
      ;;
    *)
      echo "[pyodide-runtime] ERROR: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$REQ_FILE" ]]; then
  echo "[pyodide-runtime] ERROR: requirements file not found: $REQ_FILE" >&2
  exit 1
fi
REQ_FILE_ABS="$(CDPATH= cd -- "$(dirname -- "$REQ_FILE")" && pwd -P)/$(basename -- "$REQ_FILE")"
mkdir -p -- "$OUTPUT_DIR"
OUTPUT_DIR_ABS="$(CDPATH= cd -- "$OUTPUT_DIR" && pwd -P)"

echo "[pyodide-runtime] Building Docker image: $IMAGE_TAG"
docker build -f "$DOCKERFILE_PATH" -t "$IMAGE_TAG" "$ROOT_DIR"

ALLOW_FLAG=""
if [[ "$ALLOW_NONPURE" -eq 1 ]]; then
  ALLOW_FLAG="--allow-nonpure"
fi

echo "[pyodide-runtime] Running bundle generation in container"
docker run --rm \
  -v "$ROOT_DIR:/repo:ro" \
  -v "$REQ_FILE_ABS:/input/requirements.txt:ro" \
  -v "$OUTPUT_DIR_ABS:/out" \
  "$IMAGE_TAG" \
  bash -lc "
    set -euo pipefail
    cp -a /repo/. /work/repo
    cd /work/repo
    python scripts/build_pyodide_runtime_bundle.py \
      --requirements /input/requirements.txt \
      --output-dir /out/pypi-runtime \
      --json-output /out/piplite-runtime-urls.generated.json \
      $ALLOW_FLAG
  "

printf '\n[pyodide-runtime] Bundle artifacts:\n'
printf '  - Runtime wheels: %s/pypi-runtime/\n' "$OUTPUT_DIR_ABS"
printf '  - Piplite configuration: %s/piplite-runtime-urls.generated.json\n' "$OUTPUT_DIR_ABS"

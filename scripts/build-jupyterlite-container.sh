#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="imagebreed-playground-builder:latest"
DOCKERFILE_PATH="$ROOT_DIR/scripts/imagebreed-playground-builder.Dockerfile"
OUTPUT_DIR="$ROOT_DIR/build/imagebreed-playground"
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "[container-build] ERROR: --output-dir requires a path argument." >&2
        exit 1
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p -- "$OUTPUT_DIR"
OUTPUT_DIR_ABS="$(CDPATH= cd -- "$OUTPUT_DIR" && pwd -P)"

echo "[container-build] Building Docker image: $IMAGE_TAG"
docker build -f "$DOCKERFILE_PATH" -t "$IMAGE_TAG" "$ROOT_DIR"

echo "[container-build] Starting isolated build container"
docker run --rm \
  -v "$ROOT_DIR:/src:ro" \
  -v "$OUTPUT_DIR_ABS:/out" \
  --env "IMAGEBREED_PLAYGROUND_HOST_OUTPUT=$OUTPUT_DIR_ABS" \
  "$IMAGE_TAG" \
  bash -lc "
    set -euo pipefail
    workdir=\$(mktemp -d)
    trap 'rm -rf \"\$workdir\"' EXIT
    cp -a /src/. \"\$workdir/repo\"
    cd \"\$workdir/repo\"
    scripts/build_imagebreed_playground_artifacts.sh --no-venv --output-dir /out \"\${@}\"
  " -- "${PASS_ARGS[@]}"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build/imagebreed-playground"
DIST_NAME="dist"
HOST="0.0.0.0"
PORT="8010"
SSL_CERTFILE=""
SSL_KEYFILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --dist-name)
      DIST_NAME="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --ssl-certfile)
      SSL_CERTFILE="$2"
      shift 2
      ;;
    --ssl-keyfile)
      SSL_KEYFILE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

source "$ROOT_DIR/scripts/playground-python.sh"
SERVE_PYTHON="$(find_playground_python)"
BUILD_DIR_ABS="$("$SERVE_PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$BUILD_DIR")"
DIST_DIR="$BUILD_DIR_ABS/$DIST_NAME"

if [[ ! -d "$DIST_DIR" ]]; then
  echo "[imagebreed-playground] ERROR: dist directory not found: $DIST_DIR" >&2
  exit 1
fi

PY_ARGS=(
  "$ROOT_DIR/imagebreed-playground/serve_jupyer_lite.py"
  --dist-dir "$DIST_DIR"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$SSL_CERTFILE" ]]; then
  PY_ARGS+=(--ssl-certfile "$SSL_CERTFILE")
fi
if [[ -n "$SSL_KEYFILE" ]]; then
  PY_ARGS+=(--ssl-keyfile "$SSL_KEYFILE")
fi

exec "$SERVE_PYTHON" "${PY_ARGS[@]}"

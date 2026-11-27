#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLAYGROUND_DIR="$ROOT_DIR/imagebreed-playground"
DRY_RUN=0
VENV_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --venv-path)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo 'Error: --venv-path requires a path.' >&2
        exit 1
      fi
      VENV_PATH="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'HELP'
Usage: scripts/clean_imagebreed_playground_build.sh [--dry-run] [--venv-path PATH]

Remove Playground's local build caches, Cockle environment, and temporary build
staging directories. Use after builds have stopped. Site outputs and archives
are kept. Pass --venv-path to also remove a reusable Python build environment.
Relative virtual environment paths are resolved from the repository root.
HELP
      exit 0
      ;;
    *)
      printf 'Error: unknown argument %s\n' "$1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -d "$PLAYGROUND_DIR" || -L "$PLAYGROUND_DIR" ]]; then
  printf 'Error: expected a Playground directory at %s\n' "$PLAYGROUND_DIR" >&2
  exit 1
fi

shopt -s nullglob
paths=(
  "$PLAYGROUND_DIR/.cache"
  "$PLAYGROUND_DIR/.cockle_temp"
  "$PLAYGROUND_DIR/.jupyterlite.doit.db"
  "$PLAYGROUND_DIR/cockle-files.txt"
  "$PLAYGROUND_DIR/cockle_wasm_env"
  "$PLAYGROUND_DIR"/.playground-build-*
)

if [[ -n "$VENV_PATH" ]]; then
  if [[ "$VENV_PATH" != /* ]]; then
    VENV_PATH="$ROOT_DIR/$VENV_PATH"
  fi
  VENV_PATH="${VENV_PATH%/}"
  if [[ -e "$VENV_PATH" || -L "$VENV_PATH" ]]; then
    if [[ -L "$VENV_PATH" || ! -f "$VENV_PATH/pyvenv.cfg" ]]; then
      printf 'Error: expected a Python virtual environment at %s\n' "$VENV_PATH" >&2
      exit 1
    fi
    paths+=("$VENV_PATH")
  fi
fi

found=0
for path in "${paths[@]}"; do
  if [[ ! -e "$path" && ! -L "$path" ]]; then
    continue
  fi
  found=1
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'Would remove: %s\n' "$path"
  else
    rm -rf -- "$path"
    printf 'Removed: %s\n' "$path"
  fi
done

if [[ "$found" -eq 0 ]]; then
  echo 'No Playground build scratch files or selected virtual environment found.'
fi

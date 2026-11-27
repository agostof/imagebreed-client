#!/usr/bin/env bash

find_playground_python() {
  local candidate
  for candidate in python python3; do
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
      command -v "$candidate"
      return
    fi
  done

  if command -v uv >/dev/null 2>&1; then
    if uv python find '>=3.11' 2>/dev/null; then
      return
    fi
    if uv python install --no-bin 3.11 >&2 && uv python find '>=3.11'; then
      return
    fi
  fi

  echo '[imagebreed-playground] ERROR: Python 3.11 or newer is required. Install Python or uv.' >&2
  return 1
}

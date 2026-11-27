#!/usr/bin/env bash

missing_playground_build_tools() {
  if ! node -e 'process.exit(Number(process.versions.node.split(".")[0]) < 14 ? 1 : 0)' >/dev/null 2>&1; then
    printf '%s\n' 'Node.js >=14'
  fi
  if ! npm --version >/dev/null 2>&1; then
    printf '%s\n' 'npm'
  fi
  if ! micromamba --version >/dev/null 2>&1; then
    printf '%s\n' 'micromamba'
  fi
}

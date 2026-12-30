#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
  echo "usage: $0 [--gateway] <uv sync args...>" >&2
  exit 2
fi

skipped=(--no-install-package litellm-runtime)
wheels=(rust-bridge-dist/litellm_runtime-*.whl)
if [[ "$1" == "--gateway" ]]; then
  shift
  skipped+=(--no-install-package litellm-proxy)
  wheels=(rust-bridge-dist/*.whl)
fi

"$(dirname "$0")/../uv_sync_with_retries.sh" "$@" "${skipped[@]}"
uv pip install --no-deps --python "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python" "${wheels[@]}"

#!/bin/bash
# prep10.sh <vm tree>...: check imports, prisma generate, back up the built Rust module. Runs on the VM.
set -u
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
mkdir -p $HOME/rigs/lit11969-qa10/so
for T in "$@"; do
  cd "$T" || exit 1
  .venv/bin/python -c "import sys, litellm.rust_bridge._rust, dotenv; print('$T imports ok', sys.version.split()[0])" || exit 1
  PATH="$T/.venv/bin:$PATH" .venv/bin/prisma generate --schema litellm/proxy/schema.prisma > /tmp/lit11969-qa10-prisma-$(basename "$T").log 2>&1 && echo "prisma ok" || { tail -5 /tmp/lit11969-qa10-prisma-$(basename "$T").log; exit 1; }
  cp litellm/rust_bridge/_rust.abi3.so "$HOME/rigs/lit11969-qa10/so/$(basename "$T").so" && echo "so backed up"
done

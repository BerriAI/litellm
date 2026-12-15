#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
unset PYTHONPATH DATABASE_URL DATABASE_URL_READ_REPLICA PRISMA_QUERY_ENGINE_BINARY PRISMA_SCHEMA_ENGINE_BINARY
cd "$root"
export UV_PROJECT_ENVIRONMENT="$sandbox/env"
uv sync --frozen --extra proxy --group proxy-dev
export PATH="$sandbox/env/bin:$PATH"
uv pip install --python "$sandbox/env/bin/python" pgserver z3-solver "google-auth[requests]" "psycopg[binary]" socksio
cd "$sandbox"
sed 's/^  binaryTargets = .*/  binaryTargets = ["native"]/' "$root/litellm/schema.prisma" > native.prisma
python -m prisma generate --schema native.prisma
if [[ "${1:-}" == --suite ]]; then
    python "$here/prove.py"
    node "$here/verify.mjs"
    node "$here/governance.mjs"
    (cd "$root" && python "$here/chart.py")
fi
bash "$here/demo.sh" "$@"

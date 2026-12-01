#!/usr/bin/env bash
# usage: start_gateway_noreload.sh <checkout> <venv> <database> <config.yaml> <port> <log>
# env var names used: DATABASE_URL, LITELLM_MASTER_KEY, LITELLM_SALT_KEY (values read from the private rig dir)
set -euo pipefail
SRC=$1; VENV=$2; DB=$3; CFG=$4; PORT=$5; LOG=$6
R=${RIG:-$HOME/task-scratch/mcp-backports/rig}
export DATABASE_URL="postgresql://mcpbp:$(cat $R/dbpw)@127.0.0.1:5432/${DB}"
export LITELLM_MASTER_KEY="$(cat $R/master_key)"
export LITELLM_SALT_KEY="$(cat $R/salt_key)"
unset DATABASE_URL_READ_REPLICA DIRECT_URL
export PYTHONPATH="$SRC"
cd "$SRC"
"$VENV/bin/python" -c 'import litellm; print("litellm from", litellm.__file__)' > "$LOG"
git rev-parse HEAD >> "$LOG"
exec "$VENV/bin/python" litellm/proxy/proxy_cli.py --config "$CFG" --port "$PORT" --num_workers 2 \
  --detailed_debug --use_v2_migration_resolver 2>&1 | head -c 300000000 >> "$LOG"

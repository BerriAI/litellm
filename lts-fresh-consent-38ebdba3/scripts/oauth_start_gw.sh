#!/bin/bash
# usage: oauth_start_gw.sh <source_worktree> <venv> <database> <label>
# env var names (values in the private rig gw.env): DATABASE_URL LITELLM_MASTER_KEY LITELLM_SALT_KEY PROXY_BASE_URL DISABLE_ADMIN_UI UI_USERNAME UI_PASSWORD
O=$HOME/task-scratch/mcp-backports/rig/oauth
set -a; . $O/gw.env; set +a
export DATABASE_URL=${DATABASE_URL/DBNAME/$3} PYTHONPATH="$1:$1/enterprise:$1/litellm-proxy-extras"
cd "$1"
{ "$2/bin/python" -c 'import litellm; print("litellm from", litellm.__file__)'; git rev-parse HEAD; git status --porcelain | wc -l; } > $O/gw_$4.log
exec "$2/bin/python" litellm/proxy/proxy_cli.py --config $O/config.yaml --host 127.0.0.1 --port 4412 --num_workers 2 --detailed_debug --use_v2_migration_resolver 2>&1 | head -c 200000000 >> $O/gw_$4.log

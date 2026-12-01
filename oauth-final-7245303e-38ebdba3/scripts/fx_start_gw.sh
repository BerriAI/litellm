#!/bin/bash
# usage: fx_start_gw.sh <source_worktree> <venv> <database> <label>   Gateway for the local scope fixture on :4422 (own DB, own redis 6421).
O=$HOME/task-scratch/mcp-backports/rig/oauth; X=$HOME/task-scratch/mcp-backports/rig/fx
set -a; . $O/gw.env; set +a
export DATABASE_URL=${DATABASE_URL/DBNAME/$3} PYTHONPATH="$1:$1/enterprise" PROXY_BASE_URL=http://127.0.0.1:4422
cd "$1"
{ git rev-parse HEAD; git status --porcelain | wc -l; } > $X/gw_$4.log
exec "$2/bin/python" litellm/proxy/proxy_cli.py --config $X/config.yaml --host 127.0.0.1 --port 4422 --num_workers 1 --detailed_debug --use_v2_migration_resolver 2>&1 | head -c 200000000 >> $X/gw_$4.log

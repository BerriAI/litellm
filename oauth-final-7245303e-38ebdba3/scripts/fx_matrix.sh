#!/bin/bash
# usage: fx_matrix.sh <worktree> <venv> <database> <db module> <out file>
# FX_SCOPE (default admin:x) is the scope the fixture demands; it must be one the stored grant lacks.
# For each MCP operation: make the local fixture refuse it with a protocol 403 insufficient_scope, call it through the
# gateway with a virtual key, print what the caller sees and what the stored grant's needs_scopes holds, then clear the note.
S=$(dirname "$0"); X=$HOME/task-scratch/mcp-backports/rig/fx; P=$2/bin/python
env_db(){ cd "$1"; set -a; . $HOME/task-scratch/mcp-backports/rig/oauth/gw.env; set +a; export DATABASE_URL=${DATABASE_URL/DBNAME/$2} PYTHONPATH=$PWD:$PWD/enterprise; }
grant(){ ( env_db "$1" "$3"; $P $S/oauth_read_grant.py 2>/dev/null | sed -n '/^{/,$p' | python3 -c "import json,sys;d=json.load(sys.stdin);print('   stored grant: scopes',d['granted_scope_count'],'| refresh token',d['has_refresh_token'],'| needs_scopes',d['needs_scopes_field'])" ); }
clearnote(){ ( env_db "$1" "$3"; $P $S/oauth_refusal_note.py $4 clear >/dev/null 2>&1 ); }
ctl(){ curl -s -o /dev/null -X POST http://127.0.0.1:4430/_control -H 'content-type: application/json' -d "$1"; }
{ echo "# gateway source $(git -C $1 rev-parse HEAD), local fixture MCP server, virtual key"; ctl '{"refuse":{}}'; clearnote "$@"
echo "# all operations allowed"; $P $S/fx_ops.py $X/user_key 2>&1 | cut -c1-230; grant "$@"
for m in tools/list tools/call prompts/list prompts/get resources/list resources/templates/list resources/read; do
  ctl "{\"refuse\":{\"$m\":\"${FX_SCOPE:-admin:x}\"}}"
  echo "# fixture answers $m with HTTP 403, WWW-Authenticate: Bearer error=\"insufficient_scope\", scope=\"${FX_SCOPE:-admin:x}\""
  $P $S/fx_ops.py $X/user_key $m 2>&1 | tail -1 | tr -d '\n' | cut -c1-230; echo; grant "$@"; clearnote "$@"
done; ctl '{"refuse":{}}'; echo "# fixture saw $(grep -c '"status": 403' $X/fixture.jsonl) refused requests in total"; echo MATRIXDONE; } > "$5" 2>&1

#!/bin/bash
# usage: FX_SCOPE=<scope the grant lacks> fx_reauth.sh <worktree> <venv> <database> <label> <out file>
# Fixture refuses resources/read for FX_SCOPE; show the refusal note, sign in again with Claude Code through the gateway
# Connect page (headless browser), then show the authorize request, the new grant and a successful resources/read.
S=$(dirname "$0"); X=$HOME/task-scratch/mcp-backports/rig/fx; P=$2/bin/python; W=${FX_SCOPE:-admin:x}
env_db(){ cd "$1"; set -a; . $HOME/task-scratch/mcp-backports/rig/oauth/gw.env; set +a; export DATABASE_URL=${DATABASE_URL/DBNAME/$2} PYTHONPATH=$PWD:$PWD/enterprise; }
grant(){ ( env_db "$1" "$3"; $P $S/oauth_read_grant.py 2>/dev/null | sed -n '/^{/,$p' | python3 -c "import json,sys;d=json.load(sys.stdin);print('   stored grant:',sorted(d.get('granted_scopes') or []) or d['granted_scope_count'],'| refresh token',d['has_refresh_token'],'| needs_scopes',d.get('needs_scopes_field'),'| access_sha10',d.get('access_sha10'))" ); }
ctl(){ curl -s -o /dev/null -X POST http://127.0.0.1:4430/_control -H 'content-type: application/json' -d "$1"; }
{ echo "# gateway source $(git -C $1 rev-parse HEAD). fixture refuses resources/read unless the token carries $W"
ctl "{\"refuse\":{\"resources/read\":\"$W\"}}"; N=$(wc -l < $X/fixture.jsonl)
echo "# 1. resources/read with the current grant"; $P $S/fx_ops.py $X/user_key resources/read 2>&1 | tail -1 | cut -c1-120; grant "$@"
echo "# 2. Claude Code signs in again (claude mcp login), headless browser on the gateway Connect page"
rm -f $X/login_$4.out; tmux kill-session -t fxlogin 2>/dev/null; tmux new-session -d -s fxlogin "$S/fx_claude.sh $4 login"
for i in $(seq 1 60); do grep -q "Waiting for authorization" $X/login_$4.out 2>/dev/null && break; sleep 0.5; done
( env_db "$1" "$3"; timeout 120 $P $S/fx_browser.py $X/login_$4.out 2>&1 | grep -E '"(final_url_path|[0-9]{3} |no button|clicked)' | sed -E 's#localhost:[0-9]+#localhost:<port>#; s#/server/[^/]+/#/server/<server_id>/#' )
sleep 3; sed 's/\x1b\[[0-9;?]*[A-Za-z]//g' $X/login_$4.out | grep -a "Authenticated" | head -1
echo "# fixture authorization server log for this sign-in"; tail -n +$((N+1)) $X/fixture.jsonl | grep -E '"ev": "(authorize|token)"'; grant "$@"
echo "# 3. resources/read with the new grant"; $P $S/fx_ops.py $X/user_key resources/read 2>&1 | tail -1 | cut -c1-120
ctl '{"refuse":{}}'; echo REAUTHDONE; } > "$5" 2>&1

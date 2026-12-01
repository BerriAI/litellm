#!/bin/bash
# usage: main_fx_matrix.sh <out file> <label>   Main baseline: per MCP operation, the local fixture answers HTTP 403
# insufficient_scope; call it through the main gateway with a virtual key; print caller view and the stored grant's needs_scopes; clear the note.
R=$HOME/task-scratch/mcp-backports; A=$R/main_artifact; X=$R/rig/fx; S=$(dirname "$0"); P=$R/venv/lts/bin/python
g(){ curl -s --max-time 120 http://127.0.0.1:4431/$1; }
ctl(){ curl -s -o /dev/null -X POST http://127.0.0.1:4430/_control -H 'content-type: application/json' -d "$1"; }
{ echo "# gateway source $(git -C $R/wt/lts_oauth rev-parse HEAD), $2, local fixture MCP server, virtual key"; ctl '{"refuse":{}}'; g clear >/dev/null
echo "# all operations allowed"; $P $S/fx_ops.py $X/user_key_main 2>&1 | cut -c1-230; g show
for m in tools/list tools/call prompts/list prompts/get resources/list resources/templates/list resources/read; do
  ctl "{\"refuse\":{\"$m\":\"admin:x\"}}"
  echo "# fixture answers $m with HTTP 403, WWW-Authenticate: Bearer error=\"insufficient_scope\", scope=\"admin:x\""
  $P $S/fx_ops.py $X/user_key_main $m 2>&1 | tail -1 | tr -d '\n' | cut -c1-230; echo; g show; g clear >/dev/null
done; ctl '{"refuse":{}}'; echo "# fixture 403 responses logged: $(grep -c '"status": 403' $X/fixture.jsonl)"; echo MATRIXDONE; } > "$1" 2>&1

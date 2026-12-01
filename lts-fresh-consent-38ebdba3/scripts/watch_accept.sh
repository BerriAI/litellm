#!/bin/bash
# polls the LTS oauth grant every 20s; writes rig/oauth/accepted.flag when credential_updated changes / refresh token appears
R=~/task-scratch/mcp-backports; S=~/evidence/mcp-backports/scripts; O=$R/rig/oauth
cd $R/wt/lts_old; set -a; . $O/gw.env; set +a; export DATABASE_URL=${DATABASE_URL/DBNAME/mcpbp_lts_oauth_base} PYTHONPATH=$PWD:$PWD/enterprise:$PWD/litellm-proxy-extras
while :; do $R/venv/lts/bin/python $S/oauth_read_grant.py 2>/dev/null | sed -n '/^{/,$p' > $O/watch_last.json
  python3 -c "
import json,sys;d=json.load(open('$O/watch_last.json'));sys.exit(0 if d.get('has_refresh_token') else 1)" && { date -u +%FT%TZ > $O/accepted.flag; break; }
  sleep 20; done

#!/bin/bash
# usage: oauth_claude.sh <label> <add|login|list|tui>
C=$HOME/task-scratch/mcp-backports/claude; O=$HOME/task-scratch/mcp-backports/rig/oauth
mkdir -p $C/oproj_$1; [ -d $C/ocfg_$1 ] || cp -r $C/cfg $C/ocfg_$1
cd $C/oproj_$1
export CLAUDE_CONFIG_DIR=$C/ocfg_$1 HTTPS_PROXY=http://127.0.0.1:4444 NODE_EXTRA_CA_CERTS=$O/ca-bundle.pem DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
B=$C/node_modules/.bin/claude
case $2 in
  add) $B mcp add --transport http atlassian "$(grep ^PROXY_BASE_URL= $O/gw.env | cut -d= -f2)/atlassian_mcp/mcp";;
  login) exec script -qfc "$B mcp login --no-browser atlassian" $O/login_$1.out;;
  list) $B mcp list;;
  tui) exec $B;;
esac

#!/bin/bash
# usage: priv_claude.sh <label> <add|login|list>   Claude Code against the private stable gateway (:4413, server atlassian_mcp).
C=$HOME/task-scratch/mcp-backports/claude; X=$HOME/task-scratch/mcp-backports/rig/priv
mkdir -p $C/oproj_priv_$1; [ -d $C/ocfg_priv_$1 ] || cp -r $C/cfg $C/ocfg_priv_$1
cd $C/oproj_priv_$1
export CLAUDE_CONFIG_DIR=$C/ocfg_priv_$1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 NO_PROXY=127.0.0.1,localhost
B=$C/node_modules/.bin/claude
case $2 in
  add) $B mcp add --transport http atlassian http://127.0.0.1:4413/atlassian_mcp/mcp;;
  login) exec script -qfc "$B mcp login --no-browser atlassian" $X/login_$1.out;;
  list) $B mcp list;;
esac

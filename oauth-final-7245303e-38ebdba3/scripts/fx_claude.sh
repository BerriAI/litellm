#!/bin/bash
# usage: fx_claude.sh <label> <add|login|list>   Claude Code against the local fixture gateway (:4422, server scope_fixture).
C=$HOME/task-scratch/mcp-backports/claude; X=$HOME/task-scratch/mcp-backports/rig/fx
mkdir -p $C/oproj_fx_$1; [ -d $C/ocfg_fx_$1 ] || cp -r $C/cfg $C/ocfg_fx_$1
cd $C/oproj_fx_$1
export CLAUDE_CONFIG_DIR=$C/ocfg_fx_$1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 NO_PROXY=127.0.0.1,localhost
B=$C/node_modules/.bin/claude
case $2 in
  add) $B mcp add --transport http fixture http://127.0.0.1:4422/scope_fixture/mcp;;
  login) exec script -qfc "$B mcp login --no-browser fixture" $X/login_$1.out;;
  list) $B mcp list;;
esac

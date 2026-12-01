#!/bin/bash
# usage: claude_tui.sh <base|head> <caller-key-file>   (then type /mcp, Enter, Enter; no model prompt is sent)
C=$HOME/task-scratch/mcp-backports/claude
cd $C/proj_$1
export CLAUDE_CONFIG_DIR=$C/cfg DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export MCPBP_CALLER_KEY=$(cat $2)
exec $C/node_modules/.bin/claude --mcp-config mcp.json --strict-mcp-config

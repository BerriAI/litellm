#!/usr/bin/env bash
# mini.sh -- MCP follow-up leg: set on both legs, then unset on both legs
set -u
R=~/rig-qa93b
for mode in set unset; do
  bash $R/boot.sh base $mode 24630 a & bash $R/boot.sh head $mode 24640 a & wait
  bash $R/mcp2.sh base 24630 mcp2-$mode > $R/mcp2-base-$mode.log 2>&1 & bash $R/mcp2.sh head 24640 mcp2-$mode > $R/mcp2-head-$mode.log 2>&1 & wait
  bash $R/stop.sh base $mode a; bash $R/stop.sh head $mode a
done
echo mini-done

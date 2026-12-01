#!/bin/bash
# usage: main_fx_login_round.sh <out json>   one Claude Code sign-in (claude mcp login) driven through the gateway HTTP routes by main_fx_connect.py
R=$HOME/task-scratch/mcp-backports; X=$R/rig/fx; S=$(dirname "$0")
rm -f $X/login_main.out; tmux kill-session -t fxlogin 2>/dev/null; tmux new-session -d -s fxlogin "$S/fx_claude.sh main login"
for i in $(seq 1 80); do grep -q "Waiting for authorization" $X/login_main.out 2>/dev/null && break; sleep 0.5; done
( set -a; . $R/rig/oauth/gw.env; set +a; timeout 120 $R/venv/pw/bin/python $S/main_fx_connect.py $X/login_main.out > "$1" 2>&1 )
sleep 3; sed 's/\x1b\[[0-9;?]*[A-Za-z]//g' $X/login_main.out | grep -a -o "Authenticated[^.]*\." | head -1

#!/bin/bash
# usage: oauth_fresh_login.sh   Starts a new `claude mcp login` for the label in rig/oauth/current_label and rewrites start_url.txt (fresh state + PKCE).
O=$HOME/task-scratch/mcp-backports/rig/oauth; D=$(dirname "$0"); L=$(cat $O/current_label)
tmux kill-session -t login 2>/dev/null
[ -f $O/login_$L.out ] && mv $O/login_$L.out $O/login_$L.$(date +%s).out
tmux new-session -d -s login "$D/oauth_claude.sh $L login"
for i in $(seq 1 60); do grep -q "Waiting for authorization" $O/login_$L.out 2>/dev/null && break; sleep 0.5; done
python3 $D/oauth_capture_url.py $L

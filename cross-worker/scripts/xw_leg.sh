#!/bin/bash
# usage: xw_leg.sh <leg-name> <worktree> <venv> <start-script> <dev-config-source-worktree>
S=$HOME/task-scratch/mcp-backports; R=$S/rig; E=$HOME/evidence/mcp-backports; G=http://127.0.0.1:4421; L=$1
cd /tmp; sudo -n -u postgres psql -qAtc "create database mcpbp_xw_$L owner mcpbp"
redis-server --bind 127.0.0.1 --port 6421 --save '' --appendonly no --daemonize yes --pidfile $R/redis_6421.pid >/dev/null
: > $R/xw/upstream_$L.jsonl
setsid nohup $S/venv/stable/bin/python $E/scripts/upstream.py 4195 $R/xw/upstream_$L.jsonl > $R/xw/upstream_$L.out 2>&1 &
$S/venv/stable/bin/python $E/scripts/make_config.py $S/wt/$5/litellm/proxy/dev_config.yaml 6421 $R/xw/config_$L.yaml
setsid nohup $E/scripts/$4 $S/wt/$2 $3 mcpbp_xw_$L $R/xw/config_$L.yaml 4421 $R/xw/gw_$L.log > /dev/null 2>&1 &
for i in $(seq 1 100); do [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' $G/health/liveliness)" = 200 ] && break; sleep 3; done
sleep 5
{ head -2 $R/xw/gw_$L.log; echo "tracked files modified: $(git -C $S/wt/$2 status --porcelain | wc -l)"; echo "start script: $4"; echo "ignored-workers warnings: $(grep -ac 'flag is ignored' $R/xw/gw_$L.log)"; echo "uvicorn 'Started server process' pids: $(grep -a 'Started server process' $R/xw/gw_$L.log | grep -o '\[[0-9]*\]' | tr -d '[]' | tr '\n' ' ')"; echo "pids listening on 4421: $(ss -ltnpH 'sport = :4421' | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u | tr '\n' ' ')"; } > $E/xworker/$L.workers.txt
$E/scripts/register.sh $G $R xw_$L
$S/venv/stable/bin/python $E/scripts/driver_xworker.py $G $R/xw_${L}_caller_key $R/xw_${L}_other-caller_key $E/xworker/$L.jsonl > $E/xworker/$L.txt 2>&1; echo "$L driver exit $?"
for p in 4421 4195; do for pid in $(ss -ltnpH "sport = :$p" | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do kill $pid; done; done
kill $(pgrep -f "[p]roxy_cli.py --config $R/xw/config_$L.yaml") 2>/dev/null; sleep 4
redis-cli -p 6421 shutdown nosave 2>/dev/null; rm -f $R/redis_6421.pid $R/xw_${L}_*key
sudo -n -u postgres psql -qAtc "drop database mcpbp_xw_$L"
echo "$L LEGDONE free $(df -BG --output=avail $HOME | tail -1)"

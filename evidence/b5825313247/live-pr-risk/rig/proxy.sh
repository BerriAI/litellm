#!/usr/bin/env bash
# proxy.sh start|stop <side a|b> [variant] [workers] [KEY=VAL ...]
set -u
NS=lpr93b; R=$HOME/rig-$NS
act=$1; side=$2
port=$([ $side = a ] && echo 24720 || echo 24721)
pgport=$([ $side = a ] && echo ${RIG_PGPORT_a:-24700} || echo ${RIG_PGPORT_b:-24701})
prec=$([ $side = a ] && echo 24708 || echo 24709)
orec=$([ $side = a ] && echo 24706 || echo 24707)
tree=$([ $side = a ] && echo ${RIG_TREE_a:-$HOME/w/st93-base-20c9a0f9} || echo ${RIG_TREE_b:-$HOME/w/st93f})
stop_port () {
  if [ -f $R/proxy-$side.pid ]; then kill -TERM -- -$(cat $R/proxy-$side.pid) 2>/dev/null; fi
  for i in $(seq 1 40); do
    pids=$(ss -tlnpH "sport = :$port" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u)
    [ -z "$pids" ] && break
    [ $i -gt 10 ] && for p in $pids; do kill -9 $p 2>/dev/null; done
    sleep 0.5
  done
  if [ -f $R/proxy-$side.pid ]; then kill -9 -- -$(cat $R/proxy-$side.pid) 2>/dev/null; rm -f $R/proxy-$side.pid; fi
}
if [ "$act" = stop ]; then stop_port; echo "stopped $side"; exit 0; fi
variant=$3; workers=$4; shift 4
stop_port
cfgdir=$R/cfg-$variant-$side
mkdir -p $cfgdir
cp $R/rigguard.py $cfgdir/rigguard.py
$tree/.venv/bin/python $R/mkconfig.py $variant $side $cfgdir/config.yaml >/dev/null || exit 1
PGPW=$(cat $R/pgpw)
MK=$(cat $R/mk-$side 2>/dev/null || (echo "sk-lpr93b-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')" | tee $R/mk-$side))
log=$R/logs/proxy-$variant-$side.log
cd $cfgdir || exit 1
export PYTHONPATH=$tree
export DATABASE_URL="postgresql://llmproxy:$PGPW@127.0.0.1:$pgport/litellm"
export LITELLM_MASTER_KEY=$MK
export OPENAI_API_BASE="http://127.0.0.1:$prec/"
export RIG_PROBE_OUT=$R/logs/probe-$variant-$side.jsonl
export OTEL_BSP_SCHEDULE_DELAY=300
export NO_PROXY=127.0.0.1,localhost
export LITELLM_UI_PATH=$R/ui/out
export PHOENIX_COLLECTOR_HTTP_ENDPOINT="http://127.0.0.1:$orec/v1/traces"
export LITELLM_LOG=${LITELLM_LOG:-WARNING}
if [ "$variant" != v1 ]; then export LITELLM_OTEL_V2=true; else unset LITELLM_OTEL_V2; export OTEL_EXPORTER=otlp_http OTEL_ENDPOINT="http://127.0.0.1:$orec/v1/traces"; fi
for kv in "$@"; do export "$kv"; done
$tree/.venv/bin/python -c "import litellm,sys; print('loaded', litellm.__file__); sys.exit(0 if litellm.__file__.startswith('$tree/') else 1)" || { echo "WRONG TREE"; exit 1; }
setsid nohup $tree/.venv/bin/python -m litellm.proxy.proxy_cli --config $cfgdir/config.yaml --port $port --num_workers $workers > $log 2>&1 < /dev/null &
echo $! > $R/proxy-$side.pid
for i in $(seq 1 120); do
  curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health/liveliness 2>/dev/null | grep -q 200 && break
  sleep 2
done
code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health/liveliness)
sleep 3
echo "side=$side variant=$variant port=$port live=$code workers_started=$(grep -c 'Started server process' $log) addr_in_use=$(grep -c 'Address already in use' $log) tree=$tree"

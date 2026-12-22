#!/usr/bin/env bash
# lpr93b infra on the VM: postgres x2, jaeger x2, recorders (OTLP + OpenAI) x2, MCP servers x2, blackhole
set -u
NS=lpr93b
R=$HOME/rig-$NS
mkdir -p $R/logs
PG_A=24700; PG_B=24701
J_A_OTLP=24702; J_A_API=24703; J_B_OTLP=24704; J_B_API=24705
OREC_A=24706; OREC_B=24707
PREC_A=24708; PREC_B=24709
MCP_A=24710; MCP_B=24711
BH=24730
PGPW=$(cat $R/pgpw 2>/dev/null || (head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n' | tee $R/pgpw))
cmd=${1:-up}
if [ "$cmd" = up ]; then
  for side in a b; do
    port=$([ $side = a ] && echo $PG_A || echo $PG_B)
    docker run -d --name $NS-pg-$side -p 127.0.0.1:$port:5432 -e POSTGRES_DB=litellm -e POSTGRES_USER=llmproxy -e POSTGRES_PASSWORD=$PGPW postgres:16 >/dev/null || true
    o=$([ $side = a ] && echo $J_A_OTLP || echo $J_B_OTLP); a=$([ $side = a ] && echo $J_A_API || echo $J_B_API)
    docker run -d --name $NS-jaeger-$side -e COLLECTOR_OTLP_ENABLED=true -p 127.0.0.1:$o:4318 -p 127.0.0.1:$a:16686 jaegertracing/all-in-one:1.62.0 >/dev/null || true
  done
  sleep 4
fi
if [ "$cmd" = up ] || [ "$cmd" = recorders ]; then
  for p in $OREC_A $OREC_B $PREC_A $PREC_B $MCP_A $MCP_B $BH; do
    if [ -f $R/pid-$p ]; then kill $(cat $R/pid-$p) 2>/dev/null; rm -f $R/pid-$p; fi
  done
  sleep 1
  start () { # port cmd... ; log
    local p=$1; shift
    setsid nohup "$@" > $R/logs/svc-$p.out 2>&1 < /dev/null &
    echo $! > $R/pid-$p
  }
  start $OREC_A python3 $R/recorder.py $OREC_A http://127.0.0.1:$J_A_OTLP $R/logs/otlp-a.jsonl
  start $OREC_B python3 $R/recorder.py $OREC_B http://127.0.0.1:$J_B_OTLP $R/logs/otlp-b.jsonl
  start $PREC_A python3 $R/recorder.py $PREC_A https://api.openai.com $R/logs/prov-a.jsonl
  start $PREC_B python3 $R/recorder.py $PREC_B https://api.openai.com $R/logs/prov-b.jsonl
  start $MCP_A $HOME/w/st93f/.venv/bin/python $R/mcp_server.py $MCP_A
  start $MCP_B $HOME/w/st93f/.venv/bin/python $R/mcp_server.py $MCP_B
  start $BH python3 $R/blackhole.py $BH
  sleep 3
  for p in $OREC_A $OREC_B $PREC_A $PREC_B $MCP_A $MCP_B $BH; do
    if ss -tln | grep -q "127.0.0.1:$p "; then echo "port $p up"; else echo "port $p DOWN"; cat $R/logs/svc-$p.out; fi
  done
fi
if [ "$cmd" = dbpush ]; then
  for side in a b; do
    port=$([ $side = a ] && echo $PG_A || echo $PG_B)
    tree=$([ $side = a ] && echo $HOME/w/st93-base-20c9a0f9 || echo $HOME/w/st93f)
    (cd $tree && PATH=$tree/.venv/bin:$PATH DATABASE_URL="postgresql://llmproxy:$PGPW@127.0.0.1:$port/litellm" timeout 300 .venv/bin/prisma db push --schema litellm/proxy/schema.prisma --skip-generate --accept-data-loss > $R/logs/dbpush-$side.log 2>&1; echo "dbpush $side exit=$?")
  done
fi
if [ "$cmd" = down ]; then
  for p in $OREC_A $OREC_B $PREC_A $PREC_B $MCP_A $MCP_B $BH; do
    [ -f $R/pid-$p ] && kill $(cat $R/pid-$p) 2>/dev/null; rm -f $R/pid-$p
  done
  docker rm -f $NS-pg-a $NS-pg-b $NS-jaeger-a $NS-jaeger-b >/dev/null 2>&1
  echo down
fi

set -u
D=/tmp/lpr87-nr; cd $D || exit 1
for side in a b; do
  if [ $side = a ]; then T=$HOME/w/st87-base-5cf6def3; P=24240; else T=$HOME/w/st87-471710ae; P=24241; fi
  ( cd $T && env -u OTEL_IGNORE_CONTEXT_PROPAGATION LITELLM_OTEL_V2=true OTEL_IGNORE_CONTEXT_PROPAGATION=true PYTHONPATH=$T:$D \
      LITELLM_MASTER_KEY=$LPR_MK LITELLM_UI_PATH=/nonexistent-lpr87 LPR_NR_OUT=$D/nr-$side.jsonl LITELLM_LOG=WARNING \
      setsid nohup .venv/bin/litellm --config $D/config.yaml --port $P --num_workers 1 > $D/proxy-$side.log 2>&1 < /dev/null & )
done
for P in 24240 24241; do for i in $(seq 1 120); do curl -sf -m 3 localhost:$P/health/liveliness >/dev/null && break; sleep 2; done; done
for side in a b; do
  P=$([ $side = a ] && echo 24240 || echo 24241)
  for i in 1 2 3; do
    CT=$(openssl rand -hex 16)
    curl -s -D $D/h-$side-$i -o /dev/null -m 60 localhost:$P/v1/chat/completions -H "Authorization: Bearer $LPR_MK" -H 'Content-Type: application/json' \
      -H "traceparent: 00-$CT-00f067aa0ba902b7-01" -d '{"model":"lpr-gpt","max_tokens":5,"messages":[{"role":"user","content":"Reply ok."}]}'
    echo "$side sent=$CT traceresponse=$(grep -i '^traceresponse' $D/h-$side-$i | tr -d '\r' | cut -d' ' -f2) call=$(grep -i '^x-litellm-call-id' $D/h-$side-$i | tr -d '\r' | cut -d' ' -f2)"
  done
done
sleep 6
cat $D/nr-a.jsonl $D/nr-b.jsonl 2>&1
grep -c Traceback $D/proxy-a.log $D/proxy-b.log
for P in 24240 24241; do for pid in $(/usr/bin/lsof -t -iTCP:$P -sTCP:LISTEN 2>/dev/null); do kill $pid; done; done
sleep 3
for P in 24240 24241; do for pid in $(/usr/bin/lsof -t -iTCP:$P -sTCP:LISTEN 2>/dev/null); do kill -9 $pid; done; done

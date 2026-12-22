#!/bin/bash
# Boots base and head (flag as env var, OTel v2, no DB) with the NR probe callback and sends one chat with a caller
# traceparent and baggage to each, printing every command before its output.
R=~/rig-qa87; mkdir -p $R/logs $R/nr; cd $R || exit 1
openssl rand -hex 16 | sed 's/^/sk-qa87-nr-/' > nr/mk; chmod 600 nr/mk
for t in base head; do
  T=$([ $t = base ] && echo ~/w/st87-base-5cf6def3 || echo ~/w/st87-471710ae); P=$([ $t = base ] && echo 24190 || echo 24191)
  printf 'model_list:\n  - model_name: gpt-nano\n    litellm_params: {model: openai/gpt-5.4-nano, api_key: os.environ/OPENAI_API_KEY}\nlitellm_settings:\n  callbacks: ["otel", "qa87_nr_probe.proxy_handler_instance"]\ngeneral_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n' > nr/$t.yaml
  (cd $T && env LITELLM_MASTER_KEY=$(cat $R/nr/mk) LITELLM_OTEL_V2=true OTEL_IGNORE_CONTEXT_PROPAGATION=true OTEL_EXPORTER=console OTEL_SERVICE_NAME=qa87-nr-$t TIMEOUT_WORKER_HEALTHCHECK=120 \
     setsid nohup .venv/bin/litellm --config $R/nr/$t.yaml --port $P --num_workers 2 > $R/logs/nr-$t.log 2>&1 < /dev/null & echo $! > $R/nr-$t.pid)
done
for t in base head; do P=$([ $t = base ] && echo 24190 || echo 24191); for i in $(seq 1 90); do curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$P/health/liveliness 2>/dev/null | grep -q 200 && break; sleep 2; done; echo "$t up"; done
: > logs/nr_probe.jsonl
OUT=out/newrelic-trace-source.txt; : > $OUT
for t in base head; do P=$([ $t = base ] && echo 24190 || echo 24191)
  CT=$(openssl rand -hex 16)
  cmd="curl -s -D - -o /dev/null http://127.0.0.1:$P/v1/chat/completions -H \"Authorization: Bearer \$MK\" -H 'Content-Type: application/json' -H 'traceparent: 00-$CT-00f067aa0ba902b7-01' -H 'baggage: user.id=user-from-caller' -d '{\"model\":\"gpt-nano\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"Say ok.\"}]}' | grep -i -E '^(HTTP|traceresponse|x-litellm-call-id)'"
  echo "== $t ($([ $t = base ] && echo e7a5ed113ae || echo ba1ede1472f)), OTEL_IGNORE_CONTEXT_PROPAGATION=true, caller trace $CT" >> $OUT
  printf '$ %s\n' "$cmd" >> $OUT; MK=$(cat nr/mk) eval "$cmd" >> $OUT 2>&1
  sleep 8
  printf '$ %s\n' "tail -n 1 logs/nr_probe.jsonl   # what the success callback got, and NewRelicLogger._get_trace_context on it" >> $OUT
  tail -n 1 logs/nr_probe.jsonl >> $OUT; echo >> $OUT
done
for t in base head; do f=nr-$t.pid; P=$(cat $f); PG=$(ps -o pgid= -p $P | tr -d ' '); kill -TERM -- -$PG 2>/dev/null; rm -f $f; done
cat $OUT

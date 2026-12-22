#!/bin/bash
# usage: start_proxy.sh <leg> <base|head> <port> <flag source: env|cfg|unset|envval:<v>|cfgval:<v>> [callbacks] [missing_session_id] [db suffix] [v1]
# Secrets (OPENAI_API_KEY, ANTHROPIC_API_KEY, LITELLM_LICENSE) arrive exported on stdin of the ssh session, never on disk.
set -u
LEG=$1; TREE=$2; PORT=$3; SRC=$4; CBS=${5:-}; MISSING=${6:-}; DBSUF=${7:-}; V1=${8:-}
R=~/rig-qa87
case $TREE in base) T=~/w/st87-base-5cf6def3; RP=24131;; head) T=~/w/st87-471710ae; RP=24132;; *) echo bad tree; exit 1;; esac
[ -n "${OPENAI_API_KEY:-}" ] && [ -n "${ANTHROPIC_API_KEY:-}" ] && [ -n "${LITELLM_LICENSE:-}" ] || { echo "missing secrets"; exit 1; }
set -a; . $R/secrets.env; set +a
mkdir -p $R/cfg $R/keys $R/logs $R/out
CFG=$R/cfg/$LEG.yaml
CFGSRC=$SRC; case $SRC in env|envval:*|unset) CFGSRC=unset;; esac
$R/cvenv/bin/python $R/gen_config.py $CFG $CFGSRC $RP "$CBS" "$MISSING" >/dev/null || exit 1
MKF=$R/keys/${TREE}${DBSUF}.mk
[ -s $MKF ] || { openssl rand -hex 24 | sed 's/^/sk-qa87-/' > $MKF; chmod 600 $MKF; }
export LITELLM_MASTER_KEY=$(cat $MKF)
export DATABASE_URL="postgresql://postgres:$PGPW@127.0.0.1:24130/qa87_${TREE}${DBSUF}"
if [ -z "$V1" ]; then export LITELLM_OTEL_V2=true; else unset LITELLM_OTEL_V2; fi
export OTEL_EXPORTER=otlp_http OTEL_ENDPOINT=http://127.0.0.1:24120 OTEL_SERVICE_NAME=qa87-$LEG
export MIXPANEL_PROJECT_TOKEN=qa87-dummy-token MIXPANEL_ENDPOINT=http://127.0.0.1:24142/v1/traces
export LANGFUSE_HOST=http://127.0.0.1:24150 LANGFUSE_PUBLIC_KEY=$LF_PK LANGFUSE_SECRET_KEY=$LF_SK
export ANTHROPIC_API_BASE=http://127.0.0.1:24140/a OPENAI_API_BASE=http://127.0.0.1:24140/o/
export LITELLM_ENABLE_ADMIN_MCP=true PROXY_BASE_URL=http://127.0.0.1:$PORT LITELLM_MCP_PUBLIC_URL=https://qa87.example.test
export TIMEOUT_WORKER_HEALTHCHECK=120
unset OTEL_IGNORE_CONTEXT_PROPAGATION PGPW LF_PG_PW LF_SALT LF_ENC LF_CH_PW LF_MINIO_PW LF_REDIS_PW LF_NEXTAUTH LF_USER_PW LF_PK LF_SK
case $SRC in env) export OTEL_IGNORE_CONTEXT_PROPAGATION=true;; envval:*) export OTEL_IGNORE_CONTEXT_PROPAGATION="${SRC#envval:}";; esac
cd $T || exit 1
.venv/bin/python -c 'import litellm.rust_bridge._rust' 2>/dev/null || { echo "rust module missing in $T"; exit 1; }
setsid nohup .venv/bin/litellm --config $CFG --port $PORT --num_workers 2 > $R/logs/$LEG.log 2>&1 < /dev/null &
PID=$!
echo $PID > $R/$LEG.pid
for i in $(seq 1 120); do
  sleep 2
  if curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/liveliness 2>/dev/null | grep -q 200; then
    echo "$LEG up pid=$PID port=$PORT after $((i*2))s tree=$T flag=$SRC"
    echo "$LEG env OTEL_IGNORE_CONTEXT_PROPAGATION count in proxy environ: $(tr '\0' '\n' < /proc/$PID/environ | grep -c '^OTEL_IGNORE_CONTEXT_PROPAGATION=') value=$(tr '\0' '\n' < /proc/$PID/environ | grep '^OTEL_IGNORE_CONTEXT_PROPAGATION=' | cut -d= -f2) LITELLM_OTEL_V2=$(tr '\0' '\n' < /proc/$PID/environ | grep -c '^LITELLM_OTEL_V2=true') TIMEOUT_WORKER_HEALTHCHECK=$(tr '\0' '\n' < /proc/$PID/environ | grep -c '^TIMEOUT_WORKER_HEALTHCHECK=')"
    grep -A1 '^environment_variables' $CFG || echo "(no environment_variables in config)"
    exit 0
  fi
  kill -0 $PID 2>/dev/null || { echo "$LEG died"; tail -40 $R/logs/$LEG.log; exit 1; }
done
echo "$LEG not healthy after 240s"; tail -40 $R/logs/$LEG.log; exit 1

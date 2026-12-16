#!/bin/bash
# phase4.sh <side base|fff0|head> <flag unset|true|false> <config> <label> <workers> <ddtrace 0|1> <script[:mode]>...
# Patches the worktree to base when asked, launches the proxy, runs each drive script, stops the proxy with SIGTERM
# to its master (graceful, like a container stop), then restores the tree and summarizes context errors in the log.
set -u
SIDE=$1 FLAG=$2 CFG=$3 LABEL=$4 WORKERS=$5 USE_DD=$6
shift 6
WT=/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd
RIG=/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd/.cvm-out/lpr
R4=$RIG/rb4b9
PATCH=/home/yucheng_berri_ai/w/wt-lit11969-lpr9-58ff91dd/.cvm-out/lpr/revert.patch
LOG=$R4/proxy-$LABEL.log

graceful_stop() {
  if [ -f "$R4/proxy.pid" ]; then
    PID=$(cat "$R4/proxy.pid")
    echo "shutdown: SIGTERM to master $PID at $(date -u +%H:%M:%S)"
    kill -TERM "$PID" 2>/dev/null
    i=0
    while [ $i -lt 60 ] && kill -0 -- "-$PID" 2>/dev/null; do sleep 1; i=$((i+1)); done
    if kill -0 -- "-$PID" 2>/dev/null; then
      echo "shutdown: process group still alive after 60s, KILL"
      kill -KILL -- "-$PID" 2>/dev/null
    else
      echo "shutdown: process group exited in ${i}s"
    fi
    rm -f "$R4/proxy.pid"
  fi
  for pid in $(/usr/bin/lsof -nP -tiTCP:15900 -sTCP:LISTEN); do kill -9 "$pid"; done
  until ! /usr/bin/lsof -nP -iTCP:15900 -sTCP:LISTEN >/dev/null 2>&1; do sleep 1; done
}
summarize() {
  [ -f "$LOG" ] || return
  echo "log-summary $LABEL:"
  for pat in "Failed to detach context" "was created in a different Context" "Token has already been used" \
             "Traceback (most recent call last)" "Setting attribute on ended span" "Waiting for application shutdown" \
             "Application shutdown complete" "Application startup complete" "Started server process" \
             "Exception in ASGI application" "lifespan" "Skipping OTel V2 FastAPI instrumentation" "Skipping FastAPI instrumentation"; do
    printf '  %-45s %s\n' "$pat" "$(grep -c -- "$pat" "$LOG")"
  done
  printf '  %-45s %s\n' "ctxerr probe lines" "$(wc -l < "$R4/ctxerr-$LABEL.log" 2>/dev/null | tr -d ' ')"
}
restore() {
  graceful_stop
  for f in $(cat "$RIG/patched-files.txt"); do cp "$RIG/headcopy/$f" "$WT/$f"; done
  echo "restore: status=[$(cd "$WT" && sha256sum -c --quiet "$RIG/head.sha256" 2>&1 | tr '\n' ' ')]"
  summarize
}
trap restore EXIT

cd "$R4" || exit 1
graceful_stop
if [ "$SIDE" = base ]; then
  (cd "$WT" && patch -p1 -s -i "$PATCH") || exit 1
elif [ "$SIDE" = fff0 ]; then
  (cd "$WT" && patch -p1 -s -i "$RIG/revert-fff0.patch") || exit 1
fi
echo "=== phase $LABEL side=$SIDE flag=$FLAG cfg=$CFG workers=$WORKERS ddtrace=$USE_DD $(date -u +%H:%M:%S) pwd=$(pwd)"
echo "head symbols: named_trace=$(grep -c 'def ignores_context_propagation' "$WT/litellm/integrations/otel/plumbing/named_trace.py") mount=$(grep -c 'class _WithoutCallerBaggage' "$WT/litellm/integrations/otel/mount.py") relay=$(grep -c 'def without_ignored_caller_trace_context' "$WT/litellm/proxy/pass_through_endpoints/pass_through_endpoints.py") preserving=$(grep -c 'preserving_trace_context' "$WT/litellm/proxy/pass_through_endpoints/pass_through_endpoints.py") plugin=$(grep -c 'without_ignored_caller_trace_context' "$WT/litellm/proxy/plugin_routes.py") admin=$(grep -c '_keep_sdk_spans_off_ignored_trace_context' "$WT/litellm/proxy/admin_mcp.py") proxytc=$(grep -c 'the_proxy_trace_context' "$WT/litellm/proxy/plugin_routes.py")"
"$WT/.venv/bin/python" -I "$R4/launch4.py" "$SIDE" "$FLAG" "$CFG" "$WORKERS" "$LOG" "$LABEL" "$USE_DD" || exit 1
for spec in "$@"; do
  SCRIPT=${spec%%:*}
  MODE=${spec#*:}
  [ "$MODE" = "$spec" ] && MODE=""
  NAME=$(basename "$SCRIPT" .py)
  OUT=$R4/result-$LABEL-$NAME.json
  echo "--- $SCRIPT mode=[$MODE] $(date -u +%H:%M:%S)"
  if [ -n "$MODE" ]; then
    perl -e 'alarm shift; exec @ARGV' 900 "$WT/.venv/bin/python" -I "$SCRIPT" "$LABEL" "$OUT" "$MODE"
  else
    perl -e 'alarm shift; exec @ARGV' 900 "$WT/.venv/bin/python" -I "$SCRIPT" "$LABEL" "$OUT"
  fi
  echo "--- $SCRIPT exit=$? $(date -u +%H:%M:%S)"
done

main() {
set -u
T=/home/yucheng_berri_ai/w/wt-lit11969-lpr8-a981637f
R=$T/.cvm-out/lpr
R4=$R/rb4b9
PG=lit11969-lpr8-pg
JG=lit11969-lpr8-jaeger
cd "$T" || return 1
HELPERS_STARTED=0
cleanup() {
  echo "=== cleanup $(date -u +%H:%M:%S)"
  if [ "$HELPERS_STARTED" = 1 ] && [ -f "$R4/helpers.pids" ]; then
    while read -r name pid; do kill "$pid" 2>/dev/null && echo "killed $name $pid"; done < "$R4/helpers.pids"
  fi
  sleep 2
  docker rm -f "$PG" "$JG" >/dev/null 2>&1 && echo "containers removed"
  "$T/.venv/bin/python" -I - "$R" <<'EOF'
import os, sys, pathlib
vals = [os.environ[k] for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_LICENSE") if os.environ.get(k)]
hits = []
for p in pathlib.Path(sys.argv[1]).rglob("*"):
    if p.is_file() and p.stat().st_size < 200_000_000:
        if any(v.encode() in p.read_bytes() for v in vals):
            hits.append(str(p))
            p.unlink()
print(f"secret-scan: {len(vals)} values, {len(hits)} files hit and deleted: {hits}")
EOF
  echo "ports left: $(ss -ltnH '( sport >= :15900 and sport <= :15999 )' | wc -l)"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
echo "=== X9 setup $(date -u +%H:%M:%S)"
busy=$(ss -ltnH '( sport >= :15900 and sport <= :15999 )' | wc -l)
[ "$busy" = 0 ] || { echo "ports busy: $busy"; exit 1; }
(cd "$T" && sha256sum -c --quiet "$R/head.sha256") || { echo "tree is not clean head"; exit 1; }
export PATH=$T/.venv/bin:$PATH
docker rm -f "$PG" "$JG" >/dev/null 2>&1
docker run -d --name "$PG" -e POSTGRES_USER=llmproxy -e POSTGRES_PASSWORD="${LPR_PG_PASSWORD}" -e POSTGRES_DB=litellm \
  -p 127.0.0.1:15901:5432 public.ecr.aws/docker/library/postgres:16 >/dev/null || exit 1
docker run -d --name "$JG" -e COLLECTOR_OTLP_ENABLED=true -p 127.0.0.1:15902:4318 -p 127.0.0.1:15903:16686 \
  quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null || exit 1
for i in $(seq 1 60); do docker exec "$PG" pg_isready -U llmproxy -d litellm >/dev/null 2>&1 && break; sleep 1; done
sleep 3
DATABASE_URL=postgresql://llmproxy:${LPR_PG_PASSWORD}@127.0.0.1:15901/litellm timeout 300 \
  prisma db push --schema litellm/proxy/schema.prisma --skip-generate --accept-data-loss > "$R/prisma-x9.log" 2>&1 \
  || { tail -20 "$R/prisma-x9.log"; exit 1; }
HELPERS_STARTED=1
(cd "$R4" && timeout 60 "$T/.venv/bin/python" -I "$R4/start_helpers4.py") || exit 1
cd "$R4" || exit 1
C=$R4/config.yaml; Y=$R4/config-yamlflag.yaml; SESS=$R4/drive_sess_x9.py
X9=s_chat_master,s_msgs,s_msgs_meta,s_msgs_tp,s_badchars,s_dup2,s_spaces,s_stream,s_aff,r_preservebag,r_preservebag_same,r_preserve,r_preserve_xpass,x_admin_list,x_admin_list_meta,x_admin_call,x_admin_call_meta,x_admin_call_meta_nohttp,x_admin_bad,x_admin_user,x_admin_master,x_admin_user_call_meta,m_meta_rpc,m_meta_rpc_nohttp,p_plug_full,p_plug_dup,after_alive
ph() { local label=$4; timeout 900 ./phase4.sh "$@" > "phase-$label.log" 2>&1; echo "phase $label exit=$? $(date -u +%H:%M:%S)"; }
ph base unset "$C" X9-base 4 0 "$SESS:$X9"
ph a807 true "$C" X9-a807-on 4 0 "$SESS:$X9"
ph head unset "$C" X9-head-off 4 0 "$SESS:$X9"
ph head false "$C" X9-head-false 4 0 "$SESS:$X9"
ph head true "$C" X9-head-on 4 0 "$SESS:$X9"
ph head unset "$Y" X9-head-yaml 4 0 "$SESS:$X9"
export LPR_V1=1
ph base true "$C" X9-V1-base-on 4 0 "$SESS:$X9"
ph head true "$C" X9-V1-head-on 4 0 "$SESS:$X9"
unset LPR_V1
echo "final tree check: [$(cd "$T" && sha256sum -c --quiet "$R/head.sha256" 2>&1 | tr '\n' ' ')]"
echo X9-DONE
}
main < /dev/null > /home/yucheng_berri_ai/w/wt-lit11969-lpr8-a981637f/.cvm-out/x9.log 2>&1
echo "x9 exit=$?"

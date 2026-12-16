#!/bin/bash
# VM legs for PR #58687 at fff09c31f6f against base e5256ac4abb and the last head a807954a501: A9 (flag off, false,
# env on, config on; a807 with the flag on), S9 (Sentry), V9 (OTel v1, flag unset and set), plus an import-order probe.
set -u
T=/home/yucheng_berri_ai/w/wt-lit11969-lpr8-a981637f
R=$T/.cvm-out/lpr
R4=$R/rb4b9
PG=lit11969-lpr8-pg
JG=lit11969-lpr8-jaeger
cd "$T" || exit 1
[ "$(pwd)" = "$T" ] || exit 1

HELPERS_STARTED=0
cleanup() {
  echo "=== cleanup $(date -u +%H:%M:%S)"
  if [ "$HELPERS_STARTED" = 1 ] && [ -f "$R4/helpers.pids" ]; then
    while read -r name pid; do kill "$pid" 2>/dev/null && echo "killed $name $pid"; done < "$R4/helpers.pids"
  fi
  sleep 2
  docker rm -f "$PG" "$JG" >/dev/null 2>&1 && echo "containers removed"
  rm -rf "$HOME/.cache/lpr8-11969-cargo"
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

echo "=== setup $(date -u +%H:%M:%S) host=$(hostname)"
busy=$(ss -ltnH '( sport >= :15900 and sport <= :15999 )' | wc -l)
[ "$busy" = 0 ] || { echo "ports 15900-15999 busy: $busy"; exit 1; }
mkdir -p "$R"
cp -r "$T/lprvm/." "$R/"
head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' | sed 's/^/sk-lprvm-/' > "$R/master.key"
(cd "$T" && sha256sum -c --quiet "$R/head.sha256") || { echo "tree is not clean head"; exit 1; }
which patch >/dev/null || { echo "no patch binary"; exit 1; }

echo "cvm-exec env: CARGO_TARGET_DIR=$CARGO_TARGET_DIR UV_PYTHON=${UV_PYTHON:-}"
ls -la litellm/rust_bridge/*.so 2>&1
if ! .venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12)' 2>/dev/null; then
  echo "venv is not 3.12, rebuilding"; rm -rf .venv
fi
if .venv/bin/python -c 'import litellm.rust_bridge._rust, dotenv, sentry_sdk' 2>/dev/null; then
  echo "--- venv from cvm-exec sync is 3.12 and imports the Rust module; no rebuild $(date -u +%H:%M:%S)"
else
  echo "--- uv sync with own cargo dir $(date -u +%H:%M:%S)"
  CARGO_TARGET_DIR=$HOME/.cache/lpr8-11969-cargo timeout 1800 uv sync -q --frozen --python 3.12 --reinstall-package litellm \
    --group ci --group proxy-dev --extra google --extra proxy --extra semantic-router || { echo "uv sync failed"; exit 1; }
  cat uv.lock pyproject.toml | sha256sum | cut -c1-16 > .venv/.cvm-lock-sha
fi
ls -la litellm/rust_bridge/*.so 2>&1
rm -rf "$HOME/.cache/lpr8-11969-cargo"
export PATH=$T/.venv/bin:$PATH
.venv/bin/python -c 'import litellm.rust_bridge._rust, sentry_sdk, a2a, mcp, dotenv, websockets, sys; print("imports ok", sys.version.split()[0], "sentry", sentry_sdk.VERSION)' || exit 1

echo "--- containers $(date -u +%H:%M:%S)"
docker rm -f "$PG" "$JG" >/dev/null 2>&1
docker run -d --name "$PG" -e POSTGRES_USER=llmproxy -e POSTGRES_PASSWORD="${LPR_PG_PASSWORD}" -e POSTGRES_DB=litellm \
  -p 127.0.0.1:15901:5432 public.ecr.aws/docker/library/postgres:16 >/dev/null || exit 1
docker run -d --name "$JG" -e COLLECTOR_OTLP_ENABLED=true -p 127.0.0.1:15902:4318 -p 127.0.0.1:15903:16686 \
  quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null || exit 1
for i in $(seq 1 60); do docker exec "$PG" pg_isready -U llmproxy -d litellm >/dev/null 2>&1 && break; sleep 1; done
sleep 3
timeout 300 prisma generate --schema litellm/proxy/schema.prisma > "$R/prisma-generate.log" 2>&1 || { tail -20 "$R/prisma-generate.log"; exit 1; }
DATABASE_URL=postgresql://llmproxy:${LPR_PG_PASSWORD}@127.0.0.1:15901/litellm timeout 300 \
  prisma db push --schema litellm/proxy/schema.prisma --skip-generate --accept-data-loss > "$R/prisma.log" 2>&1 \
  || { tail -20 "$R/prisma.log"; exit 1; }
tail -2 "$R/prisma.log"

echo "--- helpers $(date -u +%H:%M:%S)"
HELPERS_STARTED=1
(cd "$R4" && timeout 60 "$T/.venv/bin/python" -I "$R4/start_helpers4.py") || exit 1
chmod +x "$R4/phase4.sh"

cd "$R4" || exit 1
C=$R4/config.yaml; Y=$R4/config-yamlflag.yaml; S=$R4/config-sentry.yaml
SESS=$R4/drive_sess.py; BAG=$R4/drive_bag.py
NEWRL=r_hdrtpts_same,r_hdrtpts_samets_diff,r_hdrtpts_same_nots,r_hdrtpts_diff,r_hdrtpts_none,r_plainhdrtpts_same,r_plainhdrtpts_samets_diff,r_plainhdrtpts_same_nots,r_plainhdrtpts_diff,r_plainhdrtpts_none,r_hdrts_tpts,r_hdrts_tp,r_hdrts_ts,r_hdrts_none,r_plainhdrts_tpts,r_plainhdrts_tp,r_plainhdrts_ts,r_plainhdrts_none,r_hdrtpts_xpass,r_hdrtpts_malformed,r_hdrtp_same_ts,r_hdrtp_none,r_plainhdrtp_same_ts,r_forward_ts,r_forward_tsonly,r_forward_ts_malformed,r_plain_ts,r_preserve_ts,r_preserve_hdr_upper,r_xpass_tp_own,r_xpass_tp_own_ts,r_xpass_tp_other,r_xpass_tp_other_ts,r_xpass_tp_only,r_xpass_ts_only,r_plain_xpass_tp_own,r_plain_xpass_tp_other,r_preserve_xpass_tp,r_anthropic_ts,r_anthropic_xpass_tp_own,r_anthropic_xpass_tp_other,r_dup_ts,r_preserve_dup_ts,r_cursor_ts
NEW9=r_preservenf,r_preservenf_xpass,r_preservebag,r_preservebag_same,r_preserve_xpass_only,r_preserve_notp,p_plug_full,p_plug_none,p_plug_get,p_plug_bagonly,p_plug_upper,p_plug_nonadmin,p_plug_missing,p_plug_dup,x_admin_list,x_admin_list_meta,x_admin_call,x_admin_call_meta,x_admin_call_meta_nohttp,x_admin_bad,x_admin_user,m_meta_rpc,m_meta_rpc_nohttp
NEWMA=m_tpx_rest,m_tps_rest,m_tps_rest_same,m_tpx_rest_none,m_tpx_rpc,m_tps_rpc,m_tps_rpc_same,a_tpstatic,a_tpstatic_same,a_tpstatic_none,a_tpextra,a_tpextra_none
RL=r_forward,r_forward_notp,r_xpass,r_xpass_only,r_xpass_same,r_hdrbag,r_hdrbag_none,r_hdrbag_same,r_hdrbag_xpass,r_plainhdr,r_plainhdr_same,r_plain,r_plain_xpass,r_preserve,r_preserve_xpass,r_upper,r_hostile_long,r_hostile_malformed,r_tp_only,r_hdrtp_same,r_hdrtp_diff,r_plainhdrtp_same,r_plainhdrtp_diff,r_stream,r_dup,r_nonascii,r_anthropic,r_anthropic_xpass,r_anthropic_none,r_anthropic_nonascii,r_cursor,t_relay,$NEWRL
MA=m_echo_rest,m_extra_rest,m_static_rest,m_extra_rpc,m_static_rpc,m_extra_rpc_none,a_static,a_extra,a_static_none,$NEWMA,$NEW9
SC=$RL,$MA,s_chat,s_chat_tp,s_msgs,s_hdr,t_chat,after_alive
ph() { local label=$4; timeout 1500 ./phase4.sh "$@" > "phase-$label.log" 2>&1; echo "phase $label exit=$? $(date -u +%H:%M:%S)"; }

imp() {
  local side=$1
  if [ "$side" = base ]; then (cd "$T" && patch -p1 -s -i "$R/revert.patch") || return 1; fi
  for mod in litellm.proxy.plugin_routes litellm.proxy.pass_through_endpoints.pass_through_endpoints litellm.proxy.admin_mcp litellm.proxy.proxy_server; do
    out=$(cd "$R4" && PYTHONPATH="$T" timeout 300 "$T/.venv/bin/python" -I -c "import sys, time; t=time.time(); import $mod; print(f'{time.time()-t:.1f}s', len(sys.modules))" 2>&1 | tail -1)
    echo "import-probe side=$side first-import=$mod -> $out"
  done
  for f in $(cat "$R/patched-files.txt"); do cp "$R/headcopy/$f" "$T/$f"; done
  echo "import-probe restore: [$(cd "$T" && sha256sum -c --quiet "$R/head.sha256" 2>&1 | tr '\n' ' ')]"
}
imp head
imp base
ph base unset "$C" A9-base 4 0 "$SESS" "$BAG"
ph a807 true "$C" A9-a807-on 4 0 "$SESS"
ph head unset "$C" A9-head-off 4 0 "$SESS" "$BAG"
ph head false "$C" A9-head-false 4 0 "$SESS"
ph head true "$C" A9-head-on 4 0 "$SESS" "$BAG"
ph head unset "$Y" A9-head-yaml 4 0 "$SESS"
export SENTRY_DSN=http://lprpublickey@127.0.0.1:15951/1
ph base unset "$S" S9-base 4 0 "$SESS:$SC"
ph head unset "$S" S9-head-off 4 0 "$SESS:$SC"
ph head true "$S" S9-head-on 4 0 "$SESS:$SC"
unset SENTRY_DSN
export LPR_V1=1
ph base unset "$C" V9-base-off 4 0 "$SESS:$SC"
ph head unset "$C" V9-head-off 4 0 "$SESS:$SC"
ph base true "$C" V9-base-on 4 0 "$SESS:$SC"
ph head true "$C" V9-head-on 4 0 "$SESS:$SC"
unset LPR_V1
echo "final tree check: [$(cd "$T" && sha256sum -c --quiet "$R/head.sha256" 2>&1 | tr '\n' ' ')]"
echo VM-ALL-DONE

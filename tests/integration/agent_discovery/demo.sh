#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root"
unset DATABASE_URL DATABASE_URL_READ_REPLICA LITELLM_DISCOVERY_SOURCES DISCOVERY_VIEW_TOKEN DISCOVERY_SERVICE_URL DISCOVERY_UI_SOURCE
if [[ "${1:-}" != --hold ]]; then
    export DISCOVERY_ADMIN_TOKEN=$(python -c 'import secrets;print(secrets.token_hex(24))')
else
    : "${DISCOVERY_ADMIN_TOKEN:?Set a disposable admin token before --hold}"
fi
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost"
export PATH="$(python -c 'import pgserver,pathlib;print(pathlib.Path(pgserver.__file__).parent/"pginstall/bin")'):$PATH"
export PGUSER=discovery_demo PGPORT=56347 PGHOST=127.0.0.1 PGDATABASE=discovery_test
export DISCOVERY_TEST_DB=disposable DISABLE_SCHEMA_UPDATE=true LITELLM_LOCAL_MODEL_COST_MAP=True
export DISCOVERY_DATABASE_URL="postgresql://$PGUSER@$PGHOST:$PGPORT/$PGDATABASE"
export LITELLM_MASTER_KEY="sk-$(python -c 'import secrets;print(secrets.token_hex(24))')"
for tool in initdb pg_ctl psql curl; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
temp=$(mktemp -d)
children=()
cleanup() {
    for pid in "${children[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    if [[ -f "$temp/db/postmaster.pid" ]]; then
        pg_ctl -D "$temp/db" stop -m fast >/dev/null || return 1
    fi
    rm -rf -- "$temp"
}
trap cleanup EXIT
export CONFIG_FILE_PATH="$temp/config.yaml" DISCOVERY_TEST_PAUSE="$temp/pause"
python - <<'PY'
import socket
for port in [4872, 4873, 4874, 56347]:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
PY
initdb -D "$temp/db" -U "$PGUSER" -A trust -E UTF8 --no-locale >/dev/null
echo "unix_socket_directories = ''" >> "$temp/db/postgresql.conf"
pg_ctl -D "$temp/db" -o "-p $PGPORT -h $PGHOST -F" -l "$temp/pg.log" start >/dev/null
createdb "$PGDATABASE"
psql -1 -v ON_ERROR_STOP=1 -q -f "$root/litellm/proxy-extras/litellm_proxy_extras/migrations/20261105000000_scheduled_job_runs/migration.sql"
cd "$temp"
if [[ "${1:-}" == --suite ]]; then
    python -m pytest --noconftest -q "$root/tests/unit/proxy/agent_endpoints/test_discovery_contracts.py" "$here"
    exit
fi
cat > "$CONFIG_FILE_PATH" <<'YAML'
model_list:
  - model_name: discovery-control
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: dummy
      api_base: http://127.0.0.1:4873/v1
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  store_model_in_db: false
  disable_spend_logs: true
litellm_settings:
  telemetry: false
  num_retries: 0
YAML
wait_ready() {
    for _ in $(seq 1 450); do
        if curl --noproxy '*' -fs -o /dev/null "http://127.0.0.1:$1"; then return 0; fi
        kill -0 "$2" 2>/dev/null || break
        sleep .5
    done
    tail -20 "$3" >&2
    exit 1
}
python -m uvicorn litellm.proxy.proxy_server:app --port 4872 --host 127.0.0.1 --no-access-log >"$temp/proxy" 2>&1 &
children+=("$!")
wait_ready 4872/health/liveliness "$!" "$temp/proxy"
python "$here/fixture.py" model >"$temp/model" 2>&1 &
children+=("$!")
wait_ready 4873/engines "$!" "$temp/model"
python "$here/fixture.py" >"$temp/worker" 2>&1 &
children+=("$!")
for _ in $(seq 1 450); do
    if curl --noproxy '*' -s -o /dev/null http://127.0.0.1:4874/v1/discovery/resources; then break; fi
    kill -0 "${children[2]}" || { tail -20 "$temp/worker" >&2; exit 1; }
    sleep .5
done
python -u "$here/benchmark.py" "$@" || { result=$?; tail -n 15 "$temp/worker" "$temp/proxy" >&2; exit "$result"; }

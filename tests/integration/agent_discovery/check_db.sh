#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root"
unset DATABASE_URL DATABASE_URL_READ_REPLICA LITELLM_DISCOVERY_SOURCES
export PATH="$(python -c 'import pgserver,pathlib;print(pathlib.Path(pgserver.__file__).parent/"pginstall/bin")'):$PATH"
export PGUSER=discovery_demo PGPORT=56347 PGHOST=127.0.0.1 PGDATABASE=discovery_test
export DISCOVERY_TEST_DB=disposable DISABLE_SCHEMA_UPDATE=true LITELLM_LOCAL_MODEL_COST_MAP=True
export DISCOVERY_DATABASE_URL="postgresql://$PGUSER@$PGHOST:$PGPORT/$PGDATABASE"
for tool in initdb pg_ctl psql; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
temp=$(mktemp -d)
cleanup() {
    if [[ -f "$temp/db/postmaster.pid" ]]; then
        pg_ctl -D "$temp/db" stop -m fast >/dev/null || return 1
    fi
    rm -rf -- "$temp"
}
trap cleanup EXIT
python - <<'PY'
import socket
for port in [56347]:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
PY
initdb -D "$temp/db" -U "$PGUSER" -A trust -E UTF8 --no-locale >/dev/null
echo "unix_socket_directories = ''" >> "$temp/db/postgresql.conf"
pg_ctl -D "$temp/db" -o "-p $PGPORT -h $PGHOST -F" -l "$temp/pg.log" start >/dev/null
createdb "$PGDATABASE"
cd "$temp"
python "$here/prove.py"
node "$here/verify.mjs"
python -m pytest --noconftest -q "$root/tests/unit/proxy/agent_endpoints/test_discovery_contracts.py" "$here/test_store.py" "$here/test_api.py" "$here/test_inventory.py"

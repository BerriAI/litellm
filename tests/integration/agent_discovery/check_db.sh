#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root"
unset DATABASE_URL DATABASE_URL_READ_REPLICA LITELLM_DISCOVERY_SOURCES
export PATH="$(python -c 'import pgserver,pathlib;print(pathlib.Path(pgserver.__file__).parent/"pginstall/bin")'):$PATH"
export PGUSER=discovery_demo PGPORT=56347 PGDATABASE=discovery_test
export DISCOVERY_TEST_DB=disposable DISABLE_SCHEMA_UPDATE=true LITELLM_LOCAL_MODEL_COST_MAP=True
for tool in initdb pg_ctl psql; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
temp=$(mktemp -d /tmp/shrey-a2a-demo-db.XXXXXXXX)
export PGHOST="$temp"
export DISCOVERY_DATABASE_URL="postgresql://$PGUSER@localhost:$PGPORT/$PGDATABASE?host=$PGHOST"
cleanup() {
    if [[ -f "$temp/db/postmaster.pid" ]]; then
        pg_ctl -D "$temp/db" stop -m fast >/dev/null || return 1
    fi
    rm -rf -- "$temp"
}
trap cleanup EXIT
initdb -D "$temp/db" -U "$PGUSER" --auth-local=trust --auth-host=reject -E UTF8 --no-locale >/dev/null
pg_ctl -D "$temp/db" -o "-p $PGPORT -k $PGHOST -c listen_addresses='' -F" -l "$temp/pg.log" start >/dev/null
createdb "$PGDATABASE"
cd "$temp"
python "$here/prove.py"
node "$here/verify.mjs"
python -m pytest --noconftest -q "$root/tests/unit/proxy/agent_endpoints/test_discovery_contracts.py" "$here/test_store.py" "$here/test_api.py" "$here/test_inventory.py"

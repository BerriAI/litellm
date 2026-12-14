#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
sql="$root/litellm/proxy/agent_discovery"
export PATH="$(python -c 'import pgserver,pathlib;print(pathlib.Path(pgserver.__file__).parent/"pginstall/bin")'):$PATH"
temp=$(mktemp -d)
cleanup() {
    if [[ -f "$temp/db/postmaster.pid" ]]; then
        pg_ctl -D "$temp/db" stop -m fast >/dev/null || return 1
    fi
    rm -rf -- "$temp"
}
trap cleanup EXIT
export PGHOST="$temp" PGUSER=discovery_demo PGDATABASE=postgres
initdb -D "$temp/db" -U "$PGUSER" --auth-host=reject --auth-local=trust --no-locale -E UTF8 >/dev/null
pg_ctl -D "$temp/db" -o "-k $temp -c listen_addresses='' -F" -l "$temp/log" start >/dev/null
apply() { psql -X -q -1 -v ON_ERROR_STOP=1 -f "$sql/$1.sql" >/dev/null; }
export PGOPTIONS='-c client_min_messages=warning'
jobs=()
for i in {1..4}; do apply schema & jobs+=("$!"); done
for job in "${jobs[@]}"; do wait "$job"; done
psql -Xq -v ON_ERROR_STOP=1 <<'SQL'
BEGIN;
INSERT INTO discovery.source (name, definition, managed) VALUES ('pending', '{}', false);
DO $$
DECLARE
    before_failure uuid := (SELECT resources FROM discovery.publication);
BEGIN
    UPDATE discovery.source SET active_scan = NULL, published_at = NULL, needs_refresh = true,
        last_error = 'unavailable' WHERE name = 'pending';
    IF (SELECT resources FROM discovery.publication) IS DISTINCT FROM before_failure THEN
        RAISE EXCEPTION 'An unpublished failure invalidated resource cursors';
    END IF;
    UPDATE discovery.source SET active_scan = gen_random_uuid(), published_at = now(), needs_refresh = false
        WHERE name = 'pending';
    IF (SELECT resources FROM discovery.publication) = before_failure THEN
        RAISE EXCEPTION 'A new publication must invalidate resource cursors';
    END IF;
END
$$;
ROLLBACK;
SQL
value=$(psql -XAtc 'select generation from discovery.publication')
test -n "$value"
apply rollback
if apply schema 2>"$temp/blocked"; then exit 1; fi
grep -q 'Restore the retained' "$temp/blocked"
psql -Xqc 'ALTER SCHEMA discovery_retained RENAME TO discovery'
apply schema
test "$(psql -XAtc 'select generation from discovery.publication')" = "$value"
createdb shrey-a2a-demo-existing
export PGDATABASE=shrey-a2a-demo-existing
psql -Xqc 'CREATE SCHEMA discovery; CREATE TABLE discovery.agent(id int)'
if apply schema 2>"$temp/blocked"; then exit 1; fi
grep -q 'dedicated empty' "$temp/blocked"
if apply rollback 2>"$temp/blocked"; then exit 1; fi
test "$(psql -XAtc "select count(*) from pg_tables where schemaname='discovery'")" = 1
echo 'Concurrent install, recovery and namespace checks passed'

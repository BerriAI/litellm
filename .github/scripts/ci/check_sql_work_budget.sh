#!/usr/bin/env bash
set -euo pipefail

psql_args=(--no-psqlrc --set=ON_ERROR_STOP=1 --dbname="${DATABASE_URL:?}")
query_root=litellm/rust/crates/repositories/src

seed_end_users() {
    psql "${psql_args[@]}" --set=first="$1" --set=last="$2" <<'SQL'
INSERT INTO "LiteLLM_EndUserTable" (user_id, blocked)
SELECT 'end_user_' || n, n = 1 FROM generate_series(:first, :last) AS n;
ANALYZE "LiteLLM_EndUserTable";
SQL
}

measure() {
    local query="$1" arguments="$2"
    {
        printf 'PREPARE workload AS\n'
        cat "$query_root/$query"
        printf '\n;\nEXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) EXECUTE workload(%s);\n' "$arguments"
    } | psql "${psql_args[@]}" --quiet --tuples-only --no-align | jq -ce '
        .[0].Plan | {
            rows: ."Actual Rows",
            filtered: ([.. | objects | (."Rows Removed by Filter" // 0) * (."Actual Loops" // 0)] | add),
            buffers: (."Shared Hit Blocks" + ."Shared Read Blocks")
        }
    '
}

seed_end_users 1 100000
queries=('end_user/queries/find_restricted_end_user_ids.sql 5001 1')
small=()
for entry in "${queries[@]}"; do
    read -r query arguments expected_rows <<< "$entry"
    small+=("$(measure "$query" "$arguments")")
done

seed_end_users 100001 1000000
for index in "${!queries[@]}"; do
    read -r query arguments expected_rows <<< "${queries[index]}"
    large=$(measure "$query" "$arguments")
    printf '%s\n  100,000: %s\n  1,000,000: %s\n' "$query" "${small[index]}" "$large"
    if ! jq -en --argjson small "${small[index]}" --argjson large "$large" --argjson rows "$expected_rows" '
        $small.rows == $rows and $large.rows == $rows and
        $large.filtered <= $small.filtered + 64 and $large.buffers <= $small.buffers + 256
    ' >/dev/null; then
        printf 'Query returned the wrong number of rows or exceeded its growth budget of 64 filtered rows and 256 shared buffers.\n' >&2
        exit 1
    fi
done

#!/usr/bin/env bash
set -euo pipefail

psql_args=(--no-psqlrc --set=ON_ERROR_STOP=1 --dbname="${DATABASE_URL:?}")
query_root=litellm/rust/crates/repositories/src
delivery_repo=litellm/repositories/accounting_delivery_repository.py

seed_end_users() {
    psql "${psql_args[@]}" --set=first="$1" --set=last="$2" <<'SQL'
INSERT INTO "LiteLLM_EndUserTable" (user_id, blocked)
SELECT 'end_user_' || n, n = 1 FROM generate_series(:first, :last) AS n;
ANALYZE "LiteLLM_EndUserTable";
SQL
}

seed_spend_log_deliveries() {
    psql "${psql_args[@]}" --set=first="$1" --set=last="$2" <<'SQL'
INSERT INTO "LiteLLM_SpendLogDelivery" (
    delivery_id,
    request_id,
    state,
    accounting_payload,
    is_batch,
    attempts,
    next_attempt_at,
    applied_at,
    created_at
)
SELECT
    'delivery_' || n,
    'request_' || n,
    CASE
        WHEN n <= 5 THEN 'pending'::"AccountingDeliveryState"
        WHEN n <= 15 THEN 'applied'::"AccountingDeliveryState"
        WHEN n % 2 = 0 THEN 'pending'::"AccountingDeliveryState"
        ELSE 'applied'::"AccountingDeliveryState"
    END,
    '{}'::jsonb,
    n BETWEEN 6 AND 10,
    CASE
        WHEN n <= 5 THEN 1
        WHEN n > 15 AND n % 4 = 2 THEN 1
        ELSE 0
    END,
    CASE
        WHEN n <= 5 THEN (NOW() AT TIME ZONE 'UTC') - interval '2 minutes'
        WHEN n BETWEEN 11 AND 15 THEN (NOW() AT TIME ZONE 'UTC') - interval '3 days'
        WHEN n > 15 AND n % 4 = 2 THEN (NOW() AT TIME ZONE 'UTC') - interval '2 minutes'
        WHEN n > 15 AND n % 4 = 0 THEN (NOW() AT TIME ZONE 'UTC') - interval '1 minute'
        ELSE (NOW() AT TIME ZONE 'UTC')
    END,
    CASE
        WHEN n BETWEEN 6 AND 10 THEN (NOW() AT TIME ZONE 'UTC')
        WHEN n BETWEEN 11 AND 15 THEN (NOW() AT TIME ZONE 'UTC') - interval '3 days'
        WHEN n > 15 AND n % 2 = 1 THEN (NOW() AT TIME ZONE 'UTC')
        ELSE NULL
    END,
    (NOW() AT TIME ZONE 'UTC') - interval '1 minute'
FROM generate_series(:first, :last) AS n;
ANALYZE "LiteLLM_SpendLogDelivery";
SQL
}

extract_delivery_sql() {
    python3 - "$delivery_repo" "$1" <<'PY'
import ast
import sys
from pathlib import Path

tree = ast.parse(Path(sys.argv[1]).read_text())
name = sys.argv[2]

if name == "cleanup_applied":
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "cleanup_applied":
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "execute_raw"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str)
                ):
                    print(call.args[0].value)
                    raise SystemExit(0)
else:
    for node in tree.body:
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
        if target == name and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            print(node.value.value)
            raise SystemExit(0)

raise SystemExit(f"Could not find SQL {name!r} in {sys.argv[1]}")
PY
}

measure_sql() {
    local sql="$1" arguments="$2" plan_mode="${3:-auto}"
    {
        printf 'BEGIN;\nSET LOCAL plan_cache_mode = %s;\nPREPARE workload AS\n%s\n;\n' "$plan_mode" "$sql"
        if [[ -n "$arguments" ]]; then
            printf 'EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) EXECUTE workload(%s);\n' "$arguments"
        else
            printf 'EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) EXECUTE workload;\n'
        fi
        printf 'ROLLBACK;\n'
    } | psql "${psql_args[@]}" --quiet --tuples-only --no-align | jq -ce '
        .[0].Plan | {
            rows: ."Actual Rows",
            filtered: ([.. | objects | (."Rows Removed by Filter" // 0) * (."Actual Loops" // 0)] | add),
            buffers: (."Shared Hit Blocks" + ."Shared Read Blocks")
        }
    '
}

measure_file() {
    local query="$1" arguments="$2"
    measure_sql "$(cat "$query_root/$query")" "$arguments"
}

assert_budget() {
    local label="$1" small="$2" large="$3" expected_rows="$4"
    printf '%s\n  100,000: %s\n  1,000,000: %s\n' "$label" "$small" "$large"
    if ! jq -en --argjson small "$small" --argjson large "$large" --argjson rows "$expected_rows" '
        $small.rows == $rows and $large.rows == $rows and
        $large.filtered <= $small.filtered + 64 and $large.buffers <= $small.buffers + 256
    ' >/dev/null; then
        printf 'Query %s returned the wrong number of rows or exceeded its growth budget of 64 filtered rows and 256 shared buffers.\n' "$label" >&2
        exit 1
    fi
}

seed_end_users 1 100000
queries=('end_user/queries/find_restricted_end_user_ids.sql 5001 1')
small=()
for entry in "${queries[@]}"; do
    read -r query arguments expected_rows <<< "$entry"
    small+=("$(measure_file "$query" "$arguments")")
done

seed_end_users 100001 1000000
for index in "${!queries[@]}"; do
    read -r query arguments expected_rows <<< "${queries[index]}"
    large=$(measure_file "$query" "$arguments")
    assert_budget "$query" "${small[index]}" "$large" "$expected_rows"
done

seed_spend_log_deliveries 1 100000
delivery_queries=(
    '_CLAIM_RETRY|500|500|force_generic_plan'
    '_CLAIM_FRESH|500|500|force_generic_plan'
    '_STORAGE||1|force_generic_plan'
    'cleanup_applied|1, 1000|0|auto'
)
delivery_sqls=()
delivery_small=()
for entry in "${delivery_queries[@]}"; do
    IFS='|' read -r name arguments expected_rows plan_mode <<< "$entry"
    sql=$(extract_delivery_sql "$name")
    delivery_sqls+=("$sql")
    delivery_small+=("$(measure_sql "$sql" "$arguments" "$plan_mode")")
done

seed_spend_log_deliveries 100001 1000000
for index in "${!delivery_queries[@]}"; do
    IFS='|' read -r name arguments expected_rows plan_mode <<< "${delivery_queries[index]}"
    large=$(measure_sql "${delivery_sqls[index]}" "$arguments" "$plan_mode")
    assert_budget "accounting_delivery_repository.$name" "${delivery_small[index]}" "$large" "$expected_rows"
done

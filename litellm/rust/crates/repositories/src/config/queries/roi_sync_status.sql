SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT param_value,
        to_char(last_run_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"') AS last_run_at, last_run_at < (NOW() AT TIME ZONE 'UTC') - INTERVAL '60 seconds' AS expired
    FROM "LiteLLM_Config" WHERE param_name = $1
) AS result

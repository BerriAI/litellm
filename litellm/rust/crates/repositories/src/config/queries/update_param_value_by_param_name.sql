UPDATE "LiteLLM_Config" AS r
SET "param_value" = $2
WHERE r."param_name" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

INSERT INTO "LiteLLM_Config" AS r ("param_name", "param_value")
VALUES ($1, $2)
ON CONFLICT ("param_name") DO UPDATE
SET "param_value" = EXCLUDED."param_value"
RETURNING to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

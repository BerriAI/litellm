INSERT INTO "LiteLLM_Config" AS r ("param_name", "param_value")
SELECT v."param_name",
        ($1::jsonb ->> 'param_value')::jsonb
FROM jsonb_populate_record(NULL::"LiteLLM_Config", $1::jsonb) AS v
ON CONFLICT ("param_name") DO UPDATE
SET ("last_run_at") = (
    SELECT CASE WHEN $2::jsonb ? 'last_run_at' THEN v."last_run_at" ELSE r."last_run_at" END
    FROM jsonb_populate_record(NULL::"LiteLLM_Config", $2::jsonb) AS v
)
RETURNING to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

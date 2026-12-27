INSERT INTO "LiteLLM_Config" AS r ("param_name", "last_run_at", "reload_revision")
VALUES ($1, ($2::timestamptz AT TIME ZONE 'UTC'), $3)
ON CONFLICT ("param_name") DO UPDATE
SET "last_run_at" = EXCLUDED."last_run_at",
    "reload_revision" = r."reload_revision" + $4
RETURNING to_jsonb(r) || jsonb_build_object(
    'param_value', r."param_value"::text,
    'last_run_at', to_char(r."last_run_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

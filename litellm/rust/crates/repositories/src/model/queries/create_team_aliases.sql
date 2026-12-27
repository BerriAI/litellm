INSERT INTO "LiteLLM_ModelTable" AS r (aliases, created_by, updated_by, created_at, updated_at)
SELECT $1::text::jsonb, $2, $2, date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC', date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
RETURNING (to_jsonb(r) - 'aliases') || jsonb_build_object(
    'model_aliases', r."aliases"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

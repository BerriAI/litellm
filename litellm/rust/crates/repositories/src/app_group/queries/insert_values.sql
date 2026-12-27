INSERT INTO "LiteLLM_AppGroupTable" AS r ("name", "description", "metadata", "budget_id", "created_by", "updated_by", "app_group_id", "updated_at")
SELECT v."name",
        v."description",
        ($1::jsonb ->> 'metadata')::jsonb,
        v."budget_id",
        v."created_by",
        v."updated_by",
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_AppGroupTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

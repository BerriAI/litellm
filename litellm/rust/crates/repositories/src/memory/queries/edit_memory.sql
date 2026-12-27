UPDATE "LiteLLM_MemoryTable" AS r
SET ("value", "metadata", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'value' THEN v."value" ELSE r."value" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_MemoryTable", $2::jsonb) AS v
)
WHERE r."memory_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'embedding', COALESCE(to_jsonb(r."embedding"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

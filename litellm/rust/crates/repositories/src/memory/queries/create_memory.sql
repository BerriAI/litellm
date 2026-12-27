INSERT INTO "LiteLLM_MemoryTable" AS r ("key", "value", "user_id", "team_id", "created_by", "updated_by", "metadata", "memory_id", "updated_at")
SELECT v."key",
        v."value",
        v."user_id",
        v."team_id",
        v."created_by",
        v."updated_by",
        ($1::jsonb ->> 'metadata')::jsonb,
        gen_random_uuid()::text,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_MemoryTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'embedding', COALESCE(to_jsonb(r."embedding"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

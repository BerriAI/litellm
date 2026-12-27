INSERT INTO "LiteLLM_TagTable" AS r ("tag_name", "description", "models", "model_info", "spend", "budget_id", "created_at", "created_by", "updated_at")
SELECT v."tag_name",
        v."description",
        v."models",
        ($1::jsonb ->> 'model_info')::jsonb,
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE 0.0 END,
        v."budget_id",
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_TagTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_info', r."model_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

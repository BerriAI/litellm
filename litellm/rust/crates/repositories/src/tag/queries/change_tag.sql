UPDATE "LiteLLM_TagTable" AS r
SET ("description", "models", "model_info", "spend", "budget_id", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'model_info' THEN ($2::jsonb ->> 'model_info')::jsonb ELSE r."model_info" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_TagTable", $2::jsonb) AS v
)
WHERE r."tag_name" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_info', r."model_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

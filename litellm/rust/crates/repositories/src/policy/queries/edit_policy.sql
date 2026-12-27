UPDATE "LiteLLM_PolicyTable" AS r
SET ("policy_name", "inherit", "description", "guardrails_add", "guardrails_remove", "condition", "pipeline", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'policy_name' THEN v."policy_name" ELSE r."policy_name" END,
        CASE WHEN $2::jsonb ? 'inherit' THEN v."inherit" ELSE r."inherit" END,
        CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'guardrails_add' THEN v."guardrails_add" ELSE r."guardrails_add" END,
        CASE WHEN $2::jsonb ? 'guardrails_remove' THEN v."guardrails_remove" ELSE r."guardrails_remove" END,
        CASE WHEN $2::jsonb ? 'condition' THEN ($2::jsonb ->> 'condition')::jsonb ELSE r."condition" END,
        CASE WHEN $2::jsonb ? 'pipeline' THEN ($2::jsonb ->> 'pipeline')::jsonb ELSE r."pipeline" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_PolicyTable", $2::jsonb) AS v
)
WHERE r."policy_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'published_at', to_char(r."published_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'production_at', to_char(r."production_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'guardrails_add', COALESCE(to_jsonb(r."guardrails_add"), '[]'::jsonb),
    'guardrails_remove', COALESCE(to_jsonb(r."guardrails_remove"), '[]'::jsonb),
    'condition', r."condition"::text,
    'pipeline', r."pipeline"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"

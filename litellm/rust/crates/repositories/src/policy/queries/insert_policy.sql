INSERT INTO "LiteLLM_PolicyTable" AS r ("policy_id", "policy_name", "version_number", "version_status", "parent_version_id", "is_latest", "published_at", "production_at", "inherit", "description", "guardrails_add", "guardrails_remove", "condition", "pipeline", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'policy_id' THEN v."policy_id" ELSE gen_random_uuid()::text END,
        v."policy_name",
        CASE WHEN $1::jsonb ? 'version_number' THEN v."version_number" ELSE 1 END,
        CASE WHEN $1::jsonb ? 'version_status' THEN v."version_status" ELSE 'production' END,
        v."parent_version_id",
        CASE WHEN $1::jsonb ? 'is_latest' THEN v."is_latest" ELSE true END,
        v."published_at",
        v."production_at",
        v."inherit",
        v."description",
        CASE WHEN $1::jsonb ? 'guardrails_add' THEN v."guardrails_add" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'guardrails_remove' THEN v."guardrails_remove" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'condition' THEN ($1::jsonb ->> 'condition')::jsonb ELSE '{}'::jsonb END,
        ($1::jsonb ->> 'pipeline')::jsonb,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_PolicyTable", $1::jsonb) AS v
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

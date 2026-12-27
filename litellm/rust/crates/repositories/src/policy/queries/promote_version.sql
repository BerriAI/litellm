UPDATE "LiteLLM_PolicyTable" AS r
SET "version_status" = $2,
    "production_at" = ($3::timestamptz AT TIME ZONE 'UTC'),
    "updated_at" = ($4::timestamptz AT TIME ZONE 'UTC'),
    "updated_by" = $5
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

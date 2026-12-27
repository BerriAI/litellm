SELECT to_jsonb(r) || jsonb_build_object(
    'published_at', to_char(r."published_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'production_at', to_char(r."production_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'guardrails_add', COALESCE(to_jsonb(r."guardrails_add"), '[]'::jsonb),
    'guardrails_remove', COALESCE(to_jsonb(r."guardrails_remove"), '[]'::jsonb),
    'condition', r."condition"::text,
    'pipeline', r."pipeline"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_PolicyTable" AS r
WHERE ($1::text IS NULL OR r.version_status = $1)
ORDER BY r.created_at DESC

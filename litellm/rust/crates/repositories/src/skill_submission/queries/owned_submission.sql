SELECT to_jsonb(r) || jsonb_build_object(
    'archive_content', replace(encode(r."archive_content", 'base64'), E'\n', ''),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'base_updated_at', to_char(r."base_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_SkillSubmission" AS r
WHERE r."id" = $1 AND ($2::text IS NULL OR r."submitted_by" = $2)
LIMIT 1

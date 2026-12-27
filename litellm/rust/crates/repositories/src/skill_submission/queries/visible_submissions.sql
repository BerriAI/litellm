SELECT to_jsonb(result) || jsonb_build_object('created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'base_updated_at', to_char(result."base_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'reviewed_at', to_char(result."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT id, plugin_name, operation, status, proposal_json,
       archive_content IS NOT NULL AS has_archive, submitted_by, created_at,
       base_plugin_id, base_updated_at, reviewed_by, reviewed_at, rejection_reason
FROM "LiteLLM_SkillSubmission"
WHERE ($1::text IS NULL OR submitted_by = $1)
                     AND ($2::text IS NULL OR status = $2)
                     ORDER BY created_at DESC, id DESC LIMIT $3 OFFSET $4
) AS result

SELECT to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ArtifactCommentTable" AS r
WHERE r.artifact_id = $1 AND r.comment_id = $2 AND r.parent_id IS NULL
LIMIT 1

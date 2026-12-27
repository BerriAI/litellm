SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT comment_id FROM "LiteLLM_ArtifactCommentTable"
WHERE artifact_id = $1 AND comment_id = ANY($2::text[]) AND parent_id IS NULL
ORDER BY comment_id FOR UPDATE
) AS result

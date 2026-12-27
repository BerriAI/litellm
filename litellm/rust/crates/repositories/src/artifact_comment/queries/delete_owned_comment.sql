DELETE FROM "LiteLLM_ArtifactCommentTable"
WHERE artifact_id = $1 AND comment_id = $2 AND user_id IS NOT DISTINCT FROM $3

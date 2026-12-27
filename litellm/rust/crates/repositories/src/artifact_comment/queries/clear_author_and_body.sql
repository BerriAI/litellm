UPDATE "LiteLLM_ArtifactCommentTable" SET user_id = NULL, body = NULL
WHERE artifact_id = $1 AND comment_id = $2 AND user_id IS NOT DISTINCT FROM $3

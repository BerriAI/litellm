DELETE FROM "LiteLLM_ArtifactCommentTable"
WHERE artifact_id = $1 AND comment_id = $2 AND body IS NULL

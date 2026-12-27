UPDATE "LiteLLM_ArtifactCommentTable" SET resolved = $3
WHERE artifact_id = $1 AND comment_id = ANY($2::text[]) AND parent_id IS NULL

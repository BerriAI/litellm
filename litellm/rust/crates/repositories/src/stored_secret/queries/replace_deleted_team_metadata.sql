UPDATE "LiteLLM_DeletedTeamTable"
SET "metadata" = $1::text::jsonb
WHERE "id" = $2 AND "metadata" = $3::text::jsonb

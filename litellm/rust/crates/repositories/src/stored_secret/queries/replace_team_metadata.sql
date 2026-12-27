UPDATE "LiteLLM_TeamTable"
SET "metadata" = $1::text::jsonb
WHERE "team_id" = $2 AND "metadata" = $3::text::jsonb

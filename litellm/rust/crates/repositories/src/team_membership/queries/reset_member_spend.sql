UPDATE "LiteLLM_TeamMembership"
SET total_spend = GREATEST(total_spend, spend), spend = $3::float8
WHERE user_id = $1 AND team_id = $2 AND spend >= $3::float8

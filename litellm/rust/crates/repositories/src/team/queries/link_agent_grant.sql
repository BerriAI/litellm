UPDATE "LiteLLM_TeamTable" SET object_permission_id = $1, updated_at = clock_timestamp() WHERE team_id = $2

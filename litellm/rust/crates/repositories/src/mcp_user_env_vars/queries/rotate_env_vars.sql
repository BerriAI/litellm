UPDATE "LiteLLM_MCPUserEnvVars"
SET values_b64=$3, updated_at=date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
WHERE user_id=$1 AND server_id=$2

INSERT INTO "LiteLLM_MCPUserEnvVars" AS r (id, user_id, server_id, values_b64, updated_at)
VALUES (gen_random_uuid()::text, $1, $2, $3, date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
ON CONFLICT (user_id,server_id) DO UPDATE SET values_b64 = EXCLUDED.values_b64, updated_at = EXCLUDED.updated_at

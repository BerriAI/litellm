UPDATE "LiteLLM_UserTable"
SET teams = array_append(teams, $2), updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
WHERE user_id = ANY($1::text[]) AND NOT (teams @> ARRAY[$2]::text[])

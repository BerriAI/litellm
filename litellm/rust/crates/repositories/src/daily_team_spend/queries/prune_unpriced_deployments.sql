DELETE FROM "LiteLLM_DailyTeamSpend"
WHERE date = $1 AND api_key = $2
  AND updated_at < ($3::timestamptz AT TIME ZONE 'UTC')
  AND model = ANY($4::text[])

DELETE FROM "LiteLLM_DailyTeamSpend"
WHERE date = $1 AND api_key = $2 AND model = $3

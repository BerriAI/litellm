DELETE FROM "LiteLLM_BackgroundResponseCreator" WHERE created_at < ($1::timestamptz AT TIME ZONE 'UTC')

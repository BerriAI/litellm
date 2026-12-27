UPDATE "LiteLLM_BackgroundResponseCreator" SET poll_lease_expires_at = ($2::timestamptz AT TIME ZONE 'UTC')
WHERE response_id = $1

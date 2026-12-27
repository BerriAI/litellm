UPDATE "LiteLLM_BackgroundResponseCreator" SET poll_lease_expires_at = ($3::timestamptz AT TIME ZONE 'UTC')
WHERE response_id = $1 AND (poll_lease_expires_at IS NULL OR poll_lease_expires_at < ($2::timestamptz AT TIME ZONE 'UTC'))

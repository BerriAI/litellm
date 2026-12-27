INSERT INTO "LiteLLM_BackgroundResponseCreator" (response_id, upstream_url, create_context, poll_lease_expires_at)
VALUES ($1, $2, $3, ($4::timestamptz AT TIME ZONE 'UTC'))

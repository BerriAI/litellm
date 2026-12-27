UPDATE "LiteLLM_Alert" SET status = $1, updated_by = $2,
    updated_at = now() AT TIME ZONE 'UTC'
WHERE status = 'open' AND
    ($3::text IS NULL OR type = $3 OR ($3 = 'performance' AND type = ANY($4::text[])))

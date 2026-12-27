UPDATE "LiteLLM_VerificationToken"
SET spend = spend + $2,
    total_spend = total_spend + $2,
    last_active = $3::timestamptz AT TIME ZONE 'UTC',
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE token = $1

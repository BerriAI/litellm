UPDATE "LiteLLM_VerificationToken" SET spend = 0.0, updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'

UPDATE "LiteLLM_VerificationToken" AS r
SET spend = CASE WHEN due.cap IS NULL OR r.spend <= due.cap THEN 0 ELSE r.spend - due.cap END,
    updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS due(budget_id text, cap double precision)
WHERE r.budget_id = due.budget_id AND r.budget_duration IS NULL AND r.spend > 0

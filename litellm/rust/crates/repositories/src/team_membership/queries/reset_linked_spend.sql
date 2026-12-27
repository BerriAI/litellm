UPDATE "LiteLLM_TeamMembership" AS r
SET spend = CASE WHEN due.cap IS NULL OR r.spend <= due.cap THEN 0 ELSE r.spend - due.cap END
FROM jsonb_to_recordset($1::jsonb) AS due(budget_id text, cap double precision)
WHERE r.budget_id = due.budget_id AND (due.cap IS NULL OR r.spend > 0)

WITH result AS (
WITH due AS (
    SELECT organization_id, period, percentage FROM "LiteLLM_OrganizationBudgetEmail"
    WHERE next_attempt_at <= CURRENT_TIMESTAMP
    ORDER BY next_attempt_at LIMIT 32 FOR UPDATE SKIP LOCKED
)
UPDATE "LiteLLM_OrganizationBudgetEmail" AS mail
SET next_attempt_at = CURRENT_TIMESTAMP + INTERVAL '60 seconds', attempt = attempt + 1
FROM due WHERE (mail.organization_id, mail.period, mail.percentage) =
               (due.organization_id, due.period, due.percentage)
RETURNING mail.*
)
SELECT to_jsonb(result) || jsonb_build_object('budget_reset_at', to_char(result."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'next_attempt_at', to_char(result."next_attempt_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson" FROM result

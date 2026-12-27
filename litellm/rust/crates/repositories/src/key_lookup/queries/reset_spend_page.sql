UPDATE "LiteLLM_VerificationToken" AS r
SET spend = CASE
        WHEN NOT due.guarded THEN r.spend - due.amount
        WHEN ABS(r.spend - due.amount) <= due.tolerance THEN 0
        ELSE GREATEST(r.spend - due.amount, 0) END,
    budget_reset_at = due.reset_at,
    updated_at = NOW() AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS due(
    row_id text, reset_at timestamp, amount double precision, tolerance double precision,
    expected_reset_at timestamp, expected_max_budget double precision, budget_tolerance double precision,
    expected_duration text, guarded boolean
)
WHERE r.token = due.row_id
    AND r.budget_reset_at IS NOT DISTINCT FROM due.expected_reset_at
    AND r.budget_duration IS NOT DISTINCT FROM due.expected_duration
    AND (NOT due.guarded OR r.max_budget IS NOT DISTINCT FROM due.expected_max_budget
        OR ABS(r.max_budget - due.expected_max_budget) <= due.budget_tolerance)

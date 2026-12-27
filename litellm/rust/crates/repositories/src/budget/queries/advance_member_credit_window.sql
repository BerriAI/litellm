WITH budget AS (
    UPDATE "LiteLLM_BudgetTable"
    SET budget_reset_at = $3::text::timestamp, budget_reset_count = budget_reset_count + 1,
        updated_at = (NOW() AT TIME ZONE 'UTC')
    WHERE budget_id = $1 AND budget_reset_at IS NOT DISTINCT FROM $4::text::timestamp AND budget_duration = $5::text
    RETURNING budget_id, max_budget,
        CASE WHEN max_budget > 0 AND rollover_max_budget > max_budget
            AND rollover_max_budget < 'Infinity'::double precision
            THEN rollover_max_budget - max_budget END AS credit_room
)
UPDATE "LiteLLM_TeamMembership" AS member
SET rollover_credit = CASE WHEN credit_room IS NOT NULL THEN
        LEAST(credit_room, GREATEST(0, budget.max_budget
            + LEAST(credit_room, GREATEST(0, COALESCE(member.rollover_credit, 0))) - member.spend)) END,
    spend = CASE WHEN $2::boolean AND ABS(budget.max_budget) < 'Infinity'::double precision THEN
        GREATEST(0, member.spend - budget.max_budget
            - LEAST(COALESCE(credit_room, 0), GREATEST(0, COALESCE(member.rollover_credit, 0))))
        ELSE 0 END
FROM budget
WHERE member.budget_id = budget.budget_id

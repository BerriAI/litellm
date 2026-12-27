UPDATE "LiteLLM_TeamMembership" AS r
SET budget_id = $3::text,
    rollover_credit = CASE WHEN $4::bool THEN NULL ELSE rollover_credit END
WHERE user_id = $1 AND team_id = $2
RETURNING to_jsonb(r) AS "row!: crate::RawJson"

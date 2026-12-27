SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT max_budget, rollover_max_budget, budget_duration FROM "LiteLLM_UserTable" WHERE user_id = $1::text FOR UPDATE
) AS result

SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT budget_limits FROM "LiteLLM_UserTable" WHERE "user_id" = $1::text
) AS result

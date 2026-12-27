SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT budget_limits FROM "LiteLLM_TeamTable" WHERE "team_id" = $1::text
) AS result

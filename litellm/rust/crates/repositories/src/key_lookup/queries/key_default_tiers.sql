SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT DISTINCT metadata->>'end_user_budget_id' AS budget_id FROM "LiteLLM_VerificationToken" WHERE metadata->>'end_user_budget_id' = ANY($1::text[])
) AS result

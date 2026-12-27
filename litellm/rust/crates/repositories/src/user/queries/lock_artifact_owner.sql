SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 FOR NO KEY UPDATE
) AS result

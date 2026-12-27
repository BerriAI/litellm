SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_role FROM "LiteLLM_UserTable" WHERE user_id = $1
) AS result

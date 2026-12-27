SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT 1 AS present FROM "LiteLLM_UserTable" WHERE user_id = $1
) AS result

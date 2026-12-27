SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_id, teams FROM "LiteLLM_UserTable" WHERE teams && $1::text[] ORDER BY user_id COLLATE "C" FOR UPDATE
) AS result

SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_id, LOWER(TRIM(user_email)) AS email FROM "LiteLLM_UserTable"
WHERE user_role = 'proxy_admin' AND user_id > $1 AND LENGTH(TRIM(user_email)) BETWEEN 3 AND 320
ORDER BY user_id LIMIT 100
) AS result

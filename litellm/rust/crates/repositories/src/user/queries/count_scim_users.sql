SELECT count(*) AS "count!"
FROM "LiteLLM_UserTable" AS r
WHERE ($1::text IS NULL
    OR ($1 = 'id' AND r."user_id" = $2)
    OR ($1 = 'email' AND r."user_email" = $2)
    OR ($1 = 'username' AND (r."user_id" = $2 OR r."user_email" = $2)))

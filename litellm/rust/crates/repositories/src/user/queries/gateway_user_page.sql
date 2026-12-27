SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "user_id", "user_email" FROM "LiteLLM_UserTable" WHERE "user_email" IS NOT NULL AND ($1::text IS NULL OR "user_id" > $1) ORDER BY "user_id" LIMIT $2
) AS result

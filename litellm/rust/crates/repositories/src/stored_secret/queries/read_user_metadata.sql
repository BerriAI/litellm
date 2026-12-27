SELECT jsonb_build_object('user_id', "user_id", 'metadata', "metadata") AS "row!: crate::RawJson"
FROM "LiteLLM_UserTable"
WHERE "metadata" IS NOT NULL
  AND "metadata"::text LIKE '%' || $1 || '%'

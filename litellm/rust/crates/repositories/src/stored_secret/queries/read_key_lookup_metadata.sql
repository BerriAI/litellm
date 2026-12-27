SELECT jsonb_build_object('token', "token", 'metadata', "metadata") AS "row!: crate::RawJson"
FROM "LiteLLM_VerificationToken"
WHERE "metadata" IS NOT NULL
  AND "metadata"::text LIKE '%' || $1 || '%'

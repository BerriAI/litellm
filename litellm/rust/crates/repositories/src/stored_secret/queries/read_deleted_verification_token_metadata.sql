SELECT jsonb_build_object('id', "id", 'metadata', "metadata") AS "row!: crate::RawJson"
FROM "LiteLLM_DeletedVerificationToken"
WHERE "metadata" IS NOT NULL
  AND "metadata"::text LIKE '%' || $1 || '%'

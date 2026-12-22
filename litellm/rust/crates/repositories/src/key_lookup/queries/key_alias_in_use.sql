SELECT EXISTS (
    SELECT 1
    FROM "LiteLLM_VerificationToken"
    WHERE key_alias = $1
      AND ($2::text IS NULL OR token <> $2)
) AS "in_use!"

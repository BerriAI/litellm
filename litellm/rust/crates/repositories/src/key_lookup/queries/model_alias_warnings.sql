SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT key_alias, key_name, COALESCE(models, '{}') AS models
    FROM "LiteLLM_VerificationToken" WHERE models && $1::text[] LIMIT $2
) AS result

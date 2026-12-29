SELECT token,
       tpm_limit,
       rpm_limit,
       CASE jsonb_typeof(decoded.metadata)
           WHEN 'object' THEN decoded.metadata
           ELSE '{}'::jsonb
       END AS "metadata!: RawJson"
FROM "LiteLLM_VerificationToken" AS key
CROSS JOIN LATERAL (
    SELECT CASE jsonb_typeof(key.metadata)
        WHEN 'string' THEN (key.metadata #>> '{}')::jsonb
        ELSE key.metadata
    END AS metadata
) AS decoded
WHERE team_id = $1

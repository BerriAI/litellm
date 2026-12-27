SELECT to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ShadowEvalAttempt" AS r
WHERE r."job_id" = ANY($1::text[])
  AND r."outcome" = $2
ORDER BY r."created_at" DESC
LIMIT 1

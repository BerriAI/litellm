SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    CASE WHEN sl."call_type" = '' THEN 'Unknown' ELSE sl."call_type" END AS call_type,
    (COUNT(*)
        - SUM(CASE WHEN COALESCE(sl."cache_hit", '') = 'True' THEN 1 ELSE 0 END)
        - SUM(CASE WHEN sl."status" = 'failure' THEN 1 ELSE 0 END))::int AS api_requests,
    SUM(CASE WHEN COALESCE(sl."cache_hit", '') = 'True' THEN 1 ELSE 0 END)::int AS cache_hits,
    SUM(CASE WHEN sl."status" = 'failure' THEN 1 ELSE 0 END)::int AS failed_requests,
    SUM(CASE WHEN COALESCE(sl."cache_hit", '') = 'True' THEN sl."completion_tokens" ELSE 0 END)::int
        AS cached_completion_tokens,
    SUM(CASE WHEN COALESCE(sl."cache_hit", '') != 'True' THEN sl."completion_tokens" ELSE 0 END)::int
        AS generated_completion_tokens
FROM "LiteLLM_SpendLogs" sl
LEFT JOIN "LiteLLM_VerificationToken" vt ON sl."api_key" = vt."token"
WHERE
    sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND ($3::jsonb = '[]'::jsonb
        OR COALESCE(vt."key_alias", 'Unnamed Key') IN (SELECT jsonb_array_elements_text($3::jsonb)))
    AND ($4::jsonb = '[]'::jsonb
        OR sl."model" IN (SELECT jsonb_array_elements_text($4::jsonb)))
    AND sl."call_type" NOT IN (SELECT jsonb_array_elements_text($5::jsonb))
    AND ($6::boolean
        OR sl."user" = $7
        OR sl."team_id" IN (SELECT jsonb_array_elements_text($8::jsonb)))
GROUP BY 1
ORDER BY (COUNT(*)) DESC
) AS result

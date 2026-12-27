SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    CASE WHEN sl."call_type" = '' THEN 'Unknown' ELSE sl."call_type" END AS call_type,
    COALESCE(NULLIF(sl."metadata"->'error_information'->>'error_code', ''), 'Unknown') AS error_code,
    COALESCE(NULLIF(sl."metadata"->'error_information'->>'error_class', ''), 'Unknown') AS error_class,
    COUNT(*)::int AS count
FROM "LiteLLM_SpendLogs" sl
LEFT JOIN "LiteLLM_VerificationToken" vt ON sl."api_key" = vt."token"
WHERE
    sl."status" = 'failure'
    AND sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND ($3::jsonb = '[]'::jsonb
        OR COALESCE(vt."key_alias", 'Unnamed Key') IN (SELECT jsonb_array_elements_text($3::jsonb)))
    AND ($4::jsonb = '[]'::jsonb
        OR sl."model" IN (SELECT jsonb_array_elements_text($4::jsonb)))
    AND sl."call_type" NOT IN (SELECT jsonb_array_elements_text($5::jsonb))
    AND ($6::boolean
        OR sl."user" = $7
        OR sl."team_id" IN (SELECT jsonb_array_elements_text($8::jsonb)))
GROUP BY 1, 2, 3
ORDER BY (COUNT(*)) DESC
) AS result

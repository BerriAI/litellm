SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT COALESCE(vt."key_alias", 'Unnamed Key') AS key_alias
FROM "LiteLLM_SpendLogs" sl
LEFT JOIN "LiteLLM_VerificationToken" vt ON sl."api_key" = vt."token"
WHERE
    sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND sl."call_type" NOT IN (SELECT jsonb_array_elements_text($3::jsonb))
    AND ($4::boolean
        OR sl."user" = $5
        OR sl."team_id" IN (SELECT jsonb_array_elements_text($6::jsonb)))
ORDER BY 1
) AS result

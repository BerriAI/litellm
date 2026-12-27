SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT sl."model" AS model
FROM "LiteLLM_SpendLogs" sl
WHERE
    sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND sl."model" != ''
    AND sl."call_type" NOT IN (SELECT jsonb_array_elements_text($3::jsonb))
    AND ($4::boolean
        OR sl."user" = $5
        OR sl."team_id" IN (SELECT jsonb_array_elements_text($6::jsonb)))
ORDER BY 1
) AS result

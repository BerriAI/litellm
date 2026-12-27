SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        dts.tag,
        COUNT(*) as usage_count
    FROM "LiteLLM_DailyTagSpend" dts
    WHERE dts.tag LIKE 'User-Agent:%' OR dts.tag NOT LIKE '%:%'
    GROUP BY dts.tag
    ORDER BY usage_count DESC
    LIMIT $1::int
) AS result

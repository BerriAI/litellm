SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        dts.tag,
        dts.date,
        COUNT(DISTINCT vt.user_id) as active_users
    FROM "LiteLLM_DailyTagSpend" dts
    INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
    WHERE dts.date BETWEEN $1 AND $2 AND vt.user_id IS NOT NULL
        AND (
        CASE WHEN cardinality($3::text[]) > 0 THEN dts.tag = ANY($3)
             WHEN $4::text IS NOT NULL THEN dts.tag ILIKE '%' || $4 || '%'
             ELSE TRUE END
    )
    GROUP BY dts.tag, dts.date
    ORDER BY dts.date DESC, active_users DESC
) AS result

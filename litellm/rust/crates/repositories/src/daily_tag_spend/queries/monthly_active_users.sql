SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH monthly_data AS (
        SELECT
            dts.tag,
            dts.date,
            vt.user_id,
            FLOOR((($2::text)::date - dts.date::date) / 30) as month_offset
        FROM "LiteLLM_DailyTagSpend" dts
        INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
        WHERE dts.date BETWEEN $1 AND $2 AND vt.user_id IS NOT NULL
        AND (
        CASE WHEN cardinality($3::text[]) > 0 THEN dts.tag = ANY($3)
             WHEN $4::text IS NOT NULL THEN dts.tag ILIKE '%' || $4 || '%'
             ELSE TRUE END
    )
    )
    SELECT
        tag,
        COUNT(DISTINCT user_id) as active_users,
        'Month ' || ($5::int - month_offset)::text || ' (' ||
        TO_CHAR(($2::text)::date - (month_offset * 30 || ' days')::interval - '29 days'::interval, 'Mon') || ')' as date,
        (($2::text)::date - (month_offset * 30 || ' days')::interval - '29 days'::interval)::text as period_start,
        (($2::text)::date - (month_offset * 30 || ' days')::interval)::text as period_end,
        month_offset
    FROM monthly_data
    WHERE month_offset < $5::int
    GROUP BY tag, month_offset
    ORDER BY month_offset DESC, active_users DESC
) AS result

SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH weekly_data AS (
        SELECT
            dts.tag,
            dts.date,
            vt.user_id,
            FLOOR((($2::text)::date - dts.date::date) / 7) as week_offset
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
        'Week ' || ($5::int - week_offset)::text || ' (' ||
        TO_CHAR(($2::text)::date - (week_offset * 7 || ' days')::interval - '6 days'::interval, 'Mon DD') || ')' as date,
        (($2::text)::date - (week_offset * 7 || ' days')::interval - '6 days'::interval)::text as period_start,
        (($2::text)::date - (week_offset * 7 || ' days')::interval)::text as period_end,
        week_offset
    FROM weekly_data
    WHERE week_offset < $5::int
    GROUP BY tag, week_offset
    ORDER BY week_offset DESC, active_users DESC
) AS result

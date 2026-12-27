SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    individual_request_tag,
    spend_date,
    log_count,
    total_spend
FROM "DailyTagSpend"
WHERE spend_date >= $1::text::date AND spend_date <= $2::text::date
ORDER BY total_spend DESC
) AS result

SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    individual_request_tag,
    SUM(log_count) AS log_count,
    SUM(total_spend) AS total_spend
FROM "DailyTagSpend"
WHERE spend_date >= $1::text::date AND spend_date <= $2::text::date
  AND individual_request_tag = ANY($3::text[])
GROUP BY individual_request_tag
ORDER BY total_spend DESC
) AS result

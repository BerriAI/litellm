SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS locked FROM pg_advisory_xact_lock(468530001)
) AS result

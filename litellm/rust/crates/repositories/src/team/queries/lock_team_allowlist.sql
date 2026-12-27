SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT pg_advisory_xact_lock(hashtext($1)) IS NULL AS locked
) AS result

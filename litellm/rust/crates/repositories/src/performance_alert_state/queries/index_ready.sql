SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS resource_id FROM pg_index WHERE indexrelid = to_regclass($1) AND indisvalid
) AS result

SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT pg_try_advisory_xact_lock(hashtext('model_access_group'), hashtext($1)) AS locked
) AS result

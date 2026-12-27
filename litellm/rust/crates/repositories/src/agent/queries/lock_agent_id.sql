SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT pg_advisory_xact_lock(hashtext('litellm_agent'), hashtext($1)) IS NULL AS locked
) AS result

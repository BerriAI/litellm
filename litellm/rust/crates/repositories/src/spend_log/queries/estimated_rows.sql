SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT reltuples::bigint
FROM pg_class
WHERE oid = '"LiteLLM_SpendLogs"'::regclass
) AS result

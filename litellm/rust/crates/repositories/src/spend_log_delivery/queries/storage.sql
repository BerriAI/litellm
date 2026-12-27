SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT (SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE is_batch) AS batch_count,
pg_total_relation_size('"LiteLLM_SpendLogDelivery"') AS table_bytes
) AS result

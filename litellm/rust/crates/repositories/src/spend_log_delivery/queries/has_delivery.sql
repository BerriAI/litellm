SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT 1 AS present FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id = $1
) AS result

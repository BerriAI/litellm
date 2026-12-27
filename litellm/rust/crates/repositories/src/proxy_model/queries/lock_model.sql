SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = $1 FOR UPDATE
) AS result

SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = ANY($1::text[]) ORDER BY model_id COLLATE "C" FOR UPDATE
) AS result

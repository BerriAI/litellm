SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT COUNT(*)::int AS deployment_count FROM "LiteLLM_ProxyModelTable" WHERE "model_name" = $1
) AS result

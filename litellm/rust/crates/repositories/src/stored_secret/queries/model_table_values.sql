SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "litellm_params" FROM "LiteLLM_ProxyModelTable"
) AS result

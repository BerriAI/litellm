SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT param_value #>> '{}' AS value FROM "LiteLLM_Config" WHERE param_name = $1
) AS result

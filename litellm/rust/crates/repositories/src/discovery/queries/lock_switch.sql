SELECT COALESCE(param_value, 'null'::jsonb) AS "setting!: RawJson"
FROM "LiteLLM_Config" WHERE param_name=$1 FOR UPDATE

WITH result AS (
    INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ($1, $2::jsonb)
    ON CONFLICT (param_name) DO UPDATE SET param_value =
    COALESCE("LiteLLM_Config".param_value,'{}'::jsonb) || EXCLUDED.param_value
    RETURNING param_value
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result

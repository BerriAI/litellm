WITH result AS (
    UPDATE "LiteLLM_Config" SET param_value = param_value #- ARRAY['rules', $2::text]
    WHERE param_name=$1 RETURNING param_value
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result

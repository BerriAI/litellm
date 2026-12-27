WITH result AS (
    DELETE FROM "LiteLLM_Config" WHERE param_name = $1 RETURNING param_value
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result

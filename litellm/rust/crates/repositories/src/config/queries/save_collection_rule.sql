WITH result AS (
    UPDATE "LiteLLM_Config" SET param_value = jsonb_set(param_value, '{rules}',
    COALESCE(param_value->'rules','{}'::jsonb) || jsonb_build_object($2::text, $3::boolean))
    WHERE param_name=$1 AND (COALESCE(param_value->'rules','{}'::jsonb) ? $2
    OR (SELECT count(*) FROM jsonb_object_keys(COALESCE(param_value->'rules','{}'::jsonb))) < $4)
    RETURNING param_value
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result

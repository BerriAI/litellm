UPDATE "LiteLLM_Config" AS r
SET "param_value" = $2
WHERE r."param_name" = $1

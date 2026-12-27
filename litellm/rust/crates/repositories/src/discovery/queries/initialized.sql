SELECT EXISTS (SELECT 1 FROM "LiteLLM_Config" WHERE param_name=$1) AS "initialized!"

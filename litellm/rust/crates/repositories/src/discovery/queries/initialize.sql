WITH first_setup AS (
    INSERT INTO "LiteLLM_Config"(param_name) VALUES ($1)
    ON CONFLICT DO NOTHING RETURNING param_name
)
INSERT INTO "LiteLLM_Config"(param_name,param_value)
  SELECT $2,'{"stopped":false}'::jsonb FROM first_setup WHERE NOT EXISTS
  (SELECT FROM "LiteLLM_ResourceDiscoverySource")
  ON CONFLICT DO NOTHING

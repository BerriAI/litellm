SELECT jsonb_build_object('config_type', "config_type", 'config_value', "config_value") AS "row!: crate::RawJson"
FROM "LiteLLM_ConfigOverrides"
WHERE "config_value" IS NOT NULL

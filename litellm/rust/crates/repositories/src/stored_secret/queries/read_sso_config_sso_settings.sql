SELECT jsonb_build_object('id', "id", 'sso_settings', "sso_settings") AS "row!: crate::RawJson"
FROM "LiteLLM_SSOConfig"
WHERE "sso_settings" IS NOT NULL

INSERT INTO "LiteLLM_RetiredAgentIdentity" AS r ("agent_id", "provider", "issuer", "client_id", "tenant_id", "binding_id")
SELECT v."agent_id",
        v."provider",
        v."issuer",
        v."client_id",
        v."tenant_id",
        gen_random_uuid()::text
FROM jsonb_populate_record(NULL::"LiteLLM_RetiredAgentIdentity", $1::jsonb) AS v

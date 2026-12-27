INSERT INTO "LiteLLM_AgentIdentity" AS r ("agent_id", "active", "provider", "issuer", "tenant_id", "client_id", "service_principal_id", "workload_principal_id", "required_roles", "required_scopes", "revision", "last_authenticated_at")
SELECT v."agent_id",
        CASE WHEN $1::jsonb ? 'active' THEN v."active" ELSE true END,
        v."provider",
        v."issuer",
        v."tenant_id",
        v."client_id",
        v."service_principal_id",
        v."workload_principal_id",
        CASE WHEN $1::jsonb ? 'required_roles' THEN v."required_roles" ELSE '{}' END,
        CASE WHEN $1::jsonb ? 'required_scopes' THEN v."required_scopes" ELSE ARRAY['user_impersonation']::text[] END,
        CASE WHEN $1::jsonb ? 'revision' THEN v."revision" ELSE gen_random_uuid()::text END,
        v."last_authenticated_at"
FROM jsonb_populate_record(NULL::"LiteLLM_AgentIdentity", $1::jsonb) AS v
ON CONFLICT ("agent_id") DO UPDATE
SET ("active", "provider", "issuer", "tenant_id", "client_id", "service_principal_id", "workload_principal_id", "required_roles", "required_scopes", "revision", "last_authenticated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'active' THEN v."active" ELSE r."active" END,
        CASE WHEN $2::jsonb ? 'provider' THEN v."provider" ELSE r."provider" END,
        CASE WHEN $2::jsonb ? 'issuer' THEN v."issuer" ELSE r."issuer" END,
        CASE WHEN $2::jsonb ? 'tenant_id' THEN v."tenant_id" ELSE r."tenant_id" END,
        CASE WHEN $2::jsonb ? 'client_id' THEN v."client_id" ELSE r."client_id" END,
        CASE WHEN $2::jsonb ? 'service_principal_id' THEN v."service_principal_id" ELSE r."service_principal_id" END,
        CASE WHEN $2::jsonb ? 'workload_principal_id' THEN v."workload_principal_id" ELSE r."workload_principal_id" END,
        CASE WHEN $2::jsonb ? 'required_roles' THEN v."required_roles" ELSE r."required_roles" END,
        CASE WHEN $2::jsonb ? 'required_scopes' THEN v."required_scopes" ELSE r."required_scopes" END,
        CASE WHEN $2::jsonb ? 'revision' THEN v."revision" ELSE r."revision" END,
        CASE WHEN $2::jsonb ? 'last_authenticated_at' THEN v."last_authenticated_at" ELSE r."last_authenticated_at" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AgentIdentity", $2::jsonb) AS v
)

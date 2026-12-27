SELECT to_jsonb(r) || jsonb_build_object(
    'required_roles', COALESCE(to_jsonb(r."required_roles"), '[]'::jsonb),
    'required_scopes', COALESCE(to_jsonb(r."required_scopes"), '[]'::jsonb),
    'last_authenticated_at', to_char(r."last_authenticated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_AgentIdentity" AS r
WHERE r."provider" = $1
  AND r."tenant_id" = $2
  AND r."workload_principal_id" IS NOT DISTINCT FROM $3

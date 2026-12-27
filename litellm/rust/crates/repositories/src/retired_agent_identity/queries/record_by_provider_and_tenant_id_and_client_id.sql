SELECT to_jsonb(r) AS "row!: crate::RawJson"
FROM "LiteLLM_RetiredAgentIdentity" AS r
WHERE r."provider" = $1
  AND r."tenant_id" = $2
  AND r."client_id" = $3

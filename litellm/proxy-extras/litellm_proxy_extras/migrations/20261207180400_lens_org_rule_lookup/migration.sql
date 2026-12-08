CREATE INDEX CONCURRENTLY IF NOT EXISTS "Lens_org_rule_lookup_idx" ON "LiteLLM_OrganizationTable"
    ((CASE WHEN (lens_collection_rule) IS NULL THEN 0 ELSE 1 END), (lower(COALESCE(organization_alias,organization_id)) COLLATE "C"), organization_id);

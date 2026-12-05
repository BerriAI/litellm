SELECT EXISTS (
    SELECT 1
    FROM "LiteLLM_ObjectPermissionTable"
    WHERE object_permission_id = $1 AND cardinality(apps) > 0
) AS "has_app_grants!"

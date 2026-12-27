UPDATE "LiteLLM_ObjectPermissionTable" SET "agents" = $3::text[]
WHERE "object_permission_id" = $1 AND "agents" = $2::text[]

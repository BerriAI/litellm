UPDATE "LiteLLM_ObjectPermissionTable" SET agents = array_append(agents, $1) WHERE object_permission_id = $2

SELECT COUNT(*) AS "count!"
FROM "LiteLLM_UserTable"
WHERE metadata -> 'scim_active' IS DISTINCT FROM 'false'::jsonb

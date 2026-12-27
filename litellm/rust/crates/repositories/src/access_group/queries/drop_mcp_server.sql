WITH locked AS (
    SELECT access_group_id FROM "LiteLLM_AccessGroupTable"
    WHERE access_mcp_server_ids && $1::text[]
       OR (jsonb_typeof(mcp_tool_permissions) = 'object' AND jsonb_exists_any(mcp_tool_permissions, $1))
    ORDER BY access_group_id COLLATE "C" FOR UPDATE
)
UPDATE "LiteLLM_AccessGroupTable"
SET access_mcp_server_ids = CASE
        WHEN access_mcp_server_ids && $1 AND access_mcp_server_ids <@ $1 THEN ARRAY[$2::text]
        ELSE ARRAY(SELECT listed FROM unnest(access_mcp_server_ids) WITH ORDINALITY AS entry(listed, position)
                   WHERE listed <> ALL($1) ORDER BY position)
    END,
    mcp_tool_permissions = CASE WHEN jsonb_typeof(mcp_tool_permissions) = 'object'
        THEN mcp_tool_permissions - $1::text[] ELSE mcp_tool_permissions END
WHERE access_group_id IN (SELECT access_group_id FROM locked)
RETURNING access_group_id AS "access_group_id!"

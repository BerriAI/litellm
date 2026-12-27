WITH ended AS (
    UPDATE "LiteLLM_InvitationLink" link
    SET expires_at = 'epoch', is_accepted = TRUE
    FROM "LiteLLM_UserTable" maker
    WHERE link.user_id = $1 AND (NOT link.is_accepted OR link.expires_at > NOW() AT TIME ZONE 'UTC')
      AND maker.user_id = link.created_by AND maker.user_role IS DISTINCT FROM 'proxy_admin'
      AND maker.user_id <> ALL($4::text[])
)
INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by)
VALUES ($1, $2, $3)
ON CONFLICT (user_id, role_id) DO NOTHING
RETURNING jsonb_build_object(
    'user_id', user_id, 'role_id', role_id, 'assigned_by', assigned_by,
    'created_at', to_char(created_at, 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')
) AS "row!: crate::RawJson"

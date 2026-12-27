SELECT to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb)
) AS "row!: crate::RawJson"
FROM "LiteLLM_UserNotifications" AS r
WHERE r."request_id" = $1

SELECT to_jsonb(r) || jsonb_build_object(
    'last_updated_at', to_char(r."last_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_AdaptiveRouterState" AS r
WHERE r."router_name" = $1

SELECT to_jsonb(r) || jsonb_build_object(
    'create_context', r."create_context"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'claimed_at', to_char(r."claimed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'settled_at', to_char(r."settled_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_BackgroundInteractionSettlement" AS r
WHERE r.interaction_id = $1

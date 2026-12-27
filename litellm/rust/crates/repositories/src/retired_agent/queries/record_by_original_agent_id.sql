SELECT to_jsonb(r) || jsonb_build_object(
    'retired_at', to_char(r."retired_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_RetiredAgent" AS r
WHERE r."original_agent_id" = $1

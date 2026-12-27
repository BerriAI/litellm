SELECT to_jsonb(r) || jsonb_build_object(
    'router_names', COALESCE(to_jsonb(r."router_names"), '[]'::jsonb),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'ends_at', to_char(r."ends_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'stopped_at', to_char(r."stopped_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ShadowEvalJob" AS r
WHERE r."stopped_at" IS NULL
  AND r."ends_at" > ($1::timestamptz AT TIME ZONE 'UTC')

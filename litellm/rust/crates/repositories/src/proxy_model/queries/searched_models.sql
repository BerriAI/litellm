SELECT to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'model_info', r."model_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ProxyModelTable" AS r
WHERE CASE WHEN $2::text IS NULL
           THEN r.model_name ILIKE '%' || $1::text || '%'
           ELSE r.model_name = $2 END
  AND ($3::boolean IS NULL OR r.blocked = $3)
  AND r.model_id <> ALL($4::text[])
ORDER BY r.model_id
LIMIT $5

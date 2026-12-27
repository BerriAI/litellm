SELECT COUNT(*) AS "count!"
FROM "LiteLLM_ProxyModelTable" AS r
WHERE CASE WHEN $2::text IS NULL
           THEN r.model_name ILIKE '%' || $1::text || '%'
           ELSE r.model_name = $2 END
  AND ($3::boolean IS NULL OR r.blocked = $3)
  AND r.model_id <> ALL($4::text[])

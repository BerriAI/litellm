SELECT service_id,
       name,
       type,
       settings AS "settings: RawJson",
       source,
       auth AS "auth: RawJson",
       how_to_use,
       enabled
FROM "LiteLLM_ServiceTable"
WHERE $1::text[] IS NULL
   OR name = ANY($1)
ORDER BY name

SELECT to_jsonb(s) AS "record!: RawJson"
FROM "LiteLLM_ResourceDiscoverySource" AS s
WHERE resource_type='agent'
ORDER BY source_id FOR UPDATE
